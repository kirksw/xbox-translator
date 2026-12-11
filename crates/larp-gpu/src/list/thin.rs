//! Opt-in thin command lists (`LARP_THIN=1`): title recording threads write
//! compact command packets into per-list word streams while a pool of worker
//! threads (`larp-thin-0..N`) translates those streams through the existing
//! `list.rs` methods onto recycled backing `List` objects.
//!
//! Because translation starts mid-recording (every [`CHUNK`] words) and runs
//! concurrently across `larp-thin-*` workers, the title's recording threads
//! spend ~10-20 ns per call instead of ~3.5-4.2 us, moving D3D12 command
//! translation off the title's critical path.

use super::*;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Threshold in microseconds above which a `larp-thin-*` chunk translation
/// logs a `thin_stall:` sub-cause breakdown (`LARP_THIN_STALL_MS`, default `0` / off).
#[inline]
pub(crate) fn thin_stall_threshold_us() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| match std::env::var("LARP_THIN_STALL_MS") {
        Ok(v) => match v.trim().parse::<f64>() {
            Ok(ms) if ms <= 0.0 => 0,
            Ok(ms) if ms.is_finite() => (ms * 1000.0).round() as u64,
            _ => 0,
        },
        Err(_) => 0,
    })
}

#[derive(Clone, Copy, Default)]
struct ThinStallAcc {
    pso_wait_us: u64,
    pso_waits: u32,
    take_chunk_us: u64,
    chunk_allocs: u32,
    shadow_win_us: u64,
    shadow_allocs: u32,
    max_op: u64,
    max_op_us: u64,
}

thread_local! {
    static THIN_STALL_ACC: Cell<ThinStallAcc> = const { Cell::new(ThinStallAcc {
        pso_wait_us: 0,
        pso_waits: 0,
        take_chunk_us: 0,
        chunk_allocs: 0,
        shadow_win_us: 0,
        shadow_allocs: 0,
        max_op: 0,
        max_op_us: 0,
    }) };
}

#[inline]
pub(crate) fn note_pso_wait(us: u64) {
    if us > 0 && thin_stall_threshold_us() > 0 {
        THIN_STALL_ACC.with(|c| {
            let mut a = c.get();
            a.pso_wait_us += us;
            a.pso_waits += 1;
            c.set(a);
        });
    }
}

#[inline]
pub(crate) fn note_take_chunk(us: u64) {
    if us > 0 && thin_stall_threshold_us() > 0 {
        THIN_STALL_ACC.with(|c| {
            let mut a = c.get();
            a.take_chunk_us += us;
            a.chunk_allocs += 1;
            c.set(a);
        });
    }
}

#[inline]
pub(crate) fn note_shadow_win(us: u64) {
    if us > 0 && thin_stall_threshold_us() > 0 {
        THIN_STALL_ACC.with(|c| {
            let mut a = c.get();
            a.shadow_win_us += us;
            a.shadow_allocs += 1;
            c.set(a);
        });
    }
}

#[cfg(windows)]
pub(crate) fn thread_cpu_us() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: current thread handle and four valid out pointers.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let ft = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    (ft(k) + ft(u)) / 10
}

#[cfg(not(windows))]
pub(crate) fn thread_cpu_us() -> u64 {
    0
}

fn op_name(op: u64) -> &'static str {
    match op {
        OP_RESET => "RESET",
        OP_CLOSE => "CLOSE",
        OP_UPLOAD => "UPLOAD",
        OP_UPLOAD_RANGE => "UPLOAD_RANGE",
        OP_DRAW => "DRAW",
        OP_DRAW_INDEXED => "DRAW_INDEXED",
        OP_DISPATCH => "DISPATCH",
        OP_DISPATCH_X => "DISPATCH_X",
        OP_DISPATCH_MESH => "DISPATCH_MESH",
        OP_DISPATCH_MESH_X => "DISPATCH_MESH_X",
        OP_EXECUTE_INDIRECT => "EXECUTE_INDIRECT",
        OP_COPY_BUFFER_REGION => "COPY_BUF",
        OP_COPY_TEXTURE_REGION => "COPY_TEX",
        OP_COPY_RESOURCE => "COPY_RES",
        OP_COPY_MEMORY => "COPY_MEM",
        OP_RESOLVE => "RESOLVE",
        OP_BARRIER => "BARRIER",
        OP_BARRIER_GROUPS => "BARRIER_GROUPS",
        OP_EXTERNAL => "EXTERNAL",
        _ => "OTHER",
    }
}

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed off to the thin-translator workers.
/// 1024 words (8 KiB) fits in L1 cache and halves `WORDS`/`inner`/`READY`
/// mutex acquisitions on heavy recording phases while keeping worker latency low.
const CHUNK: usize = 1024;
/// Per-thread word buffer cache capacity (refilled in batches from `WORDS` on miss).
const TLS_WORDS_CAP: usize = 4;
/// Words needed to store one snapshotted [`RtvRecord`].
const RECORD_WORDS: usize = size_of::<RtvRecord>().div_ceil(8);

/// Whether thin command lists are enabled (`LARP_THIN`, default ON; set
/// `LARP_THIN=0` to fall back to direct title-thread recording).
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::perf_flags::parse_bool(std::env::var("LARP_THIN").ok().as_deref(), true)
    })
}

/// Whether thin command lists are active (`LARP_THIN=1` with a host GPU and
/// at least one spawned worker thread).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted() && crate::host::host().is_some() && start())
}

/// Whether consecutive identical state-set calls are coalesced in `Front::put`
/// (`LARP_THIN_COALESCE=0` disables).
fn coalesce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::perf_flags::parse_bool(std::env::var("LARP_THIN_COALESCE").ok().as_deref(), true)
    })
}

/// Whether contiguous single-chunk thin command lists submitted in the same
/// `ExecuteCommandLists` call are fused onto one physical `HostList`
/// (`LARP_HOSTLIST_FUSE`, default ON; disabled under `diagnostics`).
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn fuse_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::perf_flags::parse_bool(
            std::env::var("LARP_HOSTLIST_FUSE").ok().as_deref(),
            true,
        );
        if on {
            tracing::info!("thin command lists: single-chunk HostList fusion enabled (LARP_HOSTLIST_FUSE=1)");
        }
        on
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) fn fuse_on() -> bool {
    false
}

/// Bounds on a single fused `HostList` run so fusion collapses tiny/barrier
/// lists without serializing heavy draw lists onto one worker.
const MAX_FUSED_WORDS: usize = 4 * CHUNK;
const MAX_FUSED_DRAWS: u32 = 64;
const MAX_FUSED_LISTS: usize = 32;

/// Per-title-list front end: holds the active [`Recording`] and the current
/// word buffer not yet handed over to the workers.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    /// Active 64 KiB bump-allocation slab for `thin_allocate_upload` on the
    /// current recording (released on `close()` and `leave()`).
    upload_slab: Option<Arc<super::UploadSlab>>,
    upload_off: usize,
    closed: bool,
    submitted: bool,
    /// Offset in `words` where the most recent [`Self::put`] packet begins
    /// (for consecutive duplicate coalescing).
    last: Option<usize>,
    /// Number of mid-recording chunks already handed off to `larp-thin` workers.
    c_chunks: u32,
    /// Number of draw/dispatch/indirect commands in this recording.
    c_draws: u32,
    /// Whether this recording contains cut ops (`OP_WRITE*`/`OP_WAIT_VALUE*`).
    c_has_cut: bool,
    /// Whether this recording contains `OP_EXTERNAL` closures.
    c_has_ext: bool,
    /// True when `close()` deferred `hand_over()` so `enqueue_submitted()` can
    /// fuse this single-chunk recording with adjacent lists in the same ECL.
    deferred_fuse: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Abandons the current recording if it was never submitted, waiting for
    /// any in-flight worker chunk to finish and closing its backing list now
    /// (before returning to the title) so neither packet replay nor close-time
    /// fills can touch title memory after `reset`/`release` returns.
    pub(super) fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
            recording.caught_up();
            recording.close_abandoned();
        }
        self.upload_slab = None;
        self.upload_off = 0;
        free_untranslated_uploads(&self.words);
        self.words.clear();
        self.last = None;
        self.deferred_fuse = false;
    }

    /// Starts a new recording with initial `pipeline`.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.c_chunks = 0;
        self.c_draws = 0;
        self.c_has_cut = false;
        self.c_has_ext = false;
        self.deferred_fuse = false;
        self.put(OP_RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        if coalesce() && repeats(&self.words, self.last, op, args) {
            return;
        }
        self.last = Some(self.words.len());
        self.words.push(op | ((args.len() as u64) << 16));
        self.words.extend_from_slice(args);
        if (OP_DRAW..=OP_DISPATCH_MESH_X).contains(&op) {
            self.c_draws += 1;
        } else if op == OP_EXECUTE_INDIRECT
            || (OP_WRITE32..=OP_RESOLVE_QUERIES).contains(&op)
            || op == OP_EXTERNAL
            || (op == OP_TARGETS && crate::hudless::wanted())
        {
            self.c_has_cut = true;
        }
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.last = None;
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            if !blob.is_empty() {
                // SAFETY: `words` just grew by `blob.len().div_ceil(8)` u64s.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        blob.as_ptr(),
                        self.words.as_mut_ptr().add(from).cast(),
                        blob.len(),
                    );
                }
            }
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | (len << 16);
        if op == OP_TARGETS && crate::hudless::wanted() {
            self.c_has_cut = true;
        }
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        self.deferred_fuse = false;
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        self.c_chunks += 1;
        let fresh = take_words();
        let words = std::mem::replace(&mut self.words, fresh);
        self.last = None;
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            inner.handed += 1;
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.upload_slab = None;
        self.upload_off = 0;
        self.put(OP_CLOSE, &[]);
        self.closed = true;
        if fuse_on()
            && self.c_chunks == 0
            && !self.c_has_cut
            && !self.c_has_ext
            && self.recording.is_some()
            && !self.words.is_empty()
        {
            self.deferred_fuse = true;
        } else {
            self.hand_over();
        }
    }

    /// Bump-allocates `size` bytes aligned to `align` from a recycled 64 KiB
    /// [`super::UploadSlab`] (or a dedicated slab for oversized requests),
    /// returning a stable pointer valid until the recording finishes on the GPU
    /// or is abandoned.
    fn allocate_upload(&mut self, size: usize, align: usize) -> *mut u8 {
        if self.closed || self.recording.is_none() || !align.is_power_of_two() {
            return std::ptr::null_mut();
        }
        let Some(need) = size.checked_add(align) else {
            return std::ptr::null_mut();
        };
        if let Some(slab) = &self.upload_slab {
            // SAFETY: `self.upload_off <= slab.len()`.
            let base = unsafe { slab.as_mut_ptr().add(self.upload_off) };
            let pad = base.align_offset(align);
            if let Some(end) = self.upload_off.checked_add(pad).and_then(|o| o.checked_add(size))
                && end <= slab.len()
            {
                // SAFETY: `self.upload_off + pad + size <= slab.len()`.
                let place = unsafe { base.add(pad) };
                if !slab.is_fresh() && size != 0 {
                    // SAFETY: `place..place+size` is exclusively owned by this bump slot.
                    unsafe { std::ptr::write_bytes(place, 0, size) };
                }
                self.upload_off = end;
                self.put(OP_UPLOAD_RANGE, &[place as u64, size as u64]);
                return place;
            }
        }
        let slab = Arc::new(super::UploadSlab::new(need));
        let base = slab.as_mut_ptr();
        let pad = base.align_offset(align);
        let Some(end) = pad.checked_add(size) else {
            return std::ptr::null_mut();
        };
        debug_assert!(end <= slab.len());
        // SAFETY: `pad + size <= slab.len()`.
        let place = unsafe { base.add(pad) };
        if !slab.is_fresh() && size != 0 {
            // SAFETY: `place..place+size` lies exclusively inside `slab`.
            unsafe { std::ptr::write_bytes(place, 0, size) };
        }
        if need <= super::UPLOAD_CHUNK {
            let raw = Arc::into_raw(Arc::clone(&slab)) as u64;
            self.upload_slab = Some(slab);
            self.upload_off = end;
            self.put(OP_UPLOAD, &[raw, place as u64, size as u64]);
        } else {
            let raw = Arc::into_raw(slab) as u64;
            self.put(OP_UPLOAD, &[raw, place as u64, size as u64]);
        }
        place
    }

    /// Flushes all pending words and waits until the worker pool has caught up,
    /// returning the backing `List` pointer (for synchronous hooks like `rt.rs`).
    fn flush_and_back(&mut self) -> This {
        self.hand_over();
        let Some(recording) = self.recording.clone() else {
            return std::ptr::null();
        };
        recording.caught_up();
        recording.back()
    }
}

/// Pooled word buffers reused across chunks.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
thread_local! {
    /// Per-thread word buffer cache (bounded to `TLS_WORDS_CAP`), refilled in
    /// small batches from [`WORDS`] on miss so title recording threads avoid
    /// locking [`WORDS`] on every chunk handoff.
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_words_from(global: &Mutex<Vec<Vec<u64>>>) -> Vec<u64> {
    if let Some(buf) = TLS_WORDS.with_borrow_mut(|v| v.pop()) {
        return buf;
    }
    let mut words = held(global);
    let Some(first) = words.pop() else {
        drop(words);
        return Vec::with_capacity(CHUNK + 256);
    };
    TLS_WORDS.with_borrow_mut(|tls| {
        while tls.len() < TLS_WORDS_CAP {
            let Some(buf) = words.pop() else { break };
            tls.push(buf);
        }
    });
    first
}

fn take_words() -> Vec<u64> {
    take_words_from(&WORDS)
}
/// Queue of recordings that have untranslated chunks ready.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Recycled backing `List` objects (closed, non-thin).
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Recordings translated (for diagnostics / stats).
static TRANSLATED: AtomicU64 = AtomicU64::new(0);

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a thin title list, translated asynchronously onto a
/// recycled backing `List`.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    kept: Vec<Vec<u64>>,
    scheduled: bool,
    back: usize,
    closed: bool,
    handed: u64,
    translated: u64,
    waiters: u32,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Self {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
        }
    }

    /// Whether `OP_CLOSE` has been translated on the backing list.
    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Blocks until `OP_CLOSE` has been translated on the backing list, moving
    /// this recording to the front of [`READY`] if it is still queued behind
    /// later waves' chunks.
    pub(crate) fn wait(&self) {
        if self.done.load(Acquire) {
            return;
        }
        {
            let mut ready = held(&READY);
            if let Some(pos) = ready.iter().position(|r| std::ptr::eq(Arc::as_ptr(r), self))
                && pos > 0
                && let Some(rec) = ready.remove(pos)
            {
                ready.push_front(rec);
            }
        }
        let mut inner = held(&self.inner);
        while !self.done.load(Acquire) {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Blocks until all chunks handed over so far have been translated.
    fn caught_up(&self) {
        let mut inner = held(&self.inner);
        let target = inner.handed;
        if inner.translated >= target {
            return;
        }
        inner.waiters += 1;
        while inner.translated < target {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        inner.waiters -= 1;
    }

    /// Closes an abandoned recording's backing list synchronously before
    /// `Front::leave` returns (after `caught_up()` guarantees no worker is
    /// still running chunks for it), so `Recording::drop` on a worker thread
    /// never runs close-time fills after the title reuses its memory.
    fn close_abandoned(&self) {
        let mut inner = held(&self.inner);
        if inner.back != 0 && !inner.closed {
            #[cfg(not(test))]
            super::close(inner.back as This);
            inner.closed = true;
        }
    }

    /// The backing `List` pointer (null if never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    fn run(&self) {
        let stall_thresh = thin_stall_threshold_us();
        loop {
            let t_back = if stall_thresh > 0 { Some(Instant::now()) } else { None };
            let (chunk, back, back_us) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    return;
                };
                let mut bus = 0u64;
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                    if let Some(tb) = t_back {
                        bus = tb.elapsed().as_micros() as u64;
                    }
                }
                (chunk, inner.back as This, bus)
            };
            let (t_wall, cpu0) = if stall_thresh > 0 {
                THIN_STALL_ACC.with(|c| c.set(ThinStallAcc::default()));
                (Some(Instant::now()), thread_cpu_us())
            } else {
                (None, 0)
            };
            #[cfg(not(test))]
            let closed = translate(back, &chunk, || self.abandoned.load(Acquire));
            #[cfg(test)]
            let closed = tests::translate(back, &chunk, || self.abandoned.load(Acquire));
            if let Some(tw) = t_wall {
                let wall_us = tw.elapsed().as_micros() as u64 + back_us;
                if wall_us >= stall_thresh {
                    let cpu_us = thread_cpu_us().saturating_sub(cpu0);
                    let a = THIN_STALL_ACC.with(Cell::get);
                    let worker = std::thread::current();
                    let wname = worker.name().unwrap_or("larp-thin");
                    tracing::info!(
                        "thin_stall: {wname} wall={:.1}ms cpu={:.1}ms words={} closed={} | pso_wait={:.1}ms({}) take_chunk={:.1}ms({}) shadow_win={:.1}ms({}) back_list={:.1}ms | max_op={}({:.1}ms)",
                        wall_us as f64 / 1000.0,
                        cpu_us as f64 / 1000.0,
                        chunk.len(),
                        closed,
                        a.pso_wait_us as f64 / 1000.0,
                        a.pso_waits,
                        a.take_chunk_us as f64 / 1000.0,
                        a.chunk_allocs,
                        a.shadow_win_us as f64 / 1000.0,
                        a.shadow_allocs,
                        back_us as f64 / 1000.0,
                        op_name(a.max_op),
                        a.max_op_us as f64 / 1000.0,
                    );
                }
            }
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            inner.translated += 1;
            if inner.waiters > 0 {
                self.moved.notify_all();
            }
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                TRANSLATED.fetch_add(1, Relaxed);
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        for chunk in &inner.chunks {
            free_untranslated_uploads(chunk);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                #[cfg(not(test))]
                super::close(inner.back as This);
            }
            if self.abandoned.load(Acquire) {
                #[cfg(not(test))]
                super::reset_uploads(inner.back as This);
                #[cfg(test)]
                tests::reset_back_uploads(inner.back);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

/// Frees any boxed upload chunks (`OP_UPLOAD`) or deferred external closures
/// (`OP_EXTERNAL`) in a stream that was never translated (e.g. a list reset or
/// dropped without closing).
fn free_untranslated_uploads(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let hdr = stream[i];
        let op = hdr & 0xffff;
        let len = (hdr >> 16) as usize;
        if op == OP_UPLOAD && len >= 1 && i + 1 < stream.len() {
            // SAFETY: raw pointer from `Arc::into_raw` in `Front::allocate_upload`,
            // never consumed by `translate`.
            unsafe { drop(Arc::from_raw(stream[i + 1] as *const super::UploadSlab)) };
        } else if op == OP_EXTERNAL && len >= 1 && i + 1 < stream.len() {
            // SAFETY: raw pointer from `Box::into_raw` in `put_external`,
            // never consumed by `translate`.
            unsafe { drop(Box::from_raw(stream[i + 1] as *mut External)) };
        }
        i += 1 + len;
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

#[cfg(test)]
fn back_list(_kind: u32) -> This {
    std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast()
}

#[cfg(not(test))]
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: recycled backing list owned exclusively by this recording.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() -> bool {
    let default_threads = std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 8))
        .unwrap_or(4);
    let threads = std::env::var("LARP_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default_threads)
        .clamp(1, 32);
    let mut spawned = 0usize;
    for i in 0..threads {
        let worker = move || {
            crate::host::frame_thread();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("larp-thin worker panicked while translating a command list"));
                }
            }
        };
        match std::thread::Builder::new()
            .name(format!("larp-thin-{i}"))
            .spawn(worker)
        {
            Ok(_) => spawned += 1,
            Err(e) => tracing::warn!(error = %e, "thin command lists: worker thread failed to spawn"),
        }
    }
    if spawned == 0 {
        tracing::warn!("thin command lists: no worker threads spawned; falling back to direct recording");
        return false;
    }
    tracing::info!(threads = spawned, "thin command lists: started worker pool (LARP_THIN=1)");
    true
}

/// Closes any unclosed thin lists in `lists`, marks them submitted, and
/// returns their [`Recording`] handles without waiting for translation to
/// finish (for the Phase 3B async submit thread).
///
/// When `LARP_HOSTLIST_FUSE=1`, contiguous deferred single-chunk lists of the
/// same `kind` (no cuts, no `OP_EXTERNAL`) are fused zero-copy into one
/// `Recording` (and therefore one physical `HostList`) using `OP_FUSED_NEXT`.
pub(crate) fn enqueue_submitted(lists: &[This]) -> Vec<Arc<Recording>> {
    struct FusedRun {
        rec: Arc<Recording>,
        kind: u32,
        chunks: Vec<Vec<u64>>,
        words: usize,
        draws: u32,
    }
    fn flush_fused(run: Option<FusedRun>, out: &mut Vec<Arc<Recording>>) {
        let Some(run) = run else { return };
        let n = run.chunks.len() as u64;
        let schedule = {
            let mut inner = held(&run.rec.inner);
            inner.chunks.extend(run.chunks);
            inner.handed += n;
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(run.rec.clone());
            WORK.notify_one();
        }
        out.push(run.rec);
    }

    let mut recordings = Vec::with_capacity(lists.len());
    let mut active: Option<FusedRun> = None;
    for &l in lists {
        if l.is_null() {
            continue;
        }
        // SAFETY: title passes its lists at submission (not being recorded).
        let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
        front.close();
        front.submitted = true;
        if front.deferred_fuse {
            front.deferred_fuse = false;
            front.last = None;
            let mut words = std::mem::replace(&mut front.words, take_words());
            let complete = words.len() >= 3
                && words[0] == (OP_RESET | (1 << 16))
                && words.last() == Some(&OP_CLOSE);
            let Some(rec) = front.recording.clone() else {
                free_untranslated_uploads(&words);
                give_back(vec![words]);
                continue;
            };
            if !complete {
                // Defensive fallback: never splice a partial stream.
                flush_fused(active.take(), &mut recordings);
                let schedule = {
                    let mut inner = held(&rec.inner);
                    inner.chunks.push_back(words);
                    inner.handed += 1;
                    !std::mem::replace(&mut inner.scheduled, true)
                };
                if schedule {
                    held(&READY).push_back(rec.clone());
                    WORK.notify_one();
                }
                recordings.push(rec);
                continue;
            }
            #[cfg(not(feature = "diagnostics"))]
            if is_empty_reset_close(&words) && !crate::cardzones::on() {
                give_back(vec![words]);
                continue;
            }
            let can_append = active.as_ref().is_some_and(|r| {
                r.kind == rec.kind
                    && r.chunks.len() < MAX_FUSED_LISTS
                    && r.words + words.len() <= MAX_FUSED_WORDS
                    && r.draws.saturating_add(front.c_draws) <= MAX_FUSED_DRAWS
            });
            if can_append {
                let run = active.as_mut().unwrap();
                let prev = run.chunks.last_mut().unwrap();
                debug_assert_eq!(prev.last(), Some(&OP_CLOSE));
                if prev.last() == Some(&OP_CLOSE) {
                    prev.pop();
                    run.words -= 1;
                }
                debug_assert_eq!(words.first(), Some(&(OP_RESET | (1 << 16))));
                words[0] = OP_FUSED_NEXT | (1 << 16);
                run.words += words.len();
                run.draws = run.draws.saturating_add(front.c_draws);
                run.chunks.push(words);
                front.recording = Some(run.rec.clone());
            } else {
                flush_fused(active.take(), &mut recordings);
                let kind = rec.kind;
                let wlen = words.len();
                active = Some(FusedRun {
                    rec,
                    kind,
                    chunks: vec![words],
                    words: wlen,
                    draws: front.c_draws,
                });
            }
        } else {
            flush_fused(active.take(), &mut recordings);
            if let Some(rec) = front.recording.clone() {
                recordings.push(rec);
            }
        }
    }
    flush_fused(active, &mut recordings);
    recordings
}

/// Waits for all `recordings` to finish translating and returns their non-null
/// backing `List` pointers.
pub(crate) fn wait_recordings(recordings: &[Arc<Recording>]) -> Vec<This> {
    let _zone = larp_tracy::zone!("thin: wait for list translation");
    let mut backs = Vec::with_capacity(recordings.len());
    for rec in recordings {
        rec.wait();
        let back = rec.back();
        if !back.is_null() {
            backs.push(back);
        }
    }
    backs
}

/// Closes any unclosed thin lists in `lists`, marks them submitted, waits for
/// their translation to finish, and returns `(recordings, back_lists)`.
///
/// Callers must keep `recordings` alive until the returned `back_lists` have
/// been detached or executed.
pub(crate) fn finish_submitted(lists: &[This]) -> (Vec<Arc<Recording>>, Vec<This>) {
    let recordings = enqueue_submitted(lists);
    let backs = wait_recordings(&recordings);
    (recordings, backs)
}

/// Deferred closure recorded into a thin command list (`OP_EXTERNAL`), run
/// on the backing `List`'s `(HostList, &mut State)` in exact command order
/// without flushing or blocking the title recording thread (`rt.rs`).
pub(super) type External = Box<dyn FnOnce(&crate::host::HostList, &mut crate::draw::State) + Send>;

/// Enqueues `work` into thin list `this` without blocking the calling thread.
/// Returns `true` if enqueued (or `false` if the front list is closed/unbegun).
pub(super) fn put_external(this: This, work: External) -> bool {
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return false;
    }
    front.put(OP_EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    true
}

/// Flushes a thin list and returns its caught-up backing `List` for `with_recording`.
pub(super) fn flush_and_back(this: This) -> This {
    front(this).flush_and_back()
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: `this` is a thin `List` (single-threaded while recording).
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: caller passes `count` valid `T`s.
    unsafe { std::slice::from_raw_parts(items.cast::<u8>(), count * size_of::<T>()) }
}

#[cfg(not(test))]
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 {
        std::ptr::null()
    } else {
        // SAFETY: caller validated `from < w.len()`.
        unsafe { w.as_ptr().add(from).cast() }
    }
}

#[cfg(not(test))]
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    if from >= w.len() {
        std::ptr::null()
    } else {
        unsafe { w.as_ptr().add(from).cast() }
    }
}

fn snapshot_rtv(handle: u64) -> [u64; RECORD_WORDS] {
    let mut words = [0u64; RECORD_WORDS];
    if handle != 0 {
        // SAFETY: `handle` points to a title `RtvRecord` descriptor slot.
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast::<u8>(),
                size_of::<RtvRecord>(),
            );
        }
    }
    words
}

// Packet opcodes.
const OP_RESET: u64 = 1;
const OP_CLOSE: u64 = 2;
const OP_UPLOAD: u64 = 3;
const OP_DRAW: u64 = 4;
const OP_DRAW_INDEXED: u64 = 5;
const OP_DISPATCH: u64 = 6;
const OP_DISPATCH_X: u64 = 7;
const OP_DISPATCH_MESH: u64 = 8;
const OP_DISPATCH_MESH_X: u64 = 9;
const OP_EXECUTE_INDIRECT: u64 = 10;
const OP_COPY_BUFFER_REGION: u64 = 11;
const OP_COPY_TEXTURE_REGION: u64 = 12;
const OP_COPY_RESOURCE: u64 = 13;
const OP_COPY_MEMORY: u64 = 14;
const OP_RESOLVE: u64 = 15;
const OP_TOPOLOGY: u64 = 16;
const OP_VIEWPORTS: u64 = 17;
const OP_SCISSORS: u64 = 18;
const OP_BLEND_FACTOR: u64 = 19;
const OP_STENCIL_REF: u64 = 20;
const OP_DEPTH_BOUNDS: u64 = 21;
const OP_SET_PIPELINE: u64 = 22;
const OP_QUAD_MASK: u64 = 23;
const OP_BARRIER: u64 = 24;
const OP_BARRIER_GROUPS: u64 = 25;
const OP_HEAPS: u64 = 26;
const OP_COMPUTE_TABLE: u64 = 27;
const OP_GRAPHICS_TABLE: u64 = 28;
const OP_COMPUTE_CONSTANT: u64 = 29;
const OP_GRAPHICS_CONSTANT: u64 = 30;
const OP_COMPUTE_CONSTANTS: u64 = 31;
const OP_GRAPHICS_CONSTANTS: u64 = 32;
const OP_COMPUTE_VIEW: u64 = 33;
const OP_GRAPHICS_VIEW: u64 = 34;
const OP_COMPUTE_SRV: u64 = 35;
const OP_GRAPHICS_SRV: u64 = 36;
const OP_COMPUTE_UAV: u64 = 37;
const OP_GRAPHICS_UAV: u64 = 38;
const OP_INDEX_BUFFER: u64 = 39;
const OP_VERTEX_BUFFERS: u64 = 40;
const OP_TARGETS: u64 = 41;
const OP_CLEAR_RTV: u64 = 42;
const OP_CLEAR_DSV: u64 = 43;
const OP_WRITE32: u64 = 44;
const OP_WRITE64: u64 = 45;
const OP_WAIT_VALUE: u64 = 46;
const OP_WAIT_VALUE64: u64 = 47;
const OP_BEGIN_QUERY: u64 = 48;
const OP_END_QUERY: u64 = 49;
const OP_RESOLVE_QUERIES: u64 = 50;
const OP_SYNC_CACHE: u64 = 51;
const OP_SYNC_WAIT: u64 = 52;
const OP_EXTERNAL: u64 = 53;
const OP_UPLOAD_RANGE: u64 = 54;
const OP_FUSED_NEXT: u64 = 55;

/// Pure state-set opcodes where consecutive identical calls are idempotent.
/// Table binds with a fresh transient-fill layout (`args[2] != 0`) and root
/// SRV binds with a captured root size (`args[2] != 0`) are excluded because
/// each carries distinct recording-thread metadata.
#[inline]
fn is_idempotent_state(op: u64, args: &[u64]) -> bool {
    match op {
        OP_TOPOLOGY
        | OP_STENCIL_REF
        | OP_DEPTH_BOUNDS
        | OP_SET_PIPELINE
        | OP_QUAD_MASK
        | OP_COMPUTE_CONSTANT
        | OP_GRAPHICS_CONSTANT
        | OP_COMPUTE_VIEW
        | OP_GRAPHICS_VIEW
        | OP_COMPUTE_UAV
        | OP_GRAPHICS_UAV => true,
        OP_COMPUTE_TABLE | OP_GRAPHICS_TABLE | OP_COMPUTE_SRV | OP_GRAPHICS_SRV => {
            args.get(2).copied().unwrap_or(0) == 0
        }
        _ => false,
    }
}

#[inline]
fn repeats(words: &[u64], last: Option<usize>, op: u64, args: &[u64]) -> bool {
    if !is_idempotent_state(op, args) {
        return false;
    }
    let Some(at) = last else { return false };
    let expected_hdr = op | ((args.len() as u64) << 16);
    words.get(at) == Some(&expected_hdr) && words.get(at + 1..at + 1 + args.len()) == Some(args)
}

// Thin vtable entry points.

extern "system" fn thin_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}

extern "system" fn thin_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}

extern "system" fn thin_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    thin_reset(this, allocator, pipeline)
}

extern "system" fn thin_allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    let size = size as usize;
    let align = (alignment as usize).max(16);
    front(this).allocate_upload(size, align)
}

extern "system" fn thin_draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    front(this).put(
        OP_DRAW,
        &[
            u64::from(vertices) | (u64::from(instances) << 32),
            u64::from(first) | (u64::from(first_instance) << 32),
        ],
    );
}

extern "system" fn thin_draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    front(this).put(
        OP_DRAW_INDEXED,
        &[
            u64::from(indices) | (u64::from(instances) << 32),
            u64::from(first) | (u64::from(base as u32) << 32),
            u64::from(first_instance),
        ],
    );
}

extern "system" fn thin_dispatch(this: This, x: u32, y: u32, z: u32) {
    front(this).put(OP_DISPATCH, &[u64::from(x) | (u64::from(y) << 32), u64::from(z)]);
}

extern "system" fn thin_dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    front(this).put(
        OP_DISPATCH_X,
        &[
            u64::from(x) | (u64::from(y) << 32),
            u64::from(z) | (u64::from(flags) << 32),
        ],
    );
}

extern "system" fn thin_dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    front(this).put(OP_DISPATCH_MESH, &[u64::from(x) | (u64::from(y) << 32), u64::from(z)]);
}

extern "system" fn thin_dispatch_mesh_x(this: This, x: u32, flags: u64, indirect: u64, payload: u64) {
    front(this).put(OP_DISPATCH_MESH_X, &[u64::from(x), flags, indirect, payload]);
}

extern "system" fn thin_execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    front(this).put(
        OP_EXECUTE_INDIRECT,
        &[
            signature as u64,
            u64::from(max),
            arguments as u64,
            offset,
            count as u64,
            count_offset,
        ],
    );
}

extern "system" fn thin_copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    front(this).put(
        OP_COPY_BUFFER_REGION,
        &[dst as u64, dst_offset, src as u64, src_offset, len],
    );
}

extern "system" fn thin_copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    // SAFETY: `dst` and `src` are non-null title `CopyLocation` pointers;
    // `CopyLocation::encode` reads only active initialized fields.
    let (dst_w, src_w) = unsafe { (CopyLocation::encode(dst), CopyLocation::encode(src)) };
    let mut args = [0u64; 12];
    args[0] = u64::from(x) | (u64::from(y) << 32);
    args[1] = u64::from(z) | (u64::from(boxed) << 32);
    args[2..7].copy_from_slice(&dst_w);
    args[7..12].copy_from_slice(&src_w);
    front(this).put_with(
        OP_COPY_TEXTURE_REGION,
        &args,
        &[bytes_of(source_box, usize::from(boxed))],
    );
}

#[allow(clippy::too_many_arguments)]
extern "system" fn thin_copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    thin_copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn thin_copy_resource(this: This, dst: This, src: This) {
    front(this).put(OP_COPY_RESOURCE, &[dst as u64, src as u64]);
}

extern "system" fn thin_copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    thin_copy_resource(this, dst, src);
}

extern "system" fn thin_copy_memory(this: This, dst: u64, src: u64, len: u64, flags: u32) {
    front(this).put(OP_COPY_MEMORY, &[dst, src, len, u64::from(flags)]);
}

extern "system" fn thin_resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) {
    front(this).put(
        OP_RESOLVE,
        &[
            dst as u64,
            src as u64,
            u64::from(dst_sub) | (u64::from(src_sub) << 32),
            u64::from(format),
        ],
    );
}

extern "system" fn thin_topology(this: This, topology: u32) {
    front(this).put(OP_TOPOLOGY, &[u64::from(topology)]);
}

extern "system" fn thin_viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(OP_VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn thin_scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(OP_SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn thin_blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(
        OP_BLEND_FACTOR,
        &[u64::from(given)],
        &[bytes_of(factor, usize::from(given))],
    );
}

extern "system" fn thin_stencil_ref(this: This, reference: u32) {
    front(this).put(OP_STENCIL_REF, &[u64::from(reference)]);
}

extern "system" fn thin_depth_bounds(this: This, min: f32, max: f32) {
    front(this).put(
        OP_DEPTH_BOUNDS,
        &[u64::from(min.to_bits()) | (u64::from(max.to_bits()) << 32)],
    );
}

extern "system" fn thin_set_pipeline(this: This, pipeline: This) {
    front(this).put(OP_SET_PIPELINE, &[pipeline as u64]);
}

extern "system" fn thin_quad_mask(this: This, mask: u64) {
    front(this).put(OP_QUAD_MASK, &[mask]);
}

extern "system" fn thin_barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() && count > 0 {
        let mut encoded = Vec::with_capacity(count as usize * 4);
        for i in 0..(count as usize) {
            // SAFETY: caller passes `count` valid `Barrier` entries; `encode`
            // reads only active fields for each barrier kind.
            encoded.extend_from_slice(&unsafe { Barrier::encode(barriers.add(i)) });
        }
        front(this).put_with(
            OP_BARRIER,
            &[u64::from(count)],
            &[bytes_of(encoded.as_ptr(), encoded.len())],
        );
    }
    0
}

extern "system" fn thin_barrier_groups(this: This, count: u32, groups: *const u8) {
    if count == 0 {
        return;
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with_borrow_mut(|buf| {
        let packed_count = crate::barriers::pack_groups(count, groups, buf);
        front(this).put_with(
            OP_BARRIER_GROUPS,
            &[u64::from(packed_count), buf.len() as u64],
            &[buf.as_slice()],
        );
    });
}

extern "system" fn thin_heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(OP_HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}

extern "system" fn thin_compute_table(this: This, slot: u32, handle: u64) {
    let layout = crate::tablefill::noted(handle).unwrap_or(0);
    front(this).put(OP_COMPUTE_TABLE, &[u64::from(slot), handle, layout]);
}

extern "system" fn thin_graphics_table(this: This, slot: u32, handle: u64) {
    let layout = crate::tablefill::noted(handle).unwrap_or(0);
    front(this).put(OP_GRAPHICS_TABLE, &[u64::from(slot), handle, layout]);
}

extern "system" fn thin_compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    front(this).put(
        OP_COMPUTE_CONSTANT,
        &[u64::from(slot) | (u64::from(offset) << 32), u64::from(value)],
    );
}

extern "system" fn thin_graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    front(this).put(
        OP_GRAPHICS_CONSTANT,
        &[u64::from(slot) | (u64::from(offset) << 32), u64::from(value)],
    );
}

fn put_constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | (u64::from(offset) << 32), u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}

extern "system" fn thin_compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    put_constants(this, OP_COMPUTE_CONSTANTS, slot, count, values, offset);
}

extern "system" fn thin_graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    put_constants(this, OP_GRAPHICS_CONSTANTS, slot, count, values, offset);
}

extern "system" fn thin_compute_view(this: This, slot: u32, address: u64) {
    front(this).put(OP_COMPUTE_VIEW, &[u64::from(slot), address]);
}

extern "system" fn thin_graphics_view(this: This, slot: u32, address: u64) {
    front(this).put(OP_GRAPHICS_VIEW, &[u64::from(slot), address]);
}

extern "system" fn thin_compute_srv(this: This, slot: u32, address: u64) {
    let size = crate::rootsize::take_for_thin(true, address).unwrap_or(0);
    front(this).put(OP_COMPUTE_SRV, &[u64::from(slot), address, size]);
}

extern "system" fn thin_graphics_srv(this: This, slot: u32, address: u64) {
    let size = crate::rootsize::take_for_thin(false, address).unwrap_or(0);
    front(this).put(OP_GRAPHICS_SRV, &[u64::from(slot), address, size]);
}

extern "system" fn thin_compute_uav(this: This, slot: u32, address: u64) {
    front(this).put(OP_COMPUTE_UAV, &[u64::from(slot), address]);
}

extern "system" fn thin_graphics_uav(this: This, slot: u32, address: u64) {
    front(this).put(OP_GRAPHICS_UAV, &[u64::from(slot), address]);
}

extern "system" fn thin_index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(
        OP_INDEX_BUFFER,
        &[u64::from(given)],
        &[bytes_of(view, usize::from(given))],
    );
}

extern "system" fn thin_vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        OP_VERTEX_BUFFERS,
        &[u64::from(start) | (u64::from(count) << 32), u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}

extern "system" fn thin_targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: title passes a depth handle pointer or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD_WORDS * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: title passes `count` handles, or the base of a 128-byte-strided range.
        let handle = unsafe {
            if one_range != 0 {
                *handles + 128 * i as u64
            } else {
                *handles.add(i)
            }
        };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD_WORDS..(i + 1) * RECORD_WORDS].copy_from_slice(&snapshot_rtv(handle));
    }
    records[count * RECORD_WORDS..(count + 1) * RECORD_WORDS].copy_from_slice(&snapshot_rtv(depth));
    let used = &records[..(count + 1) * RECORD_WORDS];
    front(this).put_with(
        OP_TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(used.as_ptr(), used.len())],
    );
}

extern "system" fn thin_clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = snapshot_rtv(handle);
    front(this).put_with(
        OP_CLEAR_RTV,
        &[u64::from(count)],
        &[
            bytes_of(view.as_ptr(), RECORD_WORDS),
            bytes_of(color, 1),
            bytes_of(rects, count as usize),
        ],
    );
}

extern "system" fn thin_clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 || flags & 3 == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = snapshot_rtv(handle);
    front(this).put_with(
        OP_CLEAR_DSV,
        &[
            u64::from(count),
            u64::from(flags) | (u64::from(stencil) << 32),
            u64::from(depth.to_bits()),
        ],
        &[
            bytes_of(view.as_ptr(), RECORD_WORDS),
            bytes_of(rects, count as usize),
        ],
    );
}

extern "system" fn thin_write32(this: This, address: u64, value: u32, flush: u32, flags: u32) {
    front(this).put(
        OP_WRITE32,
        &[address, u64::from(value) | (u64::from(flush) << 32), u64::from(flags)],
    );
}

extern "system" fn thin_write64(this: This, address: u64, value: u64, flush: u32, flags: u32) {
    front(this).put(
        OP_WRITE64,
        &[address, value, u64::from(flush) | (u64::from(flags) << 32)],
    );
}

extern "system" fn thin_wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    flags: u32,
) {
    front(this).put(
        OP_WAIT_VALUE,
        &[
            address,
            u64::from(comparison) | (u64::from(reference) << 32),
            u64::from(mask) | (u64::from(flags) << 32),
        ],
    );
}

extern "system" fn thin_wait_value64(this: This, address: u64, comparison: u32, reference: u64, flags: u32) {
    front(this).put(
        OP_WAIT_VALUE64,
        &[address, reference, u64::from(comparison) | (u64::from(flags) << 32)],
    );
}

extern "system" fn thin_begin_query(this: This, heap: This, kind: u32, index: u32) {
    front(this).put(
        OP_BEGIN_QUERY,
        &[heap as u64, u64::from(kind) | (u64::from(index) << 32)],
    );
}

extern "system" fn thin_end_query(this: This, heap: This, kind: u32, index: u32) {
    front(this).put(
        OP_END_QUERY,
        &[heap as u64, u64::from(kind) | (u64::from(index) << 32)],
    );
}

extern "system" fn thin_resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    front(this).put(
        OP_RESOLVE_QUERIES,
        &[
            heap as u64,
            u64::from(kind) | (u64::from(first) << 32),
            u64::from(count),
            buffer as u64,
            offset,
        ],
    );
}

extern "system" fn thin_sync_cache(this: This, flags: u32, control: u32, address: u64, size: u64) {
    front(this).put(
        OP_SYNC_CACHE,
        &[u64::from(flags) | (u64::from(control) << 32), address, size],
    );
}

extern "system" fn thin_sync_wait(this: This, flags: u32, control: u32, address: u64, size: u64) {
    front(this).put(
        OP_SYNC_WAIT,
        &[u64::from(flags) | (u64::from(control) << 32), address, size],
    );
}

/// Returns true when `stream` is a complete empty recording consisting solely
/// of `OP_RESET` followed immediately by `OP_CLOSE` with zero intervening ops.
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
fn is_empty_reset_close(stream: &[u64]) -> bool {
    if stream.len() != 3 {
        return false;
    }
    let h0 = stream[0];
    let op0 = h0 & 0xffff;
    let len0 = (h0 >> 16) as usize;
    if op0 != OP_RESET || len0 != 1 {
        return false;
    }
    let h1 = stream[2];
    let op1 = h1 & 0xffff;
    let len1 = (h1 >> 16) as usize;
    op1 == OP_CLOSE && len1 == 0
}

/// Replays one chunk of thin packets onto the backing `List`.
#[cfg(not(test))]
fn translate(list: This, stream: &[u64], abandoned: impl Fn() -> bool) -> bool {
    #[cfg(not(feature = "diagnostics"))]
    if is_empty_reset_close(stream) && !crate::cardzones::on() {
        super::reset_empty(list);
        return true;
    }
    let stall_on = thin_stall_threshold_us() > 0;
    let mut i = 0usize;
    let mut calls = 0u64;
    let mut closed = false;
    let mut skip = abandoned();
    let mut max_op = 0u64;
    let mut max_op_us = 0u64;
    while i < stream.len() {
        let hdr = stream[i];
        let op = hdr & 0xffff;
        let len = (hdr >> 16) as usize;
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls & 63 == 0 {
            skip = abandoned();
        }
        let op_t0 = if stall_on && matches!(
            op,
            OP_RESET
                | OP_CLOSE
                | OP_DRAW
                | OP_DRAW_INDEXED
                | OP_DISPATCH
                | OP_DISPATCH_X
                | OP_DISPATCH_MESH
                | OP_DISPATCH_MESH_X
                | OP_EXECUTE_INDIRECT
                | OP_COPY_BUFFER_REGION
                | OP_COPY_TEXTURE_REGION
                | OP_COPY_RESOURCE
                | OP_COPY_MEMORY
                | OP_RESOLVE
                | OP_BARRIER
                | OP_BARRIER_GROUPS
                | OP_EXTERNAL
        ) {
            Some(Instant::now())
        } else {
            None
        };
        if op == OP_UPLOAD {
            // SAFETY: raw `Arc<UploadSlab>` from `Arc::into_raw` in `Front::allocate_upload`, named once.
            let slab = unsafe { Arc::from_raw(w[0] as *const super::UploadSlab) };
            if !skip {
                super::push_upload_slab(list, slab, w[1], w[2]);
            }
            continue;
        }
        if op == OP_UPLOAD_RANGE {
            if !skip {
                super::note_upload_range(list, w[0], w[1]);
            }
            continue;
        }
        if op == OP_EXTERNAL {
            // SAFETY: boxed `External` allocated by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut External) };
            if !skip {
                super::with_state(list, work);
            }
            if let Some(t0) = op_t0 {
                let us = t0.elapsed().as_micros() as u64;
                if us > max_op_us {
                    max_op_us = us;
                    max_op = op;
                }
            }
            continue;
        }
        if skip && op != OP_CLOSE && op != OP_RESET {
            continue;
        }
        match op {
            OP_RESET => {
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            OP_FUSED_NEXT => {
                #[cfg(not(feature = "diagnostics"))]
                super::fused_next(list, w[0] as This);
            }
            OP_CLOSE => {
                super::close(list);
                closed = true;
            }
            OP_DRAW => state::draw(list, w[0] as u32, (w[0] >> 32) as u32, w[1] as u32, (w[1] >> 32) as u32),
            OP_DRAW_INDEXED => state::draw_indexed(
                list,
                w[0] as u32,
                (w[0] >> 32) as u32,
                w[1] as u32,
                (w[1] >> 32) as i32,
                w[2] as u32,
            ),
            OP_DISPATCH => state::dispatch(list, w[0] as u32, (w[0] >> 32) as u32, w[1] as u32),
            OP_DISPATCH_X => super::dispatch_x(
                list,
                w[0] as u32,
                (w[0] >> 32) as u32,
                w[1] as u32,
                (w[1] >> 32) as u32,
            ),
            OP_DISPATCH_MESH => state::dispatch_mesh(list, w[0] as u32, (w[0] >> 32) as u32, w[1] as u32),
            OP_DISPATCH_MESH_X => state::dispatch_mesh_x(list, w[0] as u32, w[1], w[2], w[3]),
            OP_EXECUTE_INDIRECT => super::execute_indirect(
                list,
                w[0] as This,
                w[1] as u32,
                w[2] as This,
                w[3],
                w[4] as This,
                w[5],
            ),
            OP_COPY_BUFFER_REGION => super::copy_buffer_region(list, w[0] as This, w[1], w[2] as This, w[3], w[4]),
            OP_COPY_TEXTURE_REGION => {
                let x = w[0] as u32;
                let y = (w[0] >> 32) as u32;
                let z = w[1] as u32;
                let boxed = (w[1] >> 32) != 0;
                let dst = CopyLocation::decode(&w[2..7]);
                let src = CopyLocation::decode(&w[7..12]);
                let sbox: *const [u32; 6] = if boxed {
                    at(w, 12, 1)
                } else {
                    std::ptr::null()
                };
                super::copy_texture_region(list, &raw const dst, x, y, z, &raw const src, sbox);
            }
            OP_COPY_RESOURCE => super::copy_resource(list, w[0] as This, w[1] as This),
            OP_COPY_MEMORY => super::copy_memory(list, w[0], w[1], w[2], w[3] as u32),
            OP_RESOLVE => super::resolve(
                list,
                w[0] as This,
                w[2] as u32,
                w[1] as This,
                (w[2] >> 32) as u32,
                w[3] as u32,
            ),
            OP_TOPOLOGY => state::topology(list, w[0] as u32),
            OP_VIEWPORTS => state::viewports(list, w[0] as u32, at(w, 1, w[0] as usize)),
            OP_SCISSORS => state::scissors(list, w[0] as u32, at(w, 1, w[0] as usize)),
            OP_BLEND_FACTOR => state::blend_factor(list, at(w, 1, w[0] as usize)),
            OP_STENCIL_REF => state::stencil_ref(list, w[0] as u32),
            OP_DEPTH_BOUNDS => state::depth_bounds(
                list,
                f32::from_bits(w[0] as u32),
                f32::from_bits((w[0] >> 32) as u32),
            ),
            OP_SET_PIPELINE => super::set_pipeline(list, w[0] as This),
            OP_QUAD_MASK => state::quad_mask(list, w[0]),
            OP_BARRIER => {
                let count = w[0] as usize;
                let mut decoded = Vec::with_capacity(count);
                for k in 0..count {
                    decoded.push(Barrier::decode(&w[1 + k * 4..1 + (k + 1) * 4]));
                }
                let _ = super::barrier(list, count as u32, decoded.as_ptr());
            }
            OP_BARRIER_GROUPS => {
                let packed_count = w[0] as u32;
                let byte_len = w[1] as usize;
                if let Some(host) = super::host_list(list) {
                    let bytes = if byte_len == 0 {
                        &[][..]
                    } else {
                        // SAFETY: `w[2..]` holds at least `byte_len` packed bytes.
                        unsafe { std::slice::from_raw_parts(w.as_ptr().add(2).cast::<u8>(), byte_len) }
                    };
                    let _orders = crate::barriers::title_packed_groups(host, packed_count, bytes);
                    #[cfg(feature = "diagnostics")]
                    if _orders {
                        crate::barriers::title_ordered_indirect(host);
                    }
                }
            }
            OP_HEAPS => state::heaps(list, w[0] as u32, at(w, 1, w[0] as usize)),
            OP_COMPUTE_TABLE => {
                crate::tablefill::restore_note(w[1], w[2]);
                state::compute_table(list, w[0] as u32, w[1]);
            }
            OP_GRAPHICS_TABLE => {
                crate::tablefill::restore_note(w[1], w[2]);
                state::graphics_table(list, w[0] as u32, w[1]);
            }
            OP_COMPUTE_CONSTANT => state::compute_constant(list, w[0] as u32, w[1] as u32, (w[0] >> 32) as u32),
            OP_GRAPHICS_CONSTANT => state::graphics_constant(list, w[0] as u32, w[1] as u32, (w[0] >> 32) as u32),
            OP_COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            OP_GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            OP_COMPUTE_VIEW => state::compute_view(list, w[0] as u32, w[1]),
            OP_GRAPHICS_VIEW => state::graphics_view(list, w[0] as u32, w[1]),
            OP_COMPUTE_SRV => {
                crate::rootsize::restore_for_thin(true, w[1], w[2]);
                state::compute_srv(list, w[0] as u32, w[1]);
            }
            OP_GRAPHICS_SRV => {
                crate::rootsize::restore_for_thin(false, w[1], w[2]);
                state::graphics_srv(list, w[0] as u32, w[1]);
            }
            OP_COMPUTE_UAV => state::compute_uav(list, w[0] as u32, w[1]),
            OP_GRAPHICS_UAV => state::graphics_uav(list, w[0] as u32, w[1]),
            OP_INDEX_BUFFER => state::index_buffer(list, at(w, 1, w[0] as usize)),
            OP_VERTEX_BUFFERS => state::vertex_buffers(
                list,
                w[0] as u32,
                (w[0] >> 32) as u32,
                if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() },
            ),
            OP_TARGETS => {
                let count = (w[0] as usize).min(8);
                let present = w[1];
                let has_depth = w[2] != 0;
                let mut handles = [0u64; 8];
                for (k, h) in handles.iter_mut().enumerate().take(count) {
                    if (present >> k) & 1 != 0 {
                        // SAFETY: `w[3 + k * RECORD_WORDS..]` holds the snapshotted `RtvRecord`.
                        *h = unsafe { w.as_ptr().add(3 + k * RECORD_WORDS) as u64 };
                    }
                }
                let depth_handle = if has_depth {
                    unsafe { w.as_ptr().add(3 + count * RECORD_WORDS) as u64 }
                } else {
                    0
                };
                let depth_ptr = if has_depth { &raw const depth_handle } else { std::ptr::null() };
                state::targets(
                    list,
                    count as u32,
                    if count > 0 { handles.as_ptr() } else { std::ptr::null() },
                    0,
                    depth_ptr,
                );
            }
            OP_CLEAR_RTV => {
                let count = w[0] as u32;
                // SAFETY: `w[1..]` holds `[RtvRecord, [f32; 4], [Rect; count]]`.
                let handle = unsafe { w.as_ptr().add(1) as u64 };
                let color: *const [f32; 4] = at(w, 1 + RECORD_WORDS, 1);
                let rects: *const Rect = at(w, 1 + RECORD_WORDS + 2, count as usize);
                super::clear_rtv(list, handle, color, count, rects);
            }
            OP_CLEAR_DSV => {
                let count = w[0] as u32;
                let flags = w[1] as u32;
                let stencil = (w[1] >> 32) as u8;
                let depth = f32::from_bits(w[2] as u32);
                // SAFETY: `w[3..]` holds `[RtvRecord, [Rect; count]]`.
                let handle = unsafe { w.as_ptr().add(3) as u64 };
                let rects: *const Rect = at(w, 3 + RECORD_WORDS, count as usize);
                super::clear_dsv(list, handle, flags, depth, stencil, count, rects);
            }
            OP_WRITE32 => super::write32(list, w[0], w[1] as u32, (w[1] >> 32) as u32, w[2] as u32),
            OP_WRITE64 => super::write64(list, w[0], w[1], w[2] as u32, (w[2] >> 32) as u32),
            OP_WAIT_VALUE => super::wait_value(
                list,
                w[0],
                w[1] as u32,
                (w[1] >> 32) as u32,
                w[2] as u32,
                (w[2] >> 32) as u32,
            ),
            OP_WAIT_VALUE64 => super::wait_value64(list, w[0], w[2] as u32, w[1], (w[2] >> 32) as u32),
            OP_BEGIN_QUERY => super::begin_query(list, w[0] as This, w[1] as u32, (w[1] >> 32) as u32),
            OP_END_QUERY => super::end_query(list, w[0] as This, w[1] as u32, (w[1] >> 32) as u32),
            OP_RESOLVE_QUERIES => super::resolve_queries(
                list,
                w[0] as This,
                w[1] as u32,
                (w[1] >> 32) as u32,
                w[2] as u32,
                w[3] as This,
                w[4],
            ),
            OP_SYNC_CACHE => super::sync_cache(list, w[0] as u32, (w[0] >> 32) as u32, w[1], w[2]),
            OP_SYNC_WAIT => super::sync_wait(list, w[0] as u32, (w[0] >> 32) as u32, w[1], w[2]),
            _ => {}
        }
        if let Some(t0) = op_t0 {
            let us = t0.elapsed().as_micros() as u64;
            if us > max_op_us {
                max_op_us = us;
                max_op = op;
            }
        }
    }
    if stall_on && max_op_us > 0 {
        THIN_STALL_ACC.with(|c| {
            let mut a = c.get();
            a.max_op = max_op;
            a.max_op_us = max_op_us;
            c.set(a);
        });
    }
    closed
}

const THIN_METHODS: [(usize, *const ()); 52] = [
    (0, super::list_query as *const ()),
    (2, super::list_release as *const ()),
    (7, object::parent_device as *const ()),
    (8, super::list_type as *const ()),
    (9, thin_close as *const ()),
    (10, thin_reset as *const ()),
    (12, thin_draw as *const ()),
    (13, thin_draw_indexed as *const ()),
    (14, thin_dispatch as *const ()),
    (15, thin_copy_buffer_region as *const ()),
    (16, thin_copy_texture_region as *const ()),
    (17, thin_copy_resource as *const ()),
    (19, thin_resolve as *const ()),
    (20, thin_topology as *const ()),
    (21, thin_viewports as *const ()),
    (22, thin_scissors as *const ()),
    (23, thin_blend_factor as *const ()),
    (24, thin_stencil_ref as *const ()),
    (25, thin_set_pipeline as *const ()),
    (26, thin_barrier as *const ()),
    (32, thin_heaps as *const ()),
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (35, thin_compute_table as *const ()),
    (36, thin_graphics_table as *const ()),
    (37, thin_compute_constant as *const ()),
    (38, thin_graphics_constant as *const ()),
    (39, thin_compute_constants as *const ()),
    (40, thin_graphics_constants as *const ()),
    (41, thin_compute_view as *const ()),
    (42, thin_graphics_view as *const ()),
    (43, thin_compute_srv as *const ()),
    (44, thin_graphics_srv as *const ()),
    (45, thin_compute_uav as *const ()),
    (46, thin_graphics_uav as *const ()),
    (47, thin_index_buffer as *const ()),
    (48, thin_vertex_buffers as *const ()),
    (50, thin_targets as *const ()),
    (51, thin_clear_dsv as *const ()),
    (52, thin_clear_rtv as *const ()),
    (59, thin_execute_indirect as *const ()),
    (60, thin_copy_memory as *const ()),
    (68, thin_depth_bounds as *const ()),
    (69, thin_write32 as *const ()),
    (70, thin_write64 as *const ()),
    (71, thin_wait_value as *const ()),
    (72, thin_wait_value64 as *const ()),
    (73, super::ignored_state as *const ()),
    (83, thin_copy_texture_region_x as *const ()),
    (84, thin_copy_resource_x as *const ()),
    (124, super::ignored_state as *const ()),
    (127, thin_dispatch_mesh as *const ()),
];

const THIN_MORE_METHODS: [(usize, *const ()); 9] = [
    (28, thin_begin_query as *const ()),
    (29, thin_end_query as *const ()),
    (30, thin_resolve_queries as *const ()),
    (78, thin_dispatch_x as *const ()),
    (98, thin_dispatch_mesh_x as *const ()),
    (99, super::driver_hint as *const ()),
    (129, thin_sync_cache as *const ()),
    (130, thin_sync_wait as *const ()),
    (137, thin_reset_x as *const ()),
];

const THIN_NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, thin_quad_mask as *const ()),
    (146, thin_barrier_groups as *const ()),
    (148, thin_allocate_upload as *const ()),
];

pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < THIN_METHODS.len() + THIN_MORE_METHODS.len() {
        let (slot, method) = if i < THIN_METHODS.len() {
            THIN_METHODS[i]
        } else {
            THIN_MORE_METHODS[i - THIN_METHODS.len()]
        };
        f[if newer { super::newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < THIN_NEWER_METHODS.len() {
        f[THIN_NEWER_METHODS[i].0] = THIN_NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static LOG: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
        /// Simulates backing-list `uploads.slabs` retention for unit tests.
        static BACK_SLABS: std::cell::RefCell<Vec<(usize, Arc<super::super::UploadSlab>)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    pub(super) fn reset_back_uploads(back: usize) {
        BACK_SLABS.with_borrow_mut(|slabs| slabs.retain(|(b, _)| *b != back));
    }

    pub(super) fn translate(list: This, stream: &[u64], abandoned: impl Fn() -> bool) -> bool {
        let mut i = 0;
        let mut closed = false;
        while i < stream.len() {
            let hdr = stream[i];
            let op = hdr & 0xffff;
            let len = (hdr >> 16) as usize;
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            let skip = abandoned();
            if op == OP_UPLOAD && !w.is_empty() {
                // SAFETY: raw `Arc<UploadSlab>` from `Front::allocate_upload`, named once.
                let slab = unsafe { Arc::from_raw(w[0] as *const super::UploadSlab) };
                if !skip {
                    BACK_SLABS.with_borrow_mut(|slabs| slabs.push((list as usize, slab)));
                }
            }
            if skip && op != OP_CLOSE && op != OP_RESET {
                continue;
            }
            LOG.with_borrow_mut(|log| log.push(op));
            if op == OP_CLOSE {
                closed = true;
            }
        }
        closed
    }

    #[test]
    fn thin_front_coalesces_repeats_and_replays_in_order() {
        LOG.with_borrow_mut(|log| log.clear());
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        f.put(OP_TOPOLOGY, &[4]);
        f.put(OP_TOPOLOGY, &[4]); // coalesced
        f.put(OP_TOPOLOGY, &[3]); // distinct -> kept
        f.put(OP_DRAW, &[3, 0]);
        f.put(OP_DRAW, &[3, 0]); // draws never coalesced
        f.close();
        f.hand_over();

        let rec = f.recording.clone().unwrap();
        // Drain directly on this thread (no background worker needed in unit test).
        rec.run();
        rec.wait();

        let ops = LOG.with_borrow_mut(std::mem::take);
        assert_eq!(ops, vec![OP_RESET, OP_TOPOLOGY, OP_TOPOLOGY, OP_DRAW, OP_DRAW, OP_CLOSE]);
    }

    #[test]
    fn thin_upload_pointer_stability_zeroing_and_slab_reuse() {
        LOG.with_borrow_mut(|log| log.clear());
        let mut f = Front::default();
        f.begin(0, std::ptr::null());

        let p1 = f.allocate_upload(256, 64);
        assert!(!p1.is_null());
        assert_eq!(p1 as usize % 64, 0);
        // SAFETY: `p1` points to 256 zero-initialized bytes in the active slab.
        unsafe {
            assert!(std::slice::from_raw_parts(p1, 256).iter().all(|&b| b == 0));
            std::ptr::write_bytes(p1, 0xA5, 256);
        }

        // Second allocation hits the same slab (no new slab, disjoint pointer).
        let p2 = f.allocate_upload(512, 256);
        assert!(!p2.is_null());
        assert_eq!(p2 as usize % 256, 0);
        assert!(p2 as usize >= p1 as usize + 256);
        // SAFETY: `p1` remains intact and `p2` is zeroed.
        unsafe {
            assert!(std::slice::from_raw_parts(p1, 256).iter().all(|&b| b == 0xA5));
            assert!(std::slice::from_raw_parts(p2, 512).iter().all(|&b| b == 0));
            std::ptr::write_bytes(p2, 0x5A, 512);
        }

        // Oversized allocation gets its own slab without disturbing `p1`/`p2` or the active slab.
        let big = f.allocate_upload(super::super::UPLOAD_CHUNK + 128, 64);
        assert!(!big.is_null());
        assert_eq!(big as usize % 64, 0);

        // Next small allocation still bump-allocates from the existing 64 KiB slab.
        let p3 = f.allocate_upload(128, 16);
        assert!(!p3.is_null());
        assert!(p3 as usize >= p2 as usize + 512);
        // SAFETY: prior pointers are still valid and unmodified.
        unsafe {
            assert!(std::slice::from_raw_parts(p1, 256).iter().all(|&b| b == 0xA5));
            assert!(std::slice::from_raw_parts(p2, 512).iter().all(|&b| b == 0x5A));
        }

        f.close();
        f.hand_over();
        assert!(f.upload_slab.is_none(), "close() releases Front's slab reference");

        let rec = f.recording.clone().unwrap();
        rec.run();
        rec.wait();
        // Simulate submit/recycle releasing backing list slabs.
        let back = held(&rec.inner).back;
        reset_back_uploads(back);

        let ops = LOG.with_borrow_mut(std::mem::take);
        assert_eq!(
            ops,
            vec![OP_RESET, OP_UPLOAD, OP_UPLOAD_RANGE, OP_UPLOAD, OP_UPLOAD_RANGE, OP_CLOSE]
        );

        // Next recording reuses the recycled slab from UPLOAD_POOL and zeroes it before returning.
        f.begin(0, std::ptr::null());
        let p4 = f.allocate_upload(256, 64);
        assert!(!p4.is_null());
        // SAFETY: `p4` is zeroed even when backed by a recycled dirty slab.
        unsafe {
            assert!(std::slice::from_raw_parts(p4, 256).iter().all(|&b| b == 0));
        }
        f.leave();
    }

    #[test]
    fn thin_upload_abandon_frees_slabs_without_leak() {
        // 1. Abandon while OP_UPLOAD is still in `Front::words` (unhanded).
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let p = f.allocate_upload(128, 16);
        assert!(!p.is_null());
        let weak1 = Arc::downgrade(f.upload_slab.as_ref().expect("slab active"));
        assert_eq!(weak1.strong_count(), 2, "Front + OP_UPLOAD packet hold slab");
        f.leave();
        assert_eq!(weak1.strong_count(), 0, "unhanded abandon must not leak UploadSlab");

        // 2. Abandon after hand_over: worker runs with `abandoned = true` and releases slab.
        f.begin(0, std::ptr::null());
        let p2 = f.allocate_upload(128, 16);
        assert!(!p2.is_null());
        let weak2 = Arc::downgrade(f.upload_slab.as_ref().expect("slab active"));
        let rec = f.recording.clone().unwrap();
        f.hand_over();
        rec.abandoned.store(true, Release);
        rec.run();
        // Remove the test recording from READY so global test state stays clean.
        held(&READY).retain(|r| !Arc::ptr_eq(r, &rec));
        drop(rec);
        f.leave();
        assert_eq!(weak2.strong_count(), 0, "handed abandon must not leak UploadSlab");

        // 3. Recording dropped with untranslated chunk in `inner.chunks` releases slab.
        f.begin(0, std::ptr::null());
        let p3 = f.allocate_upload(128, 16);
        assert!(!p3.is_null());
        let weak3 = Arc::downgrade(f.upload_slab.as_ref().expect("slab active"));
        let rec3 = f.recording.clone().unwrap();
        f.hand_over();
        held(&READY).retain(|r| !Arc::ptr_eq(r, &rec3));
        f.upload_slab = None;
        f.recording = None;
        drop(rec3);
        assert_eq!(weak3.strong_count(), 0, "Recording::drop must free untranslated UploadSlab");

        // 4. Slab attached to `back` BEFORE `Front::leave` sets `abandoned` is released on `Recording::drop`.
        f.begin(0, std::ptr::null());
        let p4 = f.allocate_upload(128, 16);
        assert!(!p4.is_null());
        let weak4 = Arc::downgrade(f.upload_slab.as_ref().expect("slab active"));
        let rec4 = f.recording.clone().unwrap();
        f.hand_over();
        rec4.run(); // translates OP_UPLOAD while NOT abandoned -> slab attached to `back`
        assert_eq!(weak4.strong_count(), 2, "Front + backing list hold attached slab");
        held(&READY).retain(|r| !Arc::ptr_eq(r, &rec4));
        drop(rec4);
        f.leave(); // marks abandoned and drops Recording -> must reset `back` uploads
        assert_eq!(weak4.strong_count(), 0, "abandoned Recording::drop must release attached back slabs");
    }

    #[test]
    fn tls_words_cache_bounded_cap() {
        TLS_WORDS.with_borrow_mut(|v| v.clear());
        let local_pool: Mutex<Vec<Vec<u64>>> = Mutex::new(
            (0..16).map(|_| Vec::with_capacity(CHUNK + 256)).collect(),
        );
        // First take_words_from() pops 1 and refills TLS up to TLS_WORDS_CAP.
        let _w0 = take_words_from(&local_pool);
        let tls_len = TLS_WORDS.with_borrow(|v| v.len());
        assert_eq!(tls_len, TLS_WORDS_CAP);
        assert_eq!(held(&local_pool).len(), 16 - 1 - TLS_WORDS_CAP);

        // Next TLS_WORDS_CAP calls drain TLS without touching local_pool.
        for _ in 0..TLS_WORDS_CAP {
            let _w = take_words_from(&local_pool);
        }
        assert_eq!(TLS_WORDS.with_borrow(|v| v.len()), 0);
        assert_eq!(held(&local_pool).len(), 16 - 1 - TLS_WORDS_CAP);
    }

    #[test]
    fn empty_reset_close_detector() {
        // Pure OP_RESET(pipeline) + OP_CLOSE matches.
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        f.put(OP_CLOSE, &[]);
        assert!(is_empty_reset_close(&f.words));
        f.leave();

        // Any intervening op must NOT match.
        f.begin(0, std::ptr::null());
        f.put(OP_TOPOLOGY, &[4]);
        f.put(OP_CLOSE, &[]);
        assert!(!is_empty_reset_close(&f.words));
        f.leave();

        // Unclosed OP_RESET alone must NOT match.
        f.begin(0, std::ptr::null());
        assert!(!is_empty_reset_close(&f.words));
        f.leave();
    }

    #[test]
    fn deferred_fuse_gates_partial_handoffs_and_cut_ops() {
        // Normal single-chunk list defers hand_over until submission.
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        f.put(OP_TOPOLOGY, &[4]);
        f.close();
        assert_eq!(f.deferred_fuse, fuse_on());
        assert_eq!(f.c_chunks, 0);
        f.leave();

        // A mid-recording hand_over() (e.g. flush_and_back) must prevent deferred fusion.
        f.begin(0, std::ptr::null());
        f.put(OP_TOPOLOGY, &[4]);
        let rec = f.recording.clone().unwrap();
        f.hand_over();
        assert_eq!(f.c_chunks, 1);
        f.put(OP_DRAW, &[3, 0]);
        f.close();
        assert!(!f.deferred_fuse);
        rec.run();
        held(&READY).retain(|r| !Arc::ptr_eq(r, &rec));
        f.leave();

        // Cut / query / indirect ops must also prevent deferred fusion.
        for op in [OP_WRITE32, OP_BEGIN_QUERY, OP_EXECUTE_INDIRECT] {
            f.begin(0, std::ptr::null());
            f.put(op, &[0, 0]);
            let rec = f.recording.clone().unwrap();
            f.close();
            assert!(!f.deferred_fuse, "op {op} must not defer for fusion");
            rec.run();
            held(&READY).retain(|r| !Arc::ptr_eq(r, &rec));
            f.leave();
        }
    }
}
