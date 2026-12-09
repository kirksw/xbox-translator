//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. When multiple equal-largest domains
/// exist, intersect each candidate with `fast & allowed` before ordering and
/// pick the lowest-numbered domain that can provide all console processors;
/// otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, allowed: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut raw_masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    raw_masks.sort_unstable();
    raw_masks.dedup();
    if raw_masks.len() > 1 {
        let mut allowed_masks: Vec<u64> = raw_masks
            .iter()
            .map(|&mask| mask & allowed)
            .filter(|&mask| mask != 0)
            .collect();
        allowed_masks.sort_unstable();
        allowed_masks.dedup();
        allowed_masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
        if let Some(mask) = allowed_masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
        {
            return mask;
        }
        return allowed_masks.into_iter().fold(0, |all, mask| all | mask);
    }
    raw_masks.into_iter().fold(0, |all, mask| all | mask)
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large allowed domain when equal-sized L3
/// caches span multiple CCDs; otherwise all of that class. `None` where the
/// host does not describe its cores or has several processor groups.
fn better(allowed: u64) -> Option<u64> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast, allowed);
    Some(if under & fast != 0 { under & fast } else { fast })
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fast,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_CORES").as_deref().map(str::trim) {
            Ok("title") => Mode::Title,
            Ok("free") => Mode::Free,
            Ok("fast") | Err(_) => Mode::Fast,
            Ok(other) => {
                tracing::warn!("thread placement: LARP_CORES={other} is none of fast, title and free; fast is used");
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Parses `LARP_BG_ISOLATE`: `1`/`on`/`true`/`yes` enables background worker
/// isolation; unset, empty, or `0`/`off`/`false`/`no` disables it (trimmed,
/// ASCII case-insensitive). Unrecognized values warn and fall back to `false`.
fn parse_bg_isolate(value: Option<&str>) -> bool {
    let Some(raw) = value else { return false };
    let v = raw.trim();
    if v.is_empty()
        || v == "0"
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
    {
        false
    } else if v == "1"
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
    {
        true
    } else {
        tracing::warn!(
            value = raw,
            "thread placement: LARP_BG_ISOLATE={raw:?} is not a recognized switch \
             (use 1/on/true/yes or 0/off/false/no); defaulting to off"
        );
        false
    }
}

/// Whether `LARP_BG_ISOLATE` is enabled (opt-in, default `false`, cached once
/// at startup).
pub fn bg_isolate_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bg_isolate(std::env::var("LARP_BG_ISOLATE").ok().as_deref()))
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads (and, when `LARP_BG_ISOLATE`
/// is active, background workers) bound as they start. Called once, before
/// any title code runs.
pub fn start() {
    if let Some(m) = masks() {
        larp_gpu::on_frame_thread(frame_thread);
        if m.bg.is_some() {
            larp_gpu::on_background_thread(background_thread);
        }
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
}

/// Resolved affinity masks in [`Mode::Fast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Masks {
    /// Host's better cores (P-cores or primary CCD), within the process mask.
    better: usize,
    /// Non-better cores (`allowed & !better`) for background workers when
    /// `LARP_BG_ISOLATE` is enabled and non-empty; `None` otherwise.
    bg: Option<usize>,
}

/// The resolved [`Masks`] in [`Mode::Fast`], or `None` when nothing is bound.
fn masks() -> Option<Masks> {
    static MASKS: OnceLock<Option<Masks>> = OnceLock::new();
    *MASKS.get_or_init(|| if mode() == Mode::Fast { chosen() } else { None })
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    masks().map(|m| m.better)
}

/// The processors background workers are bound to (`allowed & !better`) when
/// [`Mode::Fast`] is active and `LARP_BG_ISOLATE` is enabled; `None` otherwise.
fn bg_to() -> Option<usize> {
    masks().and_then(|m| m.bg)
}

/// Minimum logical P-core threads required for automatic affinity pinning.
/// 4P-core mobile hybrid CPUs (8 P-threads) oversubscribe 8 recording threads
/// plus render/submit/layer threads; 6P-core (12 P-threads) and 8P-core (16
/// P-threads) desktop CPUs have enough P-threads to avoid spilling onto E-cores.
const AUTO_BIND_MIN_LOGICAL_CPUS: u32 = 10;

fn should_bind_better(wanted: u64, allowed: u64, explicit_fast: bool) -> bool {
    if wanted == 0 || wanted == allowed {
        return false;
    }
    explicit_fast || wanted.count_ones() >= AUTO_BIND_MIN_LOGICAL_CPUS
}

/// Computes the `(better, bg)` placement masks for [`Mode::Fast`].
///
/// Returns `None` when better-core binding is inactive (uniform CPU,
/// restricted process mask where `better & allowed` is empty or equals
/// `allowed`, or fewer than [`AUTO_BIND_MIN_LOGICAL_CPUS`] better logical
/// CPUs without explicit `LARP_CORES=fast`). When active, `bg` is
/// `Some(allowed & !wanted)` iff `bg_isolate` is `true` and the remainder
/// is non-zero.
fn compute_masks(
    better: u64,
    allowed: u64,
    explicit_fast: bool,
    bg_isolate: bool,
) -> Option<(u64, Option<u64>)> {
    let wanted = better & allowed;
    if !should_bind_better(wanted, allowed, explicit_fast) {
        return None;
    }
    let bg_mask = allowed & !wanted;
    let bg = (bg_isolate && bg_mask != 0).then_some(bg_mask);
    Some((wanted, bg))
}

fn chosen() -> Option<Masks> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some(better) = better(allowed as u64) else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    // (Inside what the process was started with.)
    let wanted = better & allowed as u64;
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    let explicit_fast = std::env::var("LARP_CORES")
        .is_ok_and(|v| v.trim().eq_ignore_ascii_case("fast"));
    let bg_enabled = bg_isolate_enabled();
    let Some((wanted, bg)) = compute_masks(better, allowed as u64, explicit_fast, bg_enabled) else {
        tracing::info!(
            better = listed(wanted),
            free = listed(allowed as u64),
            "thread placement: fewer than 10 better logical CPUs (e.g. 4P-core hybrid); leaving threads free across all processors (set LARP_CORES=fast to force pinning)"
        );
        return None;
    };
    let bg_label = bg.map_or_else(|| "off".to_owned(), listed);
    if bg.is_some() {
        tracing::info!(
            bound = listed(wanted),
            bg = bg_label,
            free = listed(allowed as u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; background workers are isolated to the remaining cores (LARP_BG_ISOLATE=1)"
        );
    } else {
        tracing::info!(
            bound = listed(wanted),
            bg = bg_label,
            free = listed(allowed as u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
             libraries' threads) runs on all of the process's processors"
        );
    }
    Some(Masks {
        better: wanted as usize,
        bg: bg.map(|m| m as usize),
    })
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
    Background,
}

/// Threads bound so far: the title's, the layer's frame threads, background
/// workers; and binds the host refused.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const REFUSED_SLOT: usize = 3;

/// Binds `thread` to `mask`, accounting for `side` (or refusal).
fn bind_mask(thread: *mut c_void, mask: usize, side: Side) {
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        let error = std::io::Error::last_os_error();
        if BOUND_THREADS[REFUSED_SLOT].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %error,
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    bind_mask(thread, mask, side);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// Binds the calling background worker thread to the non-better cores
/// (`allowed & !better`, e.g. Intel E-cores or AMD secondary CCD) when
/// `LARP_BG_ISOLATE` is enabled and non-empty; otherwise a no-op.
pub fn background_thread() {
    let Some(mask) = bg_to() else { return };
    bind_mask(current_thread(), mask, Side::Background);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let now: [u64; 4] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound so far: {} title threads, {} of the layer's frame threads, \
         {} background workers; {} binds refused",
        now[Side::Title as usize],
        now[Side::Layer as usize],
        now[Side::Background as usize],
        now[REFUSED_SLOT]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    if bound_to().is_none() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask), hle_export!(CreateThread)],
    }
}


#[cfg(test)]
mod hybrid_cutoff_tests {
    use super::*;

    #[test]
    fn auto_free_targets_4p_hybrid_only_and_honors_explicit_fast() {
        // 4P+8E mobile hybrid (8 logical P-threads, 16 total): auto-free unless LARP_CORES=fast.
        let mask_4p: u64 = 0x00FF;
        let mask_16: u64 = 0xFFFF;
        assert!(!should_bind_better(mask_4p, mask_16, false));
        assert!(should_bind_better(mask_4p, mask_16, true));

        // Exact cutoff boundary at AUTO_BIND_MIN_LOGICAL_CPUS = 10: 9 auto-frees, 10 binds.
        let mask_9: u64 = (1u64 << 9) - 1;
        let mask_10: u64 = (1u64 << 10) - 1;
        assert!(!should_bind_better(mask_9, mask_16, false));
        assert!(should_bind_better(mask_9, mask_16, true));
        assert!(should_bind_better(mask_10, mask_16, false));

        // 6P+4E desktop hybrid (12 logical P-threads, 16 total): stays pinned to P-cores.
        let mask_6p: u64 = 0x0FFF;
        assert!(should_bind_better(mask_6p, mask_16, false));

        // 8P+8E desktop hybrid (16 logical P-threads, 24 total): stays pinned to P-cores.
        let mask_8p: u64 = 0xFFFF;
        let mask_24: u64 = 0xFF_FFFF;
        assert!(should_bind_better(mask_8p, mask_24, false));

        // Uniform CPU (wanted == allowed): never binds.
        assert!(!should_bind_better(mask_16, mask_16, true));
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second, u64::MAX),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second, u64::MAX),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen,
                u64::MAX,
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen,
                u64::MAX,
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn symmetric_l3_tie_respects_restricted_process_affinity() {
        let first = 0x0000_ffff;
        let second = 0xffff_0000;
        let allowed = 0xffff_03ff; // 10 bits on first CCD, 16 bits on second CCD
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second, allowed),
            second
        );

        // Both allowed intersections smaller than 14 -> keep allowed union (no bind).
        let both_small = 0x03ff_03ff;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second, both_small),
            both_small
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second, u64::MAX),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache,
                u64::MAX,
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, u64::MAX), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, u64::MAX), 0);
    }

    #[test]
    fn bg_mask_hybrid_8p_4e_isolates_ecores() {
        // i7-12700K: 8P (cores 0-15) + 4E (cores 16-19).
        let better = 0x0000_FFFFu64;
        let allowed = 0x000F_FFFFu64;
        assert_eq!(
            compute_masks(better, allowed, false, true),
            Some((0x0000_FFFF, Some(0x000F_0000)))
        );
        assert_eq!(listed(0x000F_0000), "16-19");
    }

    #[test]
    fn bg_mask_dual_ccd_9950x3d2_isolates_secondary_ccd() {
        // Dual-CCD Ryzen 9 9950X3D2: CCD0 (0-15) + CCD1 (16-31).
        let better = 0x0000_FFFFu64;
        let allowed = 0xFFFF_FFFFu64;
        assert_eq!(
            compute_masks(better, allowed, false, true),
            Some((0x0000_FFFF, Some(0xFFFF_0000)))
        );
        assert_eq!(listed(0xFFFF_0000), "16-31");
    }

    #[test]
    fn bg_mask_uniform_cpu_is_noop() {
        let all = 0xFFFFu64;
        assert_eq!(compute_masks(all, all, false, true), None);
        assert_eq!(compute_masks(all, all, true, true), None);
    }

    #[test]
    fn bg_mask_restricted_process_mask_with_no_non_better_cores_is_noop() {
        // Process affinity restricted strictly inside P-cores: bg == 0 -> no-op.
        let better = 0x0000_FFFFu64;
        let allowed_subset_of_better = 0x0000_0FFFu64;
        assert_eq!(compute_masks(better, allowed_subset_of_better, false, true), None);
        assert_eq!(compute_masks(better, allowed_subset_of_better, true, true), None);

        // Process affinity restricted strictly to E-cores: better & allowed == 0 -> no-op.
        let allowed_only_ecores = 0x000F_0000u64;
        assert_eq!(compute_masks(better, allowed_only_ecores, false, true), None);
        assert_eq!(compute_masks(better, allowed_only_ecores, true, true), None);
    }

    #[test]
    fn bg_mask_disabled_keeps_baseline() {
        // LARP_BG_ISOLATE=0 keeps better-core binding and leaves bg = None.
        assert_eq!(
            compute_masks(0x0000_FFFF, 0x000F_FFFF, false, false),
            Some((0x0000_FFFF, None))
        );
        assert_eq!(
            compute_masks(0x0000_FFFF, 0xFFFF_FFFF, false, false),
            Some((0x0000_FFFF, None))
        );
    }

    #[test]
    fn parse_bg_isolate_aliases_and_defaults() {
        assert!(!parse_bg_isolate(None));
        for off in ["", " ", "0", " 0 ", "off", "OFF", "false", "False", "no", "NO"] {
            assert!(!parse_bg_isolate(Some(off)), "{off:?} should parse as false");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "True", "yes", "YES"] {
            assert!(parse_bg_isolate(Some(on)), "{on:?} should parse as true");
        }
        for unknown in ["2", "maybe", "disabled", "enabled"] {
            assert!(!parse_bg_isolate(Some(unknown)), "{unknown:?} should fall back to false");
        }
    }
}
