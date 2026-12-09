//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, one thread reserves creation (`creating = true` + tentative `kept`
//! budget) and makes a new heap with `SLABS` unlocked so WDDM `CreateHeap`
//! and final COM `Release` never run under the global mutex; concurrent
//! misses while creation is in flight fall back immediately to committed
//! buffers without duplicating `CreateHeap`.
//!
//! **COM lifetime accounting.** Each placed `ID3D12Resource` holds its
//! `ID3D12Heap` via `crate::poolheap::hold` and carries a `ChargeTag`
//! (`SetPrivateDataInterface`) for its `Counts::live` bytes; each
//! `ID3D12Heap` carries a `ChargeTag` for its `Counts::kept` bytes (`HEAP`).
//! Thus both `live` and `kept` remain charged for the exact COM lifetime of
//! the D3D12 objects, even if a descriptor slot or command list retains a
//! bare `ID3D12Resource` clone past `Shadow::drop`.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. A new heap is made only while the heaps
//! kept, with it, stay within twice the copies alive and [`SLACK`]. Past
//! that a copy is committed on its own until copies are let go.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU32, AtomicU64,
    Ordering::{AcqRel, Relaxed},
};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Object, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
pub(crate) const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now and any in-flight creation reservation).
///
/// Atomic role: stats/heuristic budget counters (`Relaxed`).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// Private-data COM object attached to an `ID3D12Heap` (`KEPT_KEY`) or placed
/// `ID3D12Resource` (`LIVE_KEY`); its final COM `Release` subtracts `bytes`
/// from `counter`.
#[repr(C)]
struct ChargeTag {
    methods: &'static Methods,
    refs: AtomicU32,
    counter: &'static AtomicU64,
    bytes: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods {
    query: ChargeTag::query,
    add_ref: ChargeTag::add_ref,
    release: ChargeTag::release,
};

/// Key for a heap's `Counts::kept` charge in its private data.
const KEPT_KEY: GUID = GUID::from_u128(0x7c3a_91e2_4b8d_4f15_a62e_8d40_19f3_c5b1);
/// Key for a placed resource's `Counts::live` charge in its private data.
const LIVE_KEY: GUID = GUID::from_u128(0x9e51_24a8_7d3c_4a90_b371_5c82_e4a6_0d2f);

impl ChargeTag {
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `ChargeTag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                ChargeTag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `ChargeTag`.
        unsafe { &*this.cast::<ChargeTag>() }
            .refs
            .fetch_add(1, Relaxed)
            + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `ChargeTag`.
        let left = unsafe { &*this.cast::<ChargeTag>() }
            .refs
            .fetch_sub(1, AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: the last reference, created by `Box::into_raw` in `attach_tag`.
            let tag = unsafe { Box::from_raw(this.cast::<ChargeTag>()) };
            tag.counter.fetch_sub(tag.bytes, Relaxed);
        }
        left
    }
}

/// Transfers an already-added `bytes` charge on `counter` to `object`'s COM
/// lifetime via `SetPrivateDataInterface`. If `SetPrivateDataInterface` fails,
/// the `ChargeTag` is released immediately and subtracts `bytes`.
fn attach_existing_charge(
    object: &ID3D12Object,
    key: &GUID,
    counter: &'static AtomicU64,
    bytes: u64,
) -> bool {
    let raw = Box::into_raw(Box::new(ChargeTag {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        counter,
        bytes,
    }));
    // SAFETY: a COM object of ours whose first field is its vtable; `unknown`
    // takes ownership of the initial reference.
    let unknown = unsafe { IUnknown::from_raw(raw.cast()) };
    // SAFETY: plain call on a live D3D12 object; on Ok, D3D12 holds its own
    // reference until the object is destroyed. On Err, `unknown` drops here
    // and releases the sole reference, rolling back `counter`.
    unsafe { object.SetPrivateDataInterface(key, &unknown) }.is_ok()
}

/// An in-flight `Counts::live` charge returned by [`place`]. Call [`attach`]
/// once the placed `ID3D12Resource` is created to hand the charge over to the
/// resource's COM lifetime; dropping `Placed` without attaching rolls the
/// charge back immediately.
pub(crate) struct Placed {
    counts: &'static Counts,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Transfers `placed`'s `Counts::live` charge to `resource`'s COM lifetime.
/// Returns `false` if D3D12 refuses private data (in which case the charge is
/// rolled back immediately and the caller should discard `resource`).
pub(crate) fn attach(resource: &ID3D12Resource, placed: Placed) -> bool {
    let (counts, bytes) = (placed.counts, placed.bytes);
    // Ownership of the already-added `live` charge transfers to the `ChargeTag`
    // created inside `attach_existing_charge`.
    std::mem::forget(placed);
    attach_existing_charge(resource, &LIVE_KEY, &counts.live, bytes)
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether `kept_with_new` (which already includes the tentative `HEAP`
/// reservation) stays within twice `(live + size)` plus [`SLACK`].
fn within_budget(live: u64, kept_with_new: u64, size: u64) -> bool {
    kept_with_new
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
    /// True while one thread has unlocked `SLABS` to create a new heap;
    /// concurrent misses fall back immediately to committed buffers.
    creating: bool,
}

impl<H: Clone> Slabs<H> {
    fn try_take(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let n = self.now.as_mut()?;
        let (at, end) = fit(n.next, bytes)?;
        n.next = end;
        self.counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            counts: self.counts,
            bytes,
        };
        Some((n.heap.clone(), at, placed))
    }

    fn install(&mut self, heap: H, bytes: u64) -> Option<(H, u64, Placed)> {
        let (at, end) = fit(0, bytes)?;
        self.counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            counts: self.counts,
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
        });
        Some((heap, at, placed))
    }
}

/// Panic-safe rollback of the `creating` flag and tentative `HEAP` reservation
/// if `make` fails, returns `None`, or panics.
struct CreatingGuard<'a, H> {
    slabs: &'a Mutex<Slabs<H>>,
    counts: &'static Counts,
    armed: bool,
}

impl<H> Drop for CreatingGuard<'_, H> {
    fn drop(&mut self) {
        if self.armed {
            let mut g = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            g.creating = false;
            self.counts.kept.fetch_sub(HEAP, Relaxed);
        }
    }
}

/// Unlock-create-relock placement: never holds `slabs` across `make`
/// (`CreateHeap`) or across dropping a displaced `H` (final COM `Release`),
/// and serializes heap creation via `creating` so concurrent misses fall back
/// immediately instead of creating duplicate 16 MiB heaps.
///
/// `make` must attach the real `HEAP` charge to the returned `H`'s lifetime
/// (adding `HEAP` to `counts.kept` on creation and subtracting `HEAP` when
/// the final handle to `H` is dropped).
fn place_with<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let (counts, old_now) = {
        let mut g = slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = g.try_take(bytes) {
            return Some(hit);
        }
        if g.creating {
            return None;
        }
        // Reserve creation and tentative `kept` budget before unlocking.
        g.creating = true;
        g.counts.kept.fetch_add(HEAP, Relaxed);
        // Let go of the full heap outside the lock so final COM `Release`
        // never runs under `SLABS` and an empty heap gives back `kept` first.
        (g.counts, g.now.take())
    };
    let mut guard = CreatingGuard {
        slabs,
        counts,
        armed: true,
    };
    drop(old_now);
    if !within_budget(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
        return None;
    }
    let heap = make()?;
    let result = {
        let mut g = slabs.lock().unwrap_or_else(|e| e.into_inner());
        // Release the tentative reservation now that `heap` owns its real
        // `kept` charge.
        g.creating = false;
        counts.kept.fetch_sub(HEAP, Relaxed);
        guard.armed = false;
        g.install(heap, bytes)
    };
    result
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &COUNTS,
    now: None,
    creating: false,
});

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the `Placed` charge to attach via [`attach`]; `None`
/// for a copy to commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if !crate::heaps::fresh_enabled() {
        return None;
    }
    place_with(&SLABS, size, make)
}

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    COUNTS.kept.fetch_add(HEAP, Relaxed);
    if !attach_existing_charge(&heap, &KEPT_KEY, &COUNTS.kept, HEAP) {
        return None;
    }
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || "host copies of memory the GPU owns".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = COUNTS.kept.load(Relaxed) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    /// Stand-in for `ID3D12Heap` whose `KEPT_KEY` `ChargeTag` is released
    /// only when the final clone of the heap is dropped.
    struct FakeHeapInner {
        id: u32,
        counts: &'static Counts,
    }

    impl Drop for FakeHeapInner {
        fn drop(&mut self) {
            self.counts.kept.fetch_sub(HEAP, Relaxed);
        }
    }

    #[derive(Clone)]
    struct FakeHeap(Arc<FakeHeapInner>);

    impl FakeHeap {
        fn new(id: u32, counts: &'static Counts) -> Self {
            counts.kept.fetch_add(HEAP, Relaxed);
            Self(Arc::new(FakeHeapInner { id, counts }))
        }
    }

    /// Stand-in for a placed `ID3D12Resource` holding both its `FakeHeap`
    /// (`poolheap::hold`) and its `Placed` `live` charge (`ownedslab::attach`).
    #[derive(Clone)]
    struct FakeResource(#[allow(dead_code)] Arc<(FakeHeap, Placed)>);

    impl FakeResource {
        fn new(heap: FakeHeap, placed: Placed) -> Self {
            Self(Arc::new((heap, placed)))
        }
    }

    #[test]
    fn small_copies_share_a_heap_at_distinct_aligned_offsets() {
        let c = counts();
        let slabs = Mutex::new(Slabs {
            counts: c,
            now: None,
            creating: false,
        });
        let mut next_heap = 0u32;
        let mut make = || {
            next_heap += 1;
            Some(FakeHeap::new(next_heap, c))
        };
        let mut kept = Vec::new();
        // Copies of up to LARGEST share the first heap until it is full.
        for i in 0..16u64 {
            let (heap, at, p) = place_with(&slabs, LARGEST, &mut make).unwrap();
            assert_eq!((heap.0.id, at), (1, i * LARGEST));
            kept.push(FakeResource::new(heap, p));
        }
        // The next copy opens a second heap at 0.
        let (heap, at, p) = place_with(&slabs, 1, &mut make).unwrap();
        assert_eq!((heap.0.id, at), (2, 0));
        kept.push(FakeResource::new(heap, p));
        // The one after is aligned up to 64 KiB.
        let (heap, at, p) = place_with(&slabs, 1, &mut make).unwrap();
        assert_eq!((heap.0.id, at), (2, ALIGN));
        kept.push(FakeResource::new(heap, p));
        // Larger than LARGEST, or empty, is committed on its own.
        assert!(place_with(&slabs, LARGEST + 1, &mut make).is_none());
        assert!(place_with(&slabs, 0, &mut make).is_none());
        assert_eq!(next_heap, 2);
    }

    #[test]
    fn a_refused_heap_falls_back_cleanly_and_rolls_back_reservation() {
        let c = counts();
        let slabs: Mutex<Slabs<FakeHeap>> = Mutex::new(Slabs {
            counts: c,
            now: None,
            creating: false,
        });
        assert!(place_with(&slabs, ALIGN, || None).is_none());
        assert_eq!(c.kept.load(Relaxed), 0);
        assert_eq!(c.live.load(Relaxed), 0);
        assert!(!slabs.lock().unwrap().creating);
    }

    #[test]
    fn make_runs_without_holding_the_slabs_lock() {
        let c = counts();
        let slabs: Mutex<Slabs<FakeHeap>> = Mutex::new(Slabs {
            counts: c,
            now: None,
            creating: false,
        });
        let res = place_with(&slabs, ALIGN, || {
            let g = slabs
                .try_lock()
                .expect("SLABS lock must not be held during make()");
            assert!(g.creating);
            drop(g);
            Some(FakeHeap::new(1, c))
        });
        assert!(res.is_some());
    }

    /// When a placed resource clone (e.g. held by a descriptor slot or command
    /// list) outlives its `Shadow` wrapper, both `live` and `kept` remain
    /// charged until the final release of the resource.
    #[test]
    fn charges_stay_alive_while_resource_clone_outlives_shadow_wrapper() {
        let c = counts();
        let slabs: Mutex<Slabs<FakeHeap>> = Mutex::new(Slabs {
            counts: c,
            now: None,
            creating: false,
        });
        let mut next_heap = 0u32;
        let mut make = || {
            next_heap += 1;
            Some(FakeHeap::new(next_heap, c))
        };

        // Simulate Shadow owning a FakeResource, and a descriptor slot cloning it.
        let (heap, _, placed) = place_with(&slabs, LARGEST, &mut make).unwrap();
        let shadow_resource = FakeResource::new(heap, placed);
        let descriptor_slot_clone = shadow_resource.clone();

        // Fill the rest of heap 1 and spill into heap 2 so SLABS.now releases heap 1.
        let mut rest = Vec::new();
        for _ in 0..16 {
            let (h, _, p) = place_with(&slabs, LARGEST, &mut make).unwrap();
            rest.push(FakeResource::new(h, p));
        }
        drop(rest);
        // Drop the Shadow wrapper; only the bare descriptor_slot_clone remains.
        drop(shadow_resource);

        assert_eq!(c.live.load(Relaxed), LARGEST);
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);

        // Once the final resource clone is released, heap 1's kept charge and
        // the copy's live charge both drop immediately.
        drop(descriptor_slot_clone);
        assert_eq!(c.live.load(Relaxed), 0);
        assert_eq!(c.kept.load(Relaxed), HEAP); // only heap 2 in SLABS.now
    }

    /// Concurrent cold misses serialize creation: only one thread calls
    /// `make()`, while the second returns `None` immediately (non-blocking
    /// committed fallback).
    #[test]
    fn concurrent_cold_misses_invoke_make_only_once() {
        use std::sync::mpsc;

        let c = counts();
        let slabs = Arc::new(Mutex::new(Slabs::<FakeHeap> {
            counts: c,
            now: None,
            creating: false,
        }));
        let make_calls = Arc::new(AtomicU32::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let slabs_t1 = slabs.clone();
        let calls_t1 = make_calls.clone();
        let t1 = std::thread::spawn(move || {
            place_with(&slabs_t1, ALIGN, || {
                calls_t1.fetch_add(1, Relaxed);
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Some(FakeHeap::new(1, c))
            })
        });

        // Wait until thread 1 is inside `make()`.
        entered_rx.recv().unwrap();

        // Thread 2 misses on the empty slab while thread 1 is creating: must
        // fall back immediately without calling `make()` or blocking.
        let calls_t2 = make_calls.clone();
        let t2_res = place_with(&slabs, ALIGN, || {
            calls_t2.fetch_add(1, Relaxed);
            Some(FakeHeap::new(2, c))
        });
        assert!(t2_res.is_none());
        assert_eq!(make_calls.load(Relaxed), 1);

        // Let thread 1 finish; it installs heap 1 and succeeds.
        release_tx.send(()).unwrap();
        let (heap, at, placed) = t1.join().unwrap().expect("thread 1 should succeed");
        assert_eq!((heap.0.id, at), (1, 0));
        assert_eq!(make_calls.load(Relaxed), 1);
        assert_eq!(c.kept.load(Relaxed), HEAP);
        assert_eq!(c.live.load(Relaxed), ALIGN);
        drop(placed);
    }

    /// Runs 200,000 copies of `ALIGN` bytes whose lifetimes (in copies, or
    /// `None` for the whole run) come from `life`, checking the bound on
    /// `kept` at every step.
    fn churn(mut life: impl FnMut(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let slabs: Mutex<Slabs<FakeHeap>> = Mutex::new(Slabs {
            counts: c,
            now: None,
            creating: false,
        });
        let mut alive: std::collections::BTreeMap<u32, Vec<FakeResource>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match place_with(&slabs, ALIGN, || Some(FakeHeap::new(n, c))) {
                Some((h, _, p)) => {
                    placed += 1;
                    let res = FakeResource::new(h, p);
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(res),
                        None => forever.push(res),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }
}
