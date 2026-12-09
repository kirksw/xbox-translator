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
//! fit, a new heap is made (with `SLABS` unlocked so WDDM `CreateHeap` and
//! final COM `Release` never run under the global mutex) and the last one is
//! let go here: each placed copy holds its heap (`crate::poolheap::hold`),
//! so a heap goes with the last copy in it, after the card is done with that
//! copy. A copy larger than [`LARGEST`] uses `heaps::take_fresh` / committed
//! as before, and one whose heap or placement is refused (or past the
//! retention bound) is committed on its own.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
pub(crate) const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
///
/// Atomic role: stats/heuristic budget counters (`Relaxed`), bounded by
/// [`may_grow`] under `SLABS` when installing a new heap.
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

impl<H: Clone> Slabs<H> {
    fn try_take(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let n = self.now.as_mut()?;
        let (at, end) = fit(n.next, bytes)?;
        n.next = end;
        self.counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: n.book.clone(),
            bytes,
        };
        Some((n.heap.clone(), at, placed))
    }

    fn install(&mut self, heap: H, bytes: u64) -> Option<(H, u64, Placed)> {
        let (at, end) = fit(0, bytes)?;
        self.counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book {
            counts: self.counts,
        });
        self.counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        Some((heap, at, placed))
    }
}

/// Unlock-create-relock placement: never holds `slabs` across `make`
/// (`CreateHeap`) or across dropping a displaced `H` (final COM `Release`).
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
        // Let go of the full heap outside the lock so final COM `Release`
        // never runs under `SLABS` and an empty heap gives back `kept` first.
        (g.counts, g.now.take())
    };
    drop(old_now);
    if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
        return None;
    }
    let heap = make()?;
    let (result, drop_after) = {
        let mut g = slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = g.try_take(bytes) {
            (Some(hit), (Some(heap), None))
        } else if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            (None, (Some(heap), None))
        } else {
            let old = g.now.take();
            let hit = g.install(heap, bytes);
            (hit, (None, old))
        }
    };
    drop(drop_after);
    result
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &COUNTS,
    now: None,
});

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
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
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || "host copies of memory the GPU owns".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn small_copies_share_a_heap_at_distinct_aligned_offsets() {
        let slabs = Mutex::new(Slabs {
            counts: counts(),
            now: None,
        });
        let mut next_heap = 0u32;
        let mut make = || {
            next_heap += 1;
            Some(next_heap)
        };
        let mut kept = Vec::new();
        // Copies of up to LARGEST share the first heap until it is full.
        for i in 0..16u64 {
            let (heap, at, p) = place_with(&slabs, LARGEST, &mut make).unwrap();
            assert_eq!((heap, at), (1, i * LARGEST));
            kept.push(p);
        }
        // The next copy opens a second heap at 0.
        let (heap, at, p) = place_with(&slabs, 1, &mut make).unwrap();
        assert_eq!((heap, at), (2, 0));
        kept.push(p);
        // The one after is aligned up to 64 KiB.
        let (heap, at, p) = place_with(&slabs, 1, &mut make).unwrap();
        assert_eq!((heap, at), (2, ALIGN));
        kept.push(p);
        // Larger than LARGEST, or empty, is committed on its own.
        assert!(place_with(&slabs, LARGEST + 1, &mut make).is_none());
        assert!(place_with(&slabs, 0, &mut make).is_none());
        assert_eq!(next_heap, 2);
    }

    #[test]
    fn a_refused_heap_falls_back_cleanly() {
        let slabs: Mutex<Slabs<u32>> = Mutex::new(Slabs {
            counts: counts(),
            now: None,
        });
        assert!(place_with(&slabs, ALIGN, || None).is_none());
    }

    #[test]
    fn make_runs_without_holding_the_slabs_lock() {
        let slabs: Mutex<Slabs<u32>> = Mutex::new(Slabs {
            counts: counts(),
            now: None,
        });
        let res = place_with(&slabs, ALIGN, || {
            // Must be able to acquire the lock without deadlocking.
            let g = slabs.try_lock().expect("SLABS lock must not be held during make()");
            drop(g);
            Some(1u32)
        });
        assert!(res.is_some());
    }

    /// Runs 200,000 copies of `ALIGN` bytes whose lifetimes (in copies, or
    /// `None` for the whole run) come from `life`, checking the bound on
    /// `kept` at every step.
    fn churn(mut life: impl FnMut(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let slabs: Mutex<Slabs<u32>> = Mutex::new(Slabs {
            counts: c,
            now: None,
        });
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match place_with(&slabs, ALIGN, || Some(n)) {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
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
