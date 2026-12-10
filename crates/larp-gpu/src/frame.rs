//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

/// Computes the effective frame-event clock interval from the title's requested
/// interval and the user's `frame_rate` cap (`0` = follow the title verbatim).
/// Xbox titles clamp `SetFrameIntervalX` to 60 Hz (`16667 us`) even when
/// `video.frameRateLimit` is raised to 90/120; shortening the synthetic clock
/// to `min(title, 1e6 / target_fps)` lets high caps run without sleeping fast
/// frames back down to 60 Hz.
fn effective_interval(title: Duration, target_fps: u32) -> Duration {
    if target_fps > 0 {
        let cap = Duration::from_micros((1_000_000 / u64::from(target_fps)).max(1));
        title.min(cap)
    } else {
        title
    }
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

struct ClockState {
    clock: Option<Clock>,
    title_interval: Duration,
    target_fps: u32,
    target_fps_rev: u64,
    /// Per event kind (origin, vblank, flip and later kinds): the last tick a
    /// wait for it ended on.
    last: [u64; 3],
}

impl ClockState {
    const fn new() -> Self {
        Self {
            clock: None,
            title_interval: SIXTIETH,
            target_fps: 0,
            target_fps_rev: 0,
            last: [0; 3],
        }
    }

    fn kind_idx(kind: u32) -> usize {
        (kind as usize).min(2)
    }

    fn reset_clock(&mut self) -> Duration {
        let interval = effective_interval(self.title_interval, self.target_fps);
        let first = self.last.iter().copied().max().unwrap_or(0);
        self.clock = Some(Clock {
            start: Instant::now(),
            interval,
            first,
        });
        interval
    }
}

static STATE: Mutex<ClockState> = Mutex::new(ClockState::new());
static FRAME: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, ClockState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Updates the user-requested frame-rate cap (`0` = follow title's interval).
/// `rev` is a monotonic revision assigned under the caller's settings lock so
/// out-of-order publications after unlocking cannot overwrite a newer choice.
pub fn set_target_fps(fps: u32, rev: u64) {
    let mut s = state();
    if rev < s.target_fps_rev {
        return;
    }
    s.target_fps_rev = rev;
    if s.target_fps == fps {
        return;
    }
    s.target_fps = fps;
    if s.clock.is_some() {
        let title = s.title_interval;
        let interval = s.reset_clock();
        drop(s);
        tracing::info!(
            ?title,
            ?interval,
            target_fps = fps,
            "frame interval: updated for target frame_rate"
        );
    }
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let title = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let (interval, target_fps) = {
        let mut s = state();
        s.title_interval = title;
        let interval = s.reset_clock();
        (interval, s.target_fps)
    };
    if interval != title {
        tracing::info!(
            ?title,
            ?interval,
            target_fps,
            "frame interval: asked by the title, shortened for frame_rate cap"
        );
    } else {
        tracing::info!(?interval, "frame interval: asked by the title");
    }
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

enum TickStep {
    /// A tick has occurred and was claimed atomically under the clock lock.
    Claimed(u64),
    /// The next unclaimed tick is `wait` in the future (within `remaining`).
    Sleep(Duration),
    /// The next unclaimed tick lies beyond `remaining`; sleep `remaining` and time out.
    Timeout,
}

/// Evaluates the current clock under lock: claims a passed unclaimed tick
/// (that occurred at or before `deadline`) immediately for blocking waits or
/// after sleeping to a tick, or returns how long to sleep outside the lock
/// before re-checking.
fn try_claim_or_wait(kind: u32, limit: Duration, deadline: Instant, slept: bool) -> (TickStep, Duration) {
    let mut s = state();
    s.try_claim_or_wait_at(kind, limit, deadline, Instant::now(), slept)
}

impl ClockState {
    fn try_claim_or_wait_at(
        &mut self,
        kind: u32,
        limit: Duration,
        deadline: Instant,
        now: Instant,
        slept: bool,
    ) -> (TickStep, Duration) {
        let idx = Self::kind_idx(kind);
        let prev = self.last[idx];
        if self.clock.is_none() {
            self.reset_clock();
        }
        let c = self.clock.as_ref().unwrap();
        let elapsed = now.saturating_duration_since(c.start).as_nanos();
        let interval = c.interval;
        let interval_ns = interval.as_nanos().max(1);
        let passed = c.first + (elapsed / interval_ns) as u64;
        // Claim the latest unclaimed tick that occurred on or before
        // `min(now, deadline)` if this is a blocking wait (`limit >= interval`)
        // or if we already slept waiting for a tick to arrive.
        if limit >= interval || slept {
            let claim_by = now.min(deadline);
            if let Some(claim_elapsed) = claim_by.checked_duration_since(c.start) {
                let claimable = c.first + (claim_elapsed.as_nanos() / interval_ns) as u64;
                if claimable > c.first && claimable > prev {
                    self.last[idx] = claimable;
                    return (TickStep::Claimed(claimable), interval);
                }
            }
        }
        let remaining = deadline.saturating_duration_since(now);
        let tick = (passed + 1).max(prev + 1);
        let at = u128::from(tick - c.first) * interval_ns;
        let wait = Duration::from_nanos(at.saturating_sub(elapsed) as u64);
        if wait.is_zero() {
            self.last[idx] = tick;
            (TickStep::Claimed(tick), interval)
        } else if wait > remaining {
            (TickStep::Timeout, interval)
        } else {
            (TickStep::Sleep(wait), interval)
        }
    }
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let deadline = Instant::now() + limit;
    let (mut step, interval) = try_claim_or_wait(kind, limit, deadline, false);
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    let mut slept_us: u64 = 0;
    #[allow(unused_variables)]
    let (hr, tick) = loop {
        match step {
            TickStep::Claimed(t) => break (S_OK, t),
            TickStep::Timeout => {
                let rem = deadline.saturating_duration_since(Instant::now());
                if !rem.is_zero() {
                    slept_us = slept_us.saturating_add(rem.as_micros() as u64);
                    std::thread::sleep(rem);
                }
                break (TIMEOUT, 0);
            }
            TickStep::Sleep(w) => {
                slept_us = slept_us.saturating_add(w.as_micros() as u64);
                std::thread::sleep(w);
                step = try_claim_or_wait(kind, limit, deadline, true).0;
            }
        }
    };
    crate::framewaits::slept(slept_us);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, slept_us);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = slept_us,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_interval_honors_high_caps_and_preserves_slower_title_caps() {
        let title_60 = Duration::from_micros(16_667);
        assert_eq!(effective_interval(title_60, 0), title_60);
        assert_eq!(effective_interval(title_60, 30), title_60);
        assert_eq!(effective_interval(title_60, 40), title_60);
        assert_eq!(effective_interval(title_60, 60), Duration::from_micros(16_666));
        assert_eq!(effective_interval(title_60, 90), Duration::from_micros(11_111));
        assert_eq!(effective_interval(title_60, 120), Duration::from_micros(8_333));
        // A faster title interval is never slowed down by a slower target_fps.
        let title_120 = Duration::from_micros(8_333);
        assert_eq!(effective_interval(title_120, 60), title_120);
    }

    #[test]
    fn clock_state_reset_and_revision_guard_are_monotonic() {
        let mut s = ClockState::new();
        s.title_interval = Duration::from_micros(16_667);
        s.target_fps = 120;
        assert_eq!(s.reset_clock(), Duration::from_micros(8_333));
        s.last[2] = 5;
        s.target_fps = 90;
        assert_eq!(s.reset_clock(), Duration::from_micros(11_111));
        assert_eq!(s.clock.as_ref().unwrap().first, 5);
        // Out-of-order revision check via public API: newer rev wins over stale rev.
        set_target_fps(120, 10);
        set_target_fps(60, 9);
        assert_eq!(state().target_fps, 120);
        set_target_fps(0, 11);
        assert_eq!(state().target_fps, 0);
    }

    #[test]
    fn waking_more_than_one_tick_late_still_claims_tick_before_deadline() {
        let mut s = ClockState::new();
        let interval = Duration::from_millis(8);
        let now = Instant::now();
        // Clock started 17 ms ago -> tick 1 at 8 ms, tick 2 at 16 ms.
        s.clock = Some(Clock {
            start: now - Duration::from_millis(17),
            interval,
            first: 0,
        });
        // Deadline was at 10 ms after clock start (7 ms ago): tick 1 (8 ms)
        // met the deadline even though tick 2 (16 ms) did not.
        let deadline = now - Duration::from_millis(7);
        let (step, _) = s.try_claim_or_wait_at(2, Duration::from_millis(10), deadline, now, true);
        assert!(matches!(step, TickStep::Claimed(1)));
        // A second waiter after tick 1 is claimed sees no remaining tick <= deadline.
        let (step2, _) = s.try_claim_or_wait_at(2, Duration::from_millis(10), deadline, now, true);
        assert!(matches!(step2, TickStep::Timeout));
    }
}
