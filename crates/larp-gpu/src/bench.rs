//! Deterministic benchmark telemetry harness (`LARP_BENCH_OUT=<path.csv>`).
//!
//! Coordinates with an in-game benchmark plugin (such as `larp_bench.asi` via
//! ViceHook) using two Win32 manual-reset events:
//! - `Local\LarpBenchStart`: signaled when warm-up ends and timed frames begin.
//! - `Local\LarpBenchStop`: signaled when the benchmark camera path finishes.
//!
//! When `LARP_BENCH_OUT` is unset, `enabled()` is `false` and `record_frame()`
//! does nothing. When `LarpBenchStop` fires, all recorded frames are written to
//! `LARP_BENCH_OUT`, a summary line is logged, and unless `LARP_BENCH_EXIT=0`
//! the process exits cleanly with code 0.

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct BenchFrame {
    elapsed_us: u64,
    frame_us: u32,
    draws: u64,
    dispatches: u64,
    dropped: u64,
    buckets_us: [u64; 9],
}

struct BenchState {
    out_path: PathBuf,
    exit_on_stop: bool,
    start_event: isize,
    stop_event: isize,
    started_at: Option<Instant>,
    finished: bool,
    frames: Vec<BenchFrame>,
}

static STATE: OnceLock<Option<Mutex<BenchState>>> = OnceLock::new();

#[cfg(windows)]
fn open_or_create_event(name: &str) -> isize {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Threading::CreateEventW;

    let wide: Vec<u16> = std::ffi::OsStr::new(name)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: NUL-terminated UTF-16 event name, default security, manual-reset, initially unsignaled.
    let handle = unsafe { CreateEventW(std::ptr::null(), 1, 0, wide.as_ptr()) };
    handle as isize
}

#[cfg(not(windows))]
fn open_or_create_event(_name: &str) -> isize {
    0
}

#[cfg(windows)]
fn is_signaled(handle: isize) -> bool {
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::WaitForSingleObject;

    if handle == 0 {
        return false;
    }
    // SAFETY: valid event handle created by CreateEventW, 0 ms non-blocking poll.
    unsafe { WaitForSingleObject(handle as _, 0) == WAIT_OBJECT_0 }
}

#[cfg(not(windows))]
fn is_signaled(_handle: isize) -> bool {
    false
}

fn state() -> Option<&'static Mutex<BenchState>> {
    STATE
        .get_or_init(|| {
            let out_path = std::env::var_os("LARP_BENCH_OUT")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)?;
            let exit_on_stop = !std::env::var("LARP_BENCH_EXIT")
                .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off" | "no"));
            let start_event = open_or_create_event("Local\\LarpBenchStart");
            let stop_event = open_or_create_event("Local\\LarpBenchStop");
            if start_event == 0 || stop_event == 0 {
                tracing::error!(
                    start_event,
                    stop_event,
                    "bench: CreateEventW failed — harness will not trigger"
                );
            }
            tracing::info!(
                out = %out_path.display(),
                exit_on_stop,
                "bench: harness armed (waiting for Local\\LarpBenchStart)"
            );
            Some(Mutex::new(BenchState {
                out_path,
                exit_on_stop,
                start_event,
                stop_event,
                started_at: None,
                finished: false,
                frames: Vec::with_capacity(2048),
            }))
        })
        .as_ref()
}

/// Whether `LARP_BENCH_OUT` is configured for this run.
#[inline]
pub(crate) fn enabled() -> bool {
    state().is_some()
}

/// Called once per presented frame from `Meter::frame`.
pub(crate) fn record_frame(
    interval_us: Option<u32>,
    draws: u64,
    dispatches: u64,
    dropped: u64,
    buckets_us: [u64; 9],
) {
    let Some(lock) = state() else {
        return;
    };
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    if s.finished {
        return;
    }

    if s.started_at.is_none() {
        if !is_signaled(s.start_event) {
            return;
        }
        s.started_at = Some(Instant::now());
        tracing::info!("bench: Local\\LarpBenchStart received — recording frames");
        // Skip the boundary frame that straddles warm-up and start so frame 0 is clean.
        return;
    }

    if is_signaled(s.stop_event) {
        s.finished = true;
        let ok = flush_and_report(&s);
        let should_exit = s.exit_on_stop;
        drop(s);
        if should_exit {
            let code = if ok { 0u32 } else { 1u32 };
            tracing::info!(code, "bench: exiting (LARP_BENCH_EXIT=1)");
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            // Terminate immediately without running DLL_PROCESS_DETACH while
            // title/Streamline/NGX threads are still active (avoids exit-time AVs
            // in nvngx_dlssg.dll under Streamline).
            unsafe {
                windows_sys::Win32::System::Threading::TerminateProcess(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    code,
                );
            }
            std::process::exit(code as i32);
        }
        return;
    }

    let Some(frame_us) = interval_us else {
        return;
    };
    let elapsed_us = s
        .started_at
        .map_or(0, |t| t.elapsed().as_micros().min(u128::from(u64::MAX)) as u64);
    s.frames.push(BenchFrame {
        elapsed_us,
        frame_us,
        draws,
        dispatches,
        dropped,
        buckets_us,
    });
}

fn percentile_us(sorted: &[u32], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    f64::from(sorted[idx.min(sorted.len() - 1)]) / 1000.0
}

fn write_csv(s: &BenchState) -> std::io::Result<()> {
    if let Some(parent) = s.out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let f = std::fs::File::create(&s.out_path)?;
    let mut w = std::io::BufWriter::new(f);
    writeln!(
        w,
        "frame_idx,elapsed_ms,frame_ms,draws,dispatches,dropped,present_drain_ms,release_held_ms,thin_wait_ms,heap_wait_ms,submit_lock_ms,sweep_ms,tex_send_ms,prep_ms,gpu_wait_ms"
    )?;
    for (i, fr) in s.frames.iter().enumerate() {
        let b = fr.buckets_us;
        writeln!(
            w,
            "{i},{:.3},{:.3},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
            fr.elapsed_us as f64 / 1000.0,
            f64::from(fr.frame_us) / 1000.0,
            fr.draws,
            fr.dispatches,
            fr.dropped,
            b[0] as f64 / 1000.0,
            b[1] as f64 / 1000.0,
            b[2] as f64 / 1000.0,
            b[3] as f64 / 1000.0,
            b[4] as f64 / 1000.0,
            b[5] as f64 / 1000.0,
            b[6] as f64 / 1000.0,
            b[7] as f64 / 1000.0,
            b[8] as f64 / 1000.0,
        )?;
    }
    w.flush()
}

fn flush_and_report(s: &BenchState) -> bool {
    let wrote_ok = match write_csv(s) {
        Ok(()) => {
            tracing::info!(path = %s.out_path.display(), frames = s.frames.len(), "bench: wrote CSV");
            true
        }
        Err(e) => {
            tracing::error!(path = %s.out_path.display(), %e, "bench: failed to write CSV");
            false
        }
    };

    let n = s.frames.len();
    if n == 0 {
        tracing::warn!("bench: 0 frames recorded");
        return wrote_ok;
    }
    let mut times: Vec<u32> = s.frames.iter().map(|fr| fr.frame_us).collect();
    times.sort_unstable();
    let sum_us: u64 = s.frames.iter().map(|fr| u64::from(fr.frame_us)).sum();
    let avg_ms = (sum_us as f64 / n as f64) / 1000.0;
    let avg_fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
    let med_ms = percentile_us(&times, 0.50);
    let p95_ms = percentile_us(&times, 0.95);
    let p99_ms = percentile_us(&times, 0.99);
    let p999_ms = percentile_us(&times, 0.999);
    let max_ms = f64::from(*times.last().unwrap_or(&0)) / 1000.0;
    let ge_33 = s.frames.iter().filter(|fr| fr.frame_us >= 33_300).count() as f64 * 100.0 / n as f64;
    let ge_50 = s.frames.iter().filter(|fr| fr.frame_us >= 50_000).count() as f64 * 100.0 / n as f64;
    let avg_draws = s.frames.iter().map(|fr| fr.draws).sum::<u64>() as f64 / n as f64;
    let avg_b = |slot: usize| {
        s.frames.iter().map(|fr| fr.buckets_us[slot]).sum::<u64>() as f64 / n as f64 / 1000.0
    };
    let summary = format!(
        "BENCH_SUMMARY frames={n} avg_fps={avg_fps:.2} avg_ms={avg_ms:.2} med_ms={med_ms:.2} p95_ms={p95_ms:.2} p99_ms={p99_ms:.2} p999_ms={p999_ms:.2} max_ms={max_ms:.2} pct_ge_33ms={ge_33:.1}% pct_ge_50ms={ge_50:.1}% avg_draws={avg_draws:.0} thin_wait_ms={:.2} heap_wait_ms={:.2} prep_ms={:.2} gpu_wait_ms={:.2}",
        avg_b(2),
        avg_b(3),
        avg_b(7),
        avg_b(8),
    );
    tracing::info!("{summary}");
    println!("{summary}");
    wrote_ok
}
