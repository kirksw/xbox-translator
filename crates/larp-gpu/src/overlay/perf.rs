//! Performance overlay in the output's top-left corner
//! ([`super::show_in_corner`]), cycled with F9:
//! - Press 1 (**Compact**, or `LARP_PERF_OVERLAY=1`): tiny 30-column HUD with
//!   large FPS (+ FG output FPS), frame time, 2-row frame-time graph, P95/P99/1%,
//!   and GPU % / VRAM summary.
//! - Press 2 (**Full**, or `LARP_PERF_OVERLAY=full|2`): full 46-column panel
//!   with 100/60/30 fps graph, P50/P95/P99/MAX, GPU bound gauge, Display,
//!   2-per-row VRAM pool breakdown, RAM, Renderer, and GPU/CPU footer.
//! - Press 3 (**Off**): hidden.
//!
//! Hidden, a present reads one atomic. Shown, each frame records its interval
//! and the panel rebuilds 4×/s with zero locks on the submission path.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Current overlay mode (`mode % 3`: `0` off, `1` compact, `2` full);
/// [`UNREAD`] until the environment was read.
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let initial = match std::env::var("LARP_PERF_OVERLAY").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => 0,
        "2" | "full" | "detailed" => 2,
        _ => 1,
    };
    let _ = TOGGLES.compare_exchange(UNREAD, initial, Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
}

/// Cycles the performance overlay: Off → Compact → Full → Off.
pub fn toggle() {
    toggles();
    // Under the sampler's lock, so that a panel being made as it is hidden
    // is not shown after.
    let mut sampler = sampler::lock();
    let next = TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    if next % 3 == 0 {
        super::hide_corner();
    } else if let Some(s) = sampler.as_mut() {
        // Immediately redraw in the new mode without losing frame history.
        s.redraw_mode(next % 3);
    }
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Swap chain presents so far.
pub fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// The frame line's figures of its last second, as f32 bits (NaN before
/// the first): the card's busy share in percent, and the megabytes of title
/// memory a frame copied.
static BUSY: AtomicU32 = AtomicU32::new(u32::MAX);
static COPIED: AtomicU32 = AtomicU32::new(u32::MAX);

/// The frame line's figures of the second just counted (`host`'s meter).
pub(crate) fn second(busy_percent: f64, copied_mb: f64) {
    BUSY.store((busy_percent as f32).to_bits(), Ordering::Relaxed);
    COPIED.store((copied_mb as f32).to_bits(), Ordering::Relaxed);
}

pub(crate) use sampler::frame;

mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::time::{Duration, Instant};

    use super::super::{Band, Panel, Row, Span, Tone};
    use super::{BUSY, COPIED, Ordering, PRESENTS, TOGGLES, toggles};
    use crate::hostmem::{Place, Pool};

    const COLUMNS: u16 = 46;
    const COMPACT_COLUMNS: u16 = 30;
    const GRAPH: usize = COLUMNS as usize * 4;
    const REFRESH: Duration = Duration::from_millis(250);
    const RATE_OVER_MS: f32 = 1000.0;
    const LOWS_OVER_MS: f32 = 60_000.0;
    const LOWS_LEAST: usize = 100;
    const PRESENT_SAMPLES: usize = 5;

    pub(super) struct Sampler {
        /// Epoch (`toggles / 3`): resets history only when toggled back on from off.
        epoch: u32,
        last: Instant,
        times: VecDeque<f32>,
        minute: VecDeque<f32>,
        minute_ms: f32,
        refreshed: Option<Instant>,
        presents: VecDeque<(Instant, u64)>,
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One of the title's frames reached the host's present.
    pub(crate) fn frame() {
        if toggles() % 3 == 0 {
            return;
        }
        let mut held = lock();
        let t = TOGGLES.load(Ordering::Acquire);
        let mode = t % 3;
        if mode == 0 {
            return;
        }
        let epoch = t / 3;
        let now = Instant::now();
        if held.as_ref().is_none_or(|s| s.epoch != epoch) {
            *held = Some(Sampler {
                epoch,
                last: now,
                times: VecDeque::with_capacity(GRAPH + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                refreshed: None,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
            });
        }
        let s = held.as_mut().expect("made above");
        if s.refreshed.is_some() {
            let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
            s.times.push_back(ms);
            if s.times.len() > GRAPH {
                s.times.pop_front();
            }
            s.minute.push_back(ms);
            s.minute_ms += ms;
            while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
                s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
            }
        }
        s.last = now;
        if s.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        s.refreshed = Some(now);
        s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
        if s.presents.len() > PRESENT_SAMPLES {
            s.presents.pop_front();
        }
        super::super::show_in_corner(if mode == 1 { s.compact_panel() } else { s.panel() });
    }

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span { column, text: text.into(), tone }
    }

    fn right(text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        span(COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16), text, tone)
    }

    fn fit(text: &str, room: usize) -> String {
        let mut width = 0usize;
        text.chars()
            .take_while(|&c| {
                let w = larp_core::i18n::char_width(c);
                width += w;
                width <= room
            })
            .collect()
    }

    fn pair(name: &str, name_tone: Tone, value: impl Into<String>, tone: Tone) -> Row {
        let value = value.into();
        let room = usize::from(COLUMNS).saturating_sub(larp_core::i18n::display_width(&value) + 1);
        Row { band: Band::Plain, spans: vec![span(0, fit(name, room), name_tone), right(value, tone)] }
    }

    fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
        pair(label, Tone::Dim, value, tone)
    }

    fn section(name: &str) -> Row {
        Row { band: Band::Section, spans: vec![span(0, name.to_uppercase(), Tone::Heading)] }
    }

    fn bare(name: &str) -> String {
        let name = name.replace("(R)", "").replace("(TM)", "").replace("(tm)", "");
        let name = [" @", " w/", " with "].iter().fold(name.as_str(), |n, &cut| n.split(cut).next().unwrap_or(n));
        let ordinal = |w: &str| {
            ["st", "nd", "rd", "th"]
                .iter()
                .any(|s| w.strip_suffix(s).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())))
        };
        name.split_whitespace()
            .filter(|w| !w.ends_with("-Core") && !matches!(*w, "Processor" | "CPU" | "Gen") && !ordinal(w))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn cpu_name() -> &'static str {
        static NAME: OnceLock<String> = OnceLock::new();
        NAME.get_or_init(|| {
            use std::arch::x86_64::__cpuid;
            #[allow(unused_unsafe)]
            let cpuid = |leaf: u32| unsafe { __cpuid(leaf) };
            if cpuid(0x8000_0000).eax < 0x8000_0004 {
                return "CPU".to_owned();
            }
            let raw: Vec<u8> = (0x8000_0002u32..=0x8000_0004)
                .flat_map(|leaf| {
                    let r = cpuid(leaf);
                    [r.eax, r.ebx, r.ecx, r.edx].into_iter().flat_map(u32::to_le_bytes)
                })
                .take_while(|&b| b != 0)
                .collect();
            let name = bare(&String::from_utf8_lossy(&raw));
            if name.is_empty() { "CPU".to_owned() } else { name }
        })
    }

    fn gpu_name() -> Option<&'static str> {
        static NAME: OnceLock<String> = OnceLock::new();
        if let Some(name) = NAME.get() {
            return Some(name);
        }
        let name = bare(&crate::host::host()?.adapter_name());
        let name = name.strip_prefix("AMD ").or_else(|| name.strip_prefix("NVIDIA ")).unwrap_or(&name);
        Some(NAME.get_or_init(|| if name.is_empty() { "GPU".to_owned() } else { name.to_owned() }))
    }

    fn cpu_load() -> Option<f32> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::GetSystemTimes;
        static LAST: Mutex<Option<(u64, u64)>> = Mutex::new(None);
        // SAFETY: plain out pointers.
        let (mut idle, mut kernel, mut user): (FILETIME, FILETIME, FILETIME) = unsafe { std::mem::zeroed() };
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        let v = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
        let (idle, total) = (v(idle), v(kernel) + v(user));
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let out = last.and_then(|(i0, t0)| {
            let (di, dt) = (idle.saturating_sub(i0), total.saturating_sub(t0));
            (dt > 0).then(|| (1.0 - di as f32 / dt as f32).clamp(0.0, 1.0) * 100.0)
        });
        *last = Some((idle, total));
        out
    }

    fn ram() -> Option<(u32, u64, u64)> {
        use windows_sys::Win32::System::SystemInformation::{
            GetPhysicallyInstalledSystemMemory, GlobalMemoryStatusEx, MEMORYSTATUSEX,
        };
        // SAFETY: plain out struct.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        static INSTALLED: OnceLock<u64> = OnceLock::new();
        let installed = *INSTALLED.get_or_init(|| {
            let mut kb = 0u64;
            if unsafe { GetPhysicallyInstalledSystemMemory(&mut kb) } != 0 { kb << 10 } else { 0 }
        });
        let installed = if installed > 0 { installed } else { m.ullTotalPhys };
        Some((m.dwMemoryLoad, m.ullTotalPhys.saturating_sub(m.ullAvailPhys), installed))
    }

    fn session() -> Option<String> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::SystemInformation::GetSystemTimePreciseAsFileTime;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        static STARTED: OnceLock<Option<u64>> = OnceLock::new();
        let started = (*STARTED.get_or_init(|| {
            let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
            // SAFETY: our own process and valid out pointers.
            let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) } != 0;
            ok.then(|| ticks(created))
        }))?;
        let mut now = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        // SAFETY: valid out pointer.
        unsafe { GetSystemTimePreciseAsFileTime(&mut now) };
        let s = ticks(now).saturating_sub(started) / 10_000_000;
        Some(format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60))
    }

    fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }

    fn colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [86, 156, 255],
            Pool::Textures => [255, 146, 72],
            Pool::Copies => [96, 206, 124],
            Pool::FedHeap => [236, 206, 76],
            Pool::Geometry => [184, 124, 255],
            Pool::RayTracing => [255, 98, 124],
            Pool::Bind => [80, 214, 214],
            Pool::FrameGen => [244, 124, 206],
            Pool::Sharpen => [140, 232, 176],
            Pool::Upload => [168, 196, 92],
            Pool::ReadBack => [204, 164, 126],
            Pool::Diagnostics => [164, 164, 196],
            Pool::AliasPool => [226, 232, 120],
        }
    }

    const GENERATED: [u8; 3] = [132, 204, 148];
    const GPU_BAR: [u8; 3] = [110, 222, 160];
    const BOUND: [u8; 3] = [255, 176, 84];
    const UNNAMED: [u8; 3] = [84, 92, 110];
    const ROW_LEAST: u64 = 64 << 20;

    fn memory_gauge(rows: &mut Vec<Row>, budget: u64, used: u64, target: u64) {
        let a = crate::hostmem::now();
        let mut parts: Vec<(&str, u64, [u8; 3])> =
            a.largest(Place::Card).into_iter().map(|(p, bytes)| (p.name(), bytes, colour(p))).collect();
        parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
        let named = a.total(Place::Card);
        let unnamed = used.saturating_sub(named);
        let scale = budget.max(used).max(named).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let stacked = parts.iter().map(|&(_, bytes, c)| (share(bytes), c)).chain([(share(unnamed), UNNAMED)]).collect();
        let tone = if used > budget { Tone::Fixed } else { Tone::Value };
        rows.push(Row {
            band: Band::Gauge { from: 6, to: COLUMNS - 17, parts: stacked, mark: Some(share(target)) },
            spans: vec![span(0, "VRAM", Tone::Text), right(format!("{:.2} / {:.1} GB", gb(used), gb(budget)), tone)],
        });
        if unnamed > 0 {
            parts.push((larp_core::i18n::text("perf.unnamed_vram"), unnamed, UNNAMED));
        }
        parts.retain(|p| p.1 >= ROW_LEAST);
        parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
        let half = COLUMNS / 2;
        for pair_chunk in parts.chunks(2) {
            let mut spans = Vec::new();
            for (i, &(name, bytes, c)) in pair_chunk.iter().enumerate() {
                let col = i as u16 * half;
                let value = format!("{:.2}", gb(bytes));
                spans.push(span(col, fit(name, (half - 7) as usize), Tone::Rgb(c)));
                spans.push(span(col + half - 1 - value.len() as u16, value, Tone::Text));
            }
            rows.push(Row { band: Band::Plain, spans });
        }
    }

    impl Sampler {
        pub(super) fn redraw_mode(&mut self, mode: u32) {
            if self.refreshed.is_some() {
                super::super::show_in_corner(if mode == 1 { self.compact_panel() } else { self.panel() });
            }
        }

        /// Minimal 30-column corner HUD (F9 press 1): FPS (+ FG), ms, 2-row
        /// frame-time graph, P95/P99/1% low, and GPU % / VRAM summary.
        fn compact_panel(&self) -> Panel {
            let right_c = |text: String, tone: Tone| {
                let col = COMPACT_COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16);
                span(col, text, tone)
            };
            let each = crate::dlssfg::generated_each();
            let sl_per = crate::slfg::shown_per_frame();
            let shown = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0)), Some(&(t1, c1))) if (each > 0 || sl_per > 1) && t1 > t0 => {
                    let rate = (c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64();
                    Some(if sl_per > 1 { rate * f64::from(sl_per) } else { rate })
                }
                _ => None,
            };
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let frame_ms = (n > 0).then(|| sum / n as f32);
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut rows = Vec::new();

            // Row 1: Large FPS (+ FG in brackets) + frame time
            let mut head = Vec::new();
            match frame_ms {
                Some(ms) => {
                    let rate = format!("{:.0}", 1000.0 / ms);
                    let mut after = rate.chars().count() as u16 * 2 + 1;
                    head.push(span(0, rate, Tone::Heading));
                    if let Some(shown) = shown {
                        let shown = format!("({shown:.0})");
                        let width = shown.chars().count() as u16;
                        head.push(span(after, shown, Tone::Rgb(GENERATED)));
                        after += width + 1;
                    }
                    head.push(span(after, "FPS", Tone::Dim));
                    head.push(right_c(format!("{ms:.1} ms"), Tone::Value));
                }
                None => {
                    head.push(span(0, "-", Tone::Dim));
                    head.push(span(3, "FPS", Tone::Dim));
                }
            }
            rows.push(Row { band: Band::Head, spans: head });

            // Row 2: Compact 2-row frame-time graph with 60/30 fps lines
            {
                let mut s: Vec<f32> = self.times.iter().copied().collect();
                s.sort_by(f32::total_cmp);
                let median = s.get(s.len() / 2).copied().unwrap_or(0.0);
                let top = longest.max(1000.0 / 30.0) * 1.05;
                let value_rgb = [146, 210, 255];
                let hitch_rgb = [255, 108, 96];
                let bars = self
                    .times
                    .iter()
                    .map(|&ms| vec![((ms / top * 255.0).clamp(0.0, 255.0) as u8, if ms > 1.5 * median { hitch_rgb } else { value_rgb })])
                    .collect();
                let lines = [(60.0f32, "60"), (30.0, "30")]
                    .into_iter()
                    .filter(|(fps, _)| 1000.0 / fps < top)
                    .map(|(fps, l)| (((1000.0 / fps) / top * 255.0) as u8, l.to_owned()))
                    .collect();
                rows.push(Row { band: Band::Graph { bars, rows: 2, lines }, spans: Vec::new() });
            }

            // Row 3: 1% low + P95 / P99
            let mut minute: Vec<f32> = self.minute.iter().copied().collect();
            minute.sort_by(f32::total_cmp);
            if minute.len() >= LOWS_LEAST {
                let k = ((minute.len() as f32 * 0.01).ceil() as usize).max(1);
                let low_fps = 1000.0 / (minute[minute.len() - k..].iter().sum::<f32>() / k as f32).max(0.001);
                let p95 = minute[((minute.len() - 1) as f32 * 0.95) as usize];
                let p99 = minute[((minute.len() - 1) as f32 * 0.99) as usize];
                rows.push(Row {
                    band: Band::Plain,
                    spans: vec![
                        span(0, "1%", Tone::Dim),
                        span(3, format!("{low_fps:.0}"), Tone::Value),
                        span(8, "P95", Tone::Dim),
                        span(12, format!("{p95:.1}"), Tone::Value),
                        span(19, "P99", Tone::Dim),
                        right_c(format!("{p99:.1}"), Tone::Value),
                    ],
                });
            }

            // Row 4: GPU % + VRAM GB
            let busy = f32::from_bits(BUSY.load(Ordering::Relaxed));
            let groups = crate::host::host().and_then(|h| h.video_memory_groups());
            let mut sys_spans = Vec::new();
            if !busy.is_nan() {
                sys_spans.push(span(0, "GPU", Tone::Dim));
                sys_spans.push(span(4, format!("{busy:.0}%"), Tone::Value));
            }
            if let Some(g) = groups {
                let tone = if g[0][1] > g[0][0] { Tone::Fixed } else { Tone::Value };
                sys_spans.push(right_c(format!("VRAM {:.1}/{:.0}G", gb(g[0][1]), gb(g[0][0])), tone));
            }
            if !sys_spans.is_empty() {
                rows.push(Row { band: Band::Plain, spans: sys_spans });
            }

            // Row 5 (only when compiling shaders or DLSS 5 active)
            let [_, _, making, waiting] = crate::pipeline::host_counts();
            if waiting > 0 {
                rows.push(Row {
                    band: Band::Plain,
                    spans: vec![
                        span(0, "PSO", Tone::Dim),
                        right_c(format!("{making} active / {} queued", waiting.saturating_sub(making)), Tone::Fixed),
                    ],
                });
            }
            Panel { columns: COMPACT_COLUMNS, rows }
        }

        fn panel(&self) -> Panel {
            let each = crate::dlssfg::generated_each();
            let sl_per = crate::slfg::shown_per_frame();
            let shown = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0)), Some(&(t1, c1))) if (each > 0 || sl_per > 1) && t1 > t0 => {
                    let rate = (c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64();
                    Some(if sl_per > 1 { rate * f64::from(sl_per) } else { rate })
                }
                _ => None,
            };
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let frame_ms = (n > 0).then(|| sum / n as f32);
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut rows = Vec::new();
            let groups = crate::host::host().and_then(|h| h.video_memory_groups());
            let [busy, copied] = [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));

            // ---- Head: large FPS, FG output FPS in brackets, frame time, 1% low
            let mut head = Vec::new();
            match frame_ms {
                Some(ms) => {
                    let rate = format!("{:.0}", 1000.0 / ms);
                    let mut after = rate.chars().count() as u16 * 2 + 1;
                    head.push(span(0, rate, Tone::Heading));
                    if let Some(shown) = shown {
                        let shown = format!("({shown:.0})");
                        let width = shown.chars().count() as u16;
                        head.push(span(after, shown, Tone::Rgb(GENERATED)));
                        after += width + 1;
                    }
                    head.push(span(after, "FPS", Tone::Dim));
                    head.push(right(format!("{ms:.1} ms"), Tone::Value));
                }
                None => {
                    head.push(span(0, "-", Tone::Dim));
                    head.push(span(3, "FPS", Tone::Dim));
                }
            }
            rows.push(Row { band: Band::Head, spans: head });
            let mut minute: Vec<f32> = self.minute.iter().copied().collect();
            minute.sort_by(f32::total_cmp);
            let enough = minute.len() >= LOWS_LEAST;
            if enough {
                let k = ((minute.len() as f32 * 0.01).ceil() as usize).max(1);
                let low_ms = minute[minute.len() - k..].iter().sum::<f32>() / k as f32;
                let low = format!("{:.1} FPS", 1000.0 / low_ms.max(0.001));
                let label = "1% LOW ";
                let col = COLUMNS.saturating_sub((low.len() + label.len()) as u16);
                rows.push(Row { band: Band::Plain, spans: vec![span(col, label, Tone::Dim), right(low, Tone::Value)] });
            }

            // ---- 3-row frame-time graph with 100/60/30 fps lines + P50/P95/P99/MAX row
            {
                let mut s: Vec<f32> = self.times.iter().copied().collect();
                s.sort_by(f32::total_cmp);
                let median = s.get(s.len() / 2).copied().unwrap_or(0.0);
                let top = longest.max(1000.0 / 30.0) * 1.05;
                let value_rgb = [146, 210, 255];
                let hitch_rgb = [255, 108, 96];
                let bars = self
                    .times
                    .iter()
                    .map(|&ms| vec![((ms / top * 255.0).clamp(0.0, 255.0) as u8, if ms > 1.5 * median { hitch_rgb } else { value_rgb })])
                    .collect();
                let lines = [(100.0f32, "100"), (60.0, "60"), (30.0, "30")]
                    .into_iter()
                    .filter(|(fps, _)| 1000.0 / fps < top)
                    .map(|(fps, l)| (((1000.0 / fps) / top * 255.0) as u8, l.to_owned()))
                    .collect();
                rows.push(Row { band: Band::Graph { bars, rows: 3, lines }, spans: Vec::new() });
            }
            if enough {
                let pct = |q: f32| minute[((minute.len() - 1) as f32 * q) as usize];
                let parts = [("P50", pct(0.5)), ("P95", pct(0.95)), ("P99", pct(0.99)), ("MAX", minute[minute.len() - 1])];
                let mut spans = Vec::new();
                for (i, (name, ms)) in parts.iter().enumerate() {
                    let col = (i as u16) * (COLUMNS / 4);
                    spans.push(span(col, *name, Tone::Dim));
                    spans.push(span(col + 4, format!("{ms:.1}"), Tone::Value));
                }
                rows.push(Row { band: Band::Plain, spans });
            }

            // ---- Frame time: GPU gauge + bound indicator
            if !busy.is_nan()
                && let Some(fms) = frame_ms
            {
                let gpu_ms = fms * busy / 100.0;
                let mut heading = section("Frame time");
                if busy > 85.0 {
                    heading.spans.push(right("GPU BOUND", Tone::Rgb(BOUND)));
                }
                rows.push(heading);
                let scale = fms.max(1.0);
                rows.push(Row {
                    band: Band::Gauge {
                        from: 11,
                        to: COLUMNS - 10,
                        parts: vec![(((gpu_ms / scale).clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16, GPU_BAR)],
                        mark: None,
                    },
                    spans: vec![span(0, "GPU", Tone::Text), right(format!("{gpu_ms:.1} ms"), Tone::Value)],
                });
            }

            // ---- Display: HDR/SDR, Frame Gen, DLSS 5
            rows.push({
                let mut s = section("Display");
                s.spans.push(right(if crate::hdr::hdr_active() { "HDR" } else { "SDR" }, Tone::Value));
                s
            });
            let (fg, fg_tone) = if sl_per > 1 {
                (format!("Streamline {sl_per}x"), Tone::Rgb(GENERATED))
            } else {
                match crate::dlssfg::running() {
                    Some(g) if each > 0 => (format!("{} {}x", g.name(), each + 1), Tone::Rgb(GENERATED)),
                    _ => (larp_core::i18n::text("menu.choice.off").to_owned(), Tone::Dim),
                }
            };
            rows.push(line("Frame gen", fg, fg_tone));
            if crate::nr::active() {
                rows.push(line("DLSS 5", "Neural Rendering", Tone::Rgb(GENERATED)));
            }

            // ---- Memory: compact single VRAM gauge + 2-per-row pools + RAM
            rows.push(section("Memory"));
            if let Some(g) = groups {
                let target = crate::cardmem::figures().map_or(g[0][0], |f| f.target());
                memory_gauge(&mut rows, g[0][0], g[0][1], target);
                if g[1][1] >= 1 << 29 {
                    rows.push(line(
                        larp_core::i18n::text("perf.shared"),
                        format!("{:.1} / {:.1} GB", gb(g[1][1]), gb(g[1][0])),
                        Tone::Value,
                    ));
                }
            }
            if let Some((load, used, installed)) = ram() {
                rows.push(line("RAM", format!("{:.1} / {:.0} GB  {load}%", gb(used), gb(installed)), Tone::Value));
            }
            rows.push(line("larp RAM", format!("{:.1} GB", gb(crate::host::private_resident())), Tone::Value));

            // ---- Renderer
            rows.push(section("Renderer"));
            let [made, loaded, making, waiting] = crate::pipeline::host_counts();
            rows.push(line(larp_core::i18n::text("perf.pipelines"), format!("{}", made + loaded), Tone::Value));
            if waiting > 0 {
                let queued = waiting.saturating_sub(making);
                rows.push(line(
                    larp_core::i18n::text("perf.compiling"),
                    larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                    Tone::Fixed,
                ));
            }
            if !busy.is_nan() {
                rows.push(line("GPU copies", format!("{copied:.0} MB/frame"), Tone::Value));
            }
            if let Some(session) = session() {
                rows.push(line("Session", session, Tone::Value));
            }

            // ---- Footer: GPU + CPU + frame count
            rows.push(Row { band: Band::Rule, spans: Vec::new() });
            if let Some(name) = gpu_name() {
                let load = (!busy.is_nan()).then(|| format!("{busy:.0}%")).unwrap_or_default();
                rows.push(Row {
                    band: Band::Plain,
                    spans: vec![span(0, fit(&name.to_uppercase(), (COLUMNS - 8) as usize), Tone::Dim), right(load, Tone::Value)],
                });
            }
            rows.push(Row {
                band: Band::Plain,
                spans: vec![
                    span(0, fit(&cpu_name().to_uppercase(), (COLUMNS - 18) as usize), Tone::Dim),
                    right(
                        format!("{}FRAME {:06}", cpu_load().map_or_else(String::new, |l| format!("{l:.0}%  ")), super::presents()),
                        Tone::Dim,
                    ),
                ],
            });
            Panel { columns: COLUMNS, rows }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{bare, fit};

        #[test]
        fn names_lose_marks_clock_cores_and_graphics() {
            assert_eq!(bare("AMD Ryzen 5 7600 6-Core Processor          "), "AMD Ryzen 5 7600");
            assert_eq!(bare("13th Gen Intel(R) Core(TM) i7-13700K"), "Intel Core i7-13700K");
            assert_eq!(bare("Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz"), "Intel Core i7-9700K");
            assert_eq!(bare("AMD Ryzen 7 5700G with Radeon Graphics"), "AMD Ryzen 7 5700G");
            assert_eq!(bare("AMD Radeon RX 7800 XT"), "AMD Radeon RX 7800 XT");
        }

        #[test]
        fn fit_counts_wide_characters_twice() {
            assert_eq!(fit("resolution", 3), "res");
            assert_eq!(fit("RT", 10), "RT");
        }
    }
}
