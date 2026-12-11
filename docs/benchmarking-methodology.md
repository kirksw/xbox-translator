# Benchmarking Methodology Evolution

Measuring a real-time Xbox Series → D3D12 translation layer is notoriously easy to get wrong: raw average FPS hides 50–200 ms hitches, background shader compilation skews runs, and short camera loops miss heavy city streaming loads.

This page documents how our benchmarking methodology evolved across **three distinct generations** — and why numbers from different generations should **never** be compared directly against each other. To run the exact benchmark yourself, see **[`tools/bench/README.md`](../tools/bench/README.md)**.

---

## Summary of Benchmark Generations

| Generation | Period | Hardware | Workload | Live Gameplay (`>= 1k` draws) | Peak Draw Count | Primary Blind Spot Solved |
|---|---|---|---|---:|---:|---|
| **Gen 1 — Manual Roam + `hitch:` Logs** | Dec 4–7 | i7-12700K + RTX 4090 | Free-roam driving/walking (`xbox-play-*.log`) | Variable | Variable | Replaced misleading 5 s vs. 1 s log averages with per-frame `hitch:` breakdowns (`LARP_HITCH_MS=33.3`) |
| **Gen 2 — Deterministic City Orbit (`Bench-Xbox` v1)** | Dec 8–10 | i7-12700K → Ryzen 9 9950X3D2 + RTX 4090 | 300-tick locked 28 m orbit (`Anchor=(-472.83, 1237.09, 8.00)`, 24 veh + 20 peds, `am_thunder_storm`) | `~42%` (57.9% `< 1k` fade/Bink) | ~7k (only 2 frames `>= 10k`) | Eliminated manual variance (`~1.3%` repeatability), added per-frame CSV + auto-Tracy capture |
| **Gen 3 — Heavy `city_drive` (`Bench-Xbox` v2)** | Dec 11–Present | Ryzen 9 9950X3D2 + RTX 4090 | 600-tick ~900 m elevated downtown skyline/avenue loop (`36` veh + `28` peds, `75°` FOV, continuous `SET_FOCUS_POS_AND_VEL` streaming) | **`95.7%`** | **`19,985–26,274` draws** (med `~5,900`) | Exposed real heavy city streaming (`10k–26k` draws), `heapfeed` ReBAR flush cost, and Ada RT shader bottlenecks |

---

## Gen 1 — Manual Gameplay Logs & Per-Frame `hitch:` Telemetry (Dec 4–7)

Early measurements relied on manual play sessions and `larp`'s built-in periodic log lines.

### Pitfalls Discovered
1. **Window mismatch in `larp` logs:** `times between presents` percentiles cover a **5-second** window, whereas the adjacent `fps / preparing / GPU / draws` summary averages only the **last ~1 second** (and `making` is a single instant). Correlating 5 s P99 spikes against 1 s draw/prep averages led to false causal attributions.
2. **Non-deterministic traffic, weather, and camera:** A 3–5% optimization was smaller than run-to-run scene variance.
3. **Mean FPS masked hitches:** Sessions could average 45+ fps while still suffering 50–800 ms frame-time spikes.

### Improvements Introduced
- Added a **per-frame `hitch:` breakdown logger** (`LARP_HITCH_MS=33.3` default) emitting exact per-frame attribution:
  ```text
  hitch: 41.5 ms (draws=17182 | present: drain=5.7 held=0.0 | worker: thin_wait=2.1 heap_wait=0.0 lock=0.0 sweep=0.0 prep=21.6[tex=11.0] gpu_wait=0.0 ms)
  ```
- Standardized **draw-count bucketing** (`1k–3k`, `3k–5k`, `5k–7k`, `7k+`) and tail metrics (`P95`, `P99`, `% >= 33.3 ms`, `% >= 50 ms`, `Max`) rather than raw session means.

---

## Gen 2 — Deterministic City Orbit (`Bench-Xbox` v1, Dec 8–10)

To get repeatable, hands-free A/B comparisons, we built a custom deterministic benchmark harness:
- **In-game mod (`larp_bench.asi` via ViceHook):** Teleports to a locked downtown anchor (`-472.83, 1237.09, 8.00`), locks time of day and weather (`am_thunder_storm`), zeroes ambient traffic/ped density, spawns a fixed deterministic set of **24 vehicles + 20 peds**, and steps a scripted camera on a 28 m orbit for 300 ticks.
- **Translator IPC & CSV (`LARP_BENCH_OUT`):** Signals `Local\LarpBenchStart` / `Stop` to record exact per-frame CSV rows (`frame_ms`, `draws`, `thin_wait_ms`, `heap_wait_ms`, `prep_ms`, `tex_send_ms`, `gpu_wait_ms`) with optional automatic `.tracy` capture (`Bench-Xbox-Tracy`).
- **Locked baseline settings:** 4K DLSS Quality (`2560x1440 → 3840x2160`, preset M), Frame Generation **OFF**, Reflex **OFF**, Ray Tracing + distant RT shadows **ON**, warm shader cache.

### What Gen 2 Unlocked
- Achieved **~1.3% run-to-run FPS repeatability**, enabling confident 2-run A/B verdicts on sub-millisecond optimizations.
- Caught and verified fixes for `pso_wait` (`869 ms → 0`), `heap_pass` D3D12 creation (`24.1 ms → 36 us`), `CreateCommittedResource3` HUD/Bink stalls (`76 ms → 0`), `PreSubmitBatch` folding (`-6.7 ms` heavy P95), AVX2 `bufobj` snapshot-diff, ReBAR `GPU_UPLOAD` fed heap (`-71%` copy-queue waits), `BUFFERS = 3`, `> 60 Hz` frame-event clock, and single-chunk `HostList` fusion (`gpu_wait_ms → 0.00 ms`).

### Why Gen 2 Hit a Ceiling
An audit on Dec 11 showed that Gen 2's short 28 m stationary orbit had two blind spots:
1. **`57.9%` of recorded frames were `< 1k`-draw Bink/fade frames** before gameplay fully settled.
2. **Only 2 frames reached `>= 10k` draws** — missing the `10k–26k`-draw city streaming workloads encountered while driving at speed.

---

## Gen 3 — Heavy Downtown `city_drive` (`Bench-Xbox` v2, Dec 11–Present)

We upgraded `larp_bench.asi` to a **600-tick, ~900 m elevated downtown skyline/avenue loop** (`-Mode city_drive`):
- **Start gate:** Waits for `IS_SCREEN_FADED_IN()` before signaling `LarpBenchStart`, raising live gameplay frames (`>= 1k` draws) from `42%` to **`95.7%`**.
- **Heavy streaming & geometry stress:** Continuous `SET_FOCUS_POS_AND_VEL` streaming along a ~900 m downtown route (`14–22 m` above ground), **36 vehicles + 28 peds** spawned inside the loaded anchor sphere, widened **`75°` FOV** (exposing dense building/LOD/shadow/RT geometry).
- **Real heavy draw distribution:** Median **`5,665–5,900` draws**, substantial sample counts across `1k–4k`, `4k–7k`, `7k–10k`, `10k–15k`, and `15k+`, peaking at **`19,985–26,274` draws**.

### What Gen 3 Immediately Exposed
- **CPU streaming pressure (`prep_ms = 7.3–14.2 ms` on `15k+` draws):** Tracy on `city_drive` immediately pinpointed `heapfeed::flush_direct_writes` (`1.91 ms/f`, max `6.75 ms`), leading directly to `7bbcd7bd` (4×-unrolled AVX2 NT streaming + zero-fill elision: **`-3.27 ms` `prep_ms` and `-2.47 ms` P95 on `15k+` draws**).
- **Ada RT shader GPU cost (`graphics queue = 20.94 ms`):** `LARP_CARD_TIMES=1` on `city_drive` flagged RT replacement shader `6d7fe7745ab9c6d8` as the #1 GPU compute pass (`0.718 ms/f`, max `5.780 ms`), leading directly to `8044cbcf` (porting PR `#5457`: **`+2.46 fps` overall, `+3.04 fps` on `4k–7k`, `+3.71 fps` / `+10.6%` on `7k–10k`**).

---

## Profiling Stack & A/B Discipline

Every optimization in `xbox-translator` follows four non-negotiable rules:

1. **Measure before optimizing (Phase 0 gate):** Use **Tracy** (CPU threads, mutexes, submission stages), **`LARP_CARD_TIMES=1`** (per-pass GPU timestamps, inter-list/copy-queue bubbles, `compute queue` utilization), or **Nsight Graphics** (Ada hardware front-end WFI / `GO_IDLE` / `subchsw` counters) to confirm the bottleneck is real before writing code.
2. **Matched apples-to-apples slices:** Run 2+ warm `release` passes per candidate on the exact same commit baseline, settings, and benchmark generation, and compare **matched draw buckets** (`1k–4k`, `4k–7k`, `7k–10k`, `10k–15k`, `15k+`) alongside `med`, `P95`, `P99`, `% >= 33.3 ms`, `% >= 50 ms`, `prep_ms`, and `gpu_wait_ms`.
3. **Hardware provenance:** Always record CPU, GPU, thread placement (`bound="0-15"` CCD0 / `bg="16-31"` CCD1), `nv-profile` shader heap size, exact commit hash, and active `LARP_*` flags.
4. **Revert neutral or regressing changes:** No dead flags or speculative tweaks stay in `main` — every negative result is reverted cleanly and logged in [`PERFORMANCE.md`](../PERFORMANCE.md#tested--reverted-experiments-negative-results) so it isn't retried later.
