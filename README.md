# xbox-translator

A **performance-first, evidence-driven fork** of [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) (originally [VIctory](https://github.com/Marvisak/VIctory)) that runs an Xbox Series title natively on Windows from files the user supplies.

**This repository contains no game files, code, or assets.** You need your own copy of the game. It is not affiliated with or endorsed by the game's developer or publisher.

---

## Why Use `xbox-translator`?

- **Noticeably smoother frame pacing:** Designed from the ground up to hold a **`<= 33.3 ms` floor with `0.0% >= 50 ms` hitches**, even during heavy `15k–26k`-draw downtown streaming.
- **Measurably faster on high-end Windows + NVIDIA systems:** Combines multi-threaded thin command lists, zero-copy `HostList` fusion, ReBAR `GPU_UPLOAD` AVX2 NT streaming, folded `PreSubmitBatch`, fresh zeroed D3D12 heap pools, CCD/P-core isolation, and PR `#5457` RT shaders — outperforming both upstream `larp` and `Darner` in matched 4K DLSS Quality/Performance benchmarks.
- **Zero guesswork or dead flags:** Every optimization is gated by Tracy / `LARP_CARD_TIMES` / Nsight profiling and verified with matched A/B benchmarks — anything neutral or slower is reverted.
- **Drop-in compatible:** Uses the same saves, `settings.ini`, `controls.ini`, `mods\`, and warm shader cache layout as `gamingwithhomie/larp`.

## What This Fork Does vs. Doesn't Do

| What It **Does** | What It **Doesn't** Do |
|---|---|
| Eliminates CPU & D3D12 hitch sources (`CreateCommittedResource`, `heap_pass`, `pso_wait`, `COPY` queue stalls, background-thread preemption) | **Does not ship game files, assets, or binaries** — you must supply your own copy of the title |
| Collapses GPU submission overhead (`LARP_HOSTLIST_FUSE`, `PreSubmitBatch` folding, ReBAR `GPU_UPLOAD` fed heap, `gpu_wait_ms = 0.00 ms`) | **Does not bundle a GUI launcher** or extra upscaler stacks like XeSS 3 / DLSS Ray Reconstruction (see [`skuza-oss/vodka`](https://github.com/skuza-oss/vodka) if you want those) |
| Ports high-value visual, RT, and display fixes (`#5457` RT shaders, `#3260`/`#3261` mirror makeup, NVIDIA shadow mip offset, `#716`, `#5522`, water haloing, fast-turn motion vectors) | **Does not prioritize AMD/Linux-specific release packaging** — AMD RX 9000 and Linux/Proton users should use upstream [`gamingwithhomie/larp`](https://github.com/gamingwithhomie/larp) |
| Documents every optimization, benchmark generation, and reverted experiment transparently | **Does not keep speculative tweaks** (e.g., async compute, barrier coalescing, `LARP_HOST_FLOAT`) that fail to deliver measured gains |

---

## Goal vs. Upstream

| | `gamingwithhomie/larp` (Upstream) | `kirksw/xbox-translator` (This Fork) |
|---|---|---|
| **Primary Goal** | Broad community compatibility across Windows (NVIDIA/AMD), Linux/Proton, localization, and packaged releases | **Eliminate frame-time hitches (`<= 33.3 ms` floor, `0% >= 50 ms`) and maximize native 4K DLSS Quality + Ray Tracing throughput** |
| **Engineering Discipline** | Community feature & compatibility merges | **Strict A/B benchmarking on deterministic city sweeps** — every perf change must prove a measurable FPS or tail-latency win across matched draw buckets (`1k–4k`, `4k–7k`, `7k–10k`, `10k–15k`, `15k+`), or it is **reverted** |
| **Core Pipeline** | Direct command-list recording, standard staging copy queue, default thread scheduling | **Thin multi-threaded command lists (`LARP_THIN`) + zero-copy single-chunk `HostList` fusion (`-61.3%` lists)**, **ReBAR `GPU_UPLOAD` fed heap (`-62%` `COPY` queue traffic) with AVX2 NT streaming**, **folded `PreSubmitBatch`**, **background-preallocated fresh zeroed D3D12 heap pools**, **AVX2 snapshot-diff `bufobj` uploads**, **CCD/P-core background isolation (`LARP_BG_ISOLATE`)**, and **`> 60 Hz` frame-event clock** |
| **Visual & RT Parity** | Upstream visual/RT fixes | Carries the key upstream + `vodka` visual/RT/FG fixes (PR `#5457` `-O3`/`fp16`/`SKIP_PROCEDURAL_PRIMITIVES` RT shaders, mirror makeup `#3260`/`#3261`, NVIDIA shadow mip offset, water/edge haloing, fast-turn motion vectors, RT compaction, >1440p tiles `#716`, fog slack `#5522`) |

---

## Performance Snapshot: `xbox-translator` vs. Upstream `larp` & `Darner`

### Matched 3-Way City Shootout (Ryzen 9 9950X3D2 + RTX 4090, 4K DLSS Preset M, FG OFF, RT ON)

| Mode | Metric | `xbox-translator` (`967bad43` baseline) | Upstream `larp` (`4f8d3968`) | `Darner` (`35006bc3`, ReBAR ON) | `xbox-translator` Lead |
|---|---|---:|---:|---:|---|
| **4K DLSS Quality** (`1440p → 4K`) | **Avg FPS** | **44.84 fps** | 41.98 fps | 29.69 fps | **`+6.8%` vs `larp`**, **`+51.0%` vs `Darner`** |
| | **P95 frame time** | **30.17 ms** | 37.1 ms | 48.0 ms | **`-18.7%` vs `larp`**, **`-37.1%` vs `Darner`** |
| | **P99 (hitching)** | **38.80 ms** | 58.1 ms | 76.5 ms | **`-33.2%` vs `larp`**, **`-49.3%` vs `Darner`** |
| | **Max steady hitch / `>= 50 ms`** | **43.6 ms (`0.0%`)** | 54.4–123.2 ms | 61.9–91.0 ms (`1–3/s`) | **`-51% to -65%` vs `larp`**, **`0% >= 50 ms`** |
| **4K DLSS Performance** (`1088p → 4K`) | **Avg FPS** | **51.70 fps** | 48.24 fps | 30.87 fps | **`+7.2%` vs `larp`**, **`+67.5%` vs `Darner`** |
| | **P95 / P99 (hitching)** | **27.75 / 37.44 ms** | 34.7 / 51.9 ms | 39.6 / 67.3 ms | **`-20.0%` P95 / `-27.9%` P99 vs `larp`**; **`-29.9%` P95 / `-44.4%` P99 vs `Darner`** |

### Heavy `city_drive` Shootout (`xbox-translator` `c62ef1a9` vs. `skuza-oss/vodka` v0.5.5 `8c65543`)

Matched 600-tick ~900 m downtown streaming loop (peaks `20k–26k` draws, 4K DLSS Quality `1440p → 4K`, FG OFF, Reflex OFF, RT ON, Ryzen 9 9950X3D2 + RTX 4090, warm caches):

| Metric | `xbox-translator` (`c62ef1a9` / `3f21de67`) | `skuza-oss/vodka` v0.5.5 (`8c65543`) | `xbox-translator` Lead |
|---|---:|---:|---|
| **Avg FPS (600-tick wall-clock)** | **`43.04–43.10 fps`** (`~14.4 s`) | `37.1 fps` avg (`19.45 s` wall-clock) | **`+16.1%` avg FPS (`-5.0 s` faster)** |
| **P95 frame time** | **`28.28–28.51 ms`** | `64.1 ms` avg (`54.4–72.4 ms`) | **`-55.6%` lower P95** |
| **P99 frame time (hitching)** | **`30.76–37.62 ms`** | `86.3 ms` avg (`65.5–101.7 ms`) | **`-56% to -64%` lower P99** |
| **Frame-to-frame jitter (`change med / P95`)** | **`0.3–0.4 ms` / `1.8–8.0 ms`** | `11.6–15.2 ms` / `41.5–63.2 ms` | **`~30×` lower median jitter** |
| **Worst hitch (`Max`)** | **`45.7–52.8 ms`** (`0.0%–0.3% >= 50 ms`) | `86.1–194.0 ms` (every 5 s window) | **`-60% to -75%` lower max hitch** |

### Further Gains Landed Since That Baseline (`967bad43 → c62ef1a9`)

- **City Orbit (4K DLSS-Q, FG OFF, RT ON):** Heavy (`>= 4k` draws) **`42.67 → 46.8–47.1 fps` (`+10.1%`)**, heavy P95 **`34.7 → 26.57 ms` (`-8.1 ms`)**, `gpu_wait_ms` **`1.20–3.32 ms → 0.00 ms` (`-100%`)**, `1k–4k` gameplay **`> 61 fps`**.
- **Heavy 600-Tick `city_drive` (~900 m downtown streaming, peaks `20k–26k` draws, 4K DLSS-Q, FG OFF, RT ON):** Overall **`40.63 → 43.10 fps`**, P95 **`32.08 → 28.28 ms`**, P99 **`30.76 ms`**, **`0.0% >= 50 ms`** — including **`+3.04 fps` (`+8.0%`)** on `4k–7k` draws and **`+3.71 fps` (`+10.6%`)** on `7k–10k` draws.

> See **[`docs/comparison.md`](docs/comparison.md)** for the full fork comparison (`xbox-translator` vs. `gamingwithhomie/larp` vs. `skuza-oss/vodka` vs. `Darner`) and **[`PERFORMANCE.md`](PERFORMANCE.md)** for the complete commit-by-commit timeline and reverted experiments.

---

## Documentation Hub

| Page | What It Covers |
|---|---|
| **[Performance Evolution (`PERFORMANCE.md`)](PERFORMANCE.md)** | Commit-by-commit measured FPS, P95/P99, `prep_ms`, and `gpu_wait_ms` gains + every tested & reverted experiment |
| **[Benchmarking Methodology (`docs/benchmarking-methodology.md`)](docs/benchmarking-methodology.md)** | How our test harness evolved (manual logs → deterministic orbit → 26k-draw `city_drive`) + strict A/B rules |
| **[Fork Comparison (`docs/comparison.md`)](docs/comparison.md)** | Head-to-head benchmarks and feature/architecture matrix vs. upstream `larp`, `vodka`, and `Darner` |
| **[Architecture & Optimizations (`docs/architecture-and-optimizations.md`)](docs/architecture-and-optimizations.md)** | Deep dive into `LARP_THIN`, `HostList` fusion, ReBAR `GPU_UPLOAD`, `PreSubmitBatch` folding, fresh heaps, `LARP_BG_ISOLATE`, and recommended env vars |
| **[Setup, Quick Start & Save Migration](docs/setup-and-quickstart.md)** | Folder layout, `nv-profile --mb 2048`, VRAM presets (`series-s` / `series-x`), and save transfers |
| **[Troubleshooting, Exit Codes & Crash Offsets](docs/troubleshooting-and-crashes.md)** | Fixes for `0x887A0005`, `0xC0000005`, `WaterTarget`, missing `ttdb_graphics.ttpf`, and `larp zip-logs` |
| **[Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)** | Raw Input mouse look, `controls.example.ini`, native DualSense HID, and `mods\` loader |
| **[Environment Variables Reference](docs/environment-variables.md)** | Complete `larp.exe` CLI and `LARP_*` switch reference |
| **[Community FAQ](docs/faq.md)** | UMA memory behavior, RT/upscaler defaults, shader heap setup, and common questions |

---

## Quick Build & Run

Requirements: Windows 10/11 x64, Rust (`1.98+` or latest `stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK (`dxc.exe`).

```powershell
cargo build --release -p larp
```

On NVIDIA GPUs, set the driver shader heap once from an **Administrator PowerShell**:

```powershell
.\target\release\larp.exe nv-profile --mb 2048   # use --mb 1024 on 8 GB VRAM cards
```

For recommended high-performance environment variables (`LARP_BG_ISOLATE=1`, `LARP_HEAP_GPU_UPLOAD=1`, `LARP_THIN_THREADS=6`, etc.), see **[`docs/architecture-and-optimizations.md`](docs/architecture-and-optimizations.md#recommended-high-performance-environment-variables)**.

---

## Credits & License

- **[gamingwithhomie/larp](https://github.com/gamingwithhomie/larp)** — upstream community fork (`GPL-3.0-or-later`).
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile`, HDR10, exposure, and audio/compatibility references.
- **[skuza-oss/vodka](https://github.com/skuza-oss/vodka)** & community contributors for selected visual/RT bug fixes (`#215`/`#1816`, `#117`/`#3362`, `#154`).
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
