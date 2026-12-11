# Performance Evolution (`xbox-translator`)

This document tracks the measured, commit-by-commit performance evolution of `kirksw/xbox-translator` (a performance-focused fork of `gamingwithhomie/larp`). Every optimization kept in `main` was verified via matched A/B benchmarks (comparing steady-state gameplay draw buckets, median/P95/P99 frame times, `% >= 33.3 ms` / `% >= 50 ms`, `prep_ms`, and `gpu_wait_ms`). Any experimental change that proved neutral or regressed was reverted and recorded in the **Tested & Reverted** section below.

---

## Test Systems & Benchmarks

- **Phase 1 (30 fps floor & CPU hitch elimination):** Intel i7-12700K + NVIDIA RTX 4090, 4K DLSS Quality (`2560x1440 → 3840x2160`, preset M), Frame Generation **OFF**, Reflex **OFF**, Ray Tracing + distant RT shadows **ON**.
- **Phase 2 (4K DLSS-Q throughput & GPU/submission pipeline):** AMD Ryzen 9 9950X3D2 (`bound="0-15"` CCD0, `bg="16-31"` CCD1 via `LARP_BG_ISOLATE=1`) + NVIDIA RTX 4090, `nv-profile --mb 2048`, 4K DLSS Quality, FG **OFF**, Reflex **OFF**, RT + distant RT shadows **ON**, `LARP_THIN_THREADS=6`.
- **Benchmarks** *(see [`docs/benchmarking-methodology.md`](docs/benchmarking-methodology.md) for the full Gen 1 → Gen 3 harness evolution and A/B rules)*:
  1. **City Orbit (`Bench-Xbox`, 300 ticks):** Deterministic downtown anchor (`-472.83, 1237.09, 8.00`), 24 vehicles + 20 peds, `am_thunder_storm`.
  2. **Heavy `city_drive` (`Bench-Xbox`, 600 ticks, introduced 2026-12-11):** ~900 m elevated downtown skyline/avenue loop with continuous `SET_FOCUS_POS_AND_VEL` streaming, 36 vehicles + 28 peds, `75°` FOV (`95.7%` live gameplay `>= 1k` draws, median `5,900` draws, peaks **`19,985–26,274` draws**).

---

## Commit-by-Commit Performance Timeline

### Phase 1 — Achieving a Locked 30 fps (`<= 33.3 ms`) Floor (i7-12700K + RTX 4090)

| Commit | Change | Measured Impact |
|---|---|---|
| `85d496a` | **Background-preallocated `64 MiB` fresh zeroed D3D12 heap pool (`LARP_SHADOW_FRESH_HEAPS`) + `STEADY_WORLD_FRAMES` hysteresis fix** | Eliminated `pso_wait >= 10 ms` stalls (`36 → 0`; Max `869.4 ms → 50.8 ms`); `heap_pass_slow >= 10 ms` `63 → 1` (`create_us` `24,124 → 36 us`, **670× faster**); `thin_wait` **-7×** (`1.59 → 0.22 ms`); `>= 33.3 ms` `11.3% → 6.3%`, **`0.0% >= 50 ms`**. |
| `a25bf48c` | **`LARP_FRESH_TEXTURES=1` (`<= 1 MiB` non-RT/DS transient textures placed in fresh heaps)** | Eliminated `538` slow `CreateCommittedResource3` calls (`2.66 ms` avg, up to `76 ms` in HUD LUTs); **48.75 / 48.23 fps**, med `18.82 / 19.14 ms`, Max `44.8 ms`, `0.0% >= 50 ms`. |
| `fcd21588` | **`LARP_FRESH_GPU_UPLOAD=1` (fresh `GPU_UPLOAD` heap pool for thin-list scratch chunks)** | `take_chunk >= 1 ms` **`12 → 0` (100% eliminated)**; `ThinMs` `0.34 → 0.09 ms` (**-3.8×**); **49.04 fps**, med `18.38 ms`, **P95 `32.88–33.12 ms` (`< 33.3 ms`)**, Max `40.16 ms`, `0.0% >= 50 ms`. |
| `9776ed01` | **Raise `FRESH_TEX_MOST` to `8 MiB` (Bink Y planes) + lock-free `HostList::has_open_uses`** | `+0.69 fps`, P95 `-2.2 ms`, P99 `-2.7 ms`, `>= 33.3 ms` `-2.1 pp`. |
| `86dc8049` | **Unlock global `OWNED_SENDS` across `read_title` + `loaded_handed::try_precreate` + `mips::sent_batch`** | Eliminated `2,340 → 0` inline `texheap` placements on `larp-submit`; **48.61 / 48.55 fps**, **`PrepMs` `-12.3%` (`3.44 / 3.29 ms`)**, **`TexMs` `-17.2%` (`1.20 / 1.12 ms`)**, `0.0% >= 50 ms`. |
| `43b3a59d` | **Add `90` / `120` fps `frame_rate` options + Reflex `off` validation** | Proved `reflex=off` cuts matched steady-state P95 by **`-13 to -17 ms`** (`41.2–43.4 → 25.25–31.86 ms`) and `>= 33.3 ms` from `14.6%` to `0.7%–4.5%`. |
| `6a0ce4ef` .. `69cdbf26` | **Upstream Batches 1–5 (NVMe `ReOpenFile`, `ownedslab`, RT sorted cursor, scoped shader cache, wave32 translation/shadows, warm pipeline manifest + NVIDIA static samplers)** | **Boot-to-gameplay `-31.3%` (`56.9 s → 39.1 s`)**; new 12700K lows `>= 33.3 ms = 1.9%–2.0%`, `P95 = 25.81–26.62 ms`. |
| `fc1a5464` .. `967bad43` | **Ranks #1–#5 CPU Optimizations (`LARP_BG_ISOLATE`, `LARP_OPT_PRE_BATCH`, batched `open_uses`, 64 KiB `UploadSlab` + `CHUNK=1024` + `TLS_WORDS`, `HostList::clear_mut` + empty thin-list skip)** | Final 12700K heavy (`>= 4k` draws): **`37.54 / 37.98 fps` (`+0.76 fps`)**, **`ThinMs` `-46%`**; on 9950X3D2 `LARP_BG_ISOLATE=1` eliminated `141–206 ms` `thin_wait` preemption spikes (**`0.0% >= 50 ms`**). |

### Phase 2 — 9950X3D2 + RTX 4090 Submission Collapse, ReBAR & GPU RT Wins

#### City Orbit Benchmark (`Anchor=(-472.83, 1237.09, 8.00)`, 4K DLSS Quality)

| Commit | Change | Measured Impact |
|---|---|---|
| `967bad43` | **9950X3D2 + RTX 4090 Baseline (`LARP_BG_ISOLATE=1`)** | Full: `50.71 / 50.63 fps`, `0.0% >= 50 ms`; heavy (`>= 4k` draws): `42.67 fps`, heavy P95 `34.7 ms`, heavy `PrepMs` `5.29 ms`. *(3-way head-to-head shootout vs upstream `larp` `4f8d3968` & `Darner` `35006bc3`: **`+6.8%–7.2%` over upstream `larp`**, **`+51%–67%` over `Darner` ReBAR ON**.)* |
| `bf11bfbd` | **Fold non-descriptor `PreSubmitBatch` into main `GRAPHICS.ExecuteCommandLists`** | Heavy **`+1.34 fps` (`42.67 → 44.00`)**, heavy **P95 `-6.7 ms` (`34.7 → 28.0 ms`)**, full **P99 `30.62 / 30.71 ms`**, `>= 33.3 ms = 0.3% / 1.0%`, heavy `PrepMs` `5.29 → 4.26 ms` (`-1.03 ms`). |
| `82e795e7` | **AVX2 bounded snapshot-diff uploads for open-locked `bufobj` rings** | Full **`51.58 / 52.14 fps` (`+0.93 fps`)**, heavy **`44.64 / 46.06 fps` (`+1.35 fps`)**, heavy med `-1.05 ms`, heavy **P99 `32.27 / 32.52 ms` (`< 33.3 ms`)**. |
| `dc801b9f` | **Opt-in ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` fed graphics heap (`LARP_HEAP_GPU_UPLOAD=1`)** | Eliminated `26.6 MB/f` (62% of `COPY` queue traffic); `behind a wait for the copy queue` **`0.900 → 0.257 ms/f` (`-71%`)**; full **`53.19 / 52.91 fps` (`+1.19 fps`)**, heavy **`47.14 / 46.82 fps` (`+1.63 fps`)**, **`+4.31 fps` (`+10.1%`) over `967bad43`**. |
| `dc4d2979` | **Triple-buffered flip-discard swapchain (`BUFFERS = 3`) + `LARP_THIN_THREADS=6`** | Cut `between lists: a submission not yet sent` `1.884 → 1.230 ms/f`, heavy P95 `-1.28 ms`, full P99 `< 33.3 ms` (`32.03 / 32.82 ms`), `0.0% >= 50 ms`. |
| `da4bd23c` | **Honor `frame_rate > 60` in `frame.rs` frame-event clock** | Eliminated `2.52 ms/f` artificial 60 Hz `frame::wait()` sleep; `1k–4k` **`58.4 → 61.7 fps`** (`med 16.9 → 15.3 ms`), `>= 1k` steady **`49.2 → 53.7 fps`** (`med 21.4 → 17.6 ms`). |
| `bb877e8c` | **Zero-copy single-chunk `HostList` fusion (`LARP_HOSTLIST_FUSE=1`)** | Fused `-61.3%` of gameplay lists (`88.9%` single-chunk, `63.7%` 0-draw); **`gpu_wait_ms` `1.20–3.32 ms → 0.00 ms` (`-100%`)**, `>= 1k` **P95 `-1.03 ms` (`25.50 → 24.47 ms`)**, `4k–7k` **P95 `-2.37 ms` (`28.94 → 26.57 ms`)**, intra-submission GPU list transitions **`-46.7%`**, post-list-start GPU bubbles **`-49.0%`**. |

#### Heavy `city_drive` Benchmark (`600` ticks, ~900 m downtown streaming, peaks `20k–26k` draws, 4K DLSS Quality)

| Commit | Change | Measured Impact (`city_drive` 2-run matched A/B) |
|---|---|---|
| `bb877e8c` | **Heavy `city_drive` Baseline** | ALL `40.74 fps` (`P95 32.01 ms`, `prep_ms 7.31 ms`); `1k–4k` `49.84 fps`; `4k–7k` `38.2 fps`; `7k–10k` `35.2 fps`; `10k–15k` `34.3 fps`; `15k+` `33.03 fps` (`prep_ms 14.17 ms`, `P95 33.76 ms`). |
| `7bbcd7bd` | **4×-unrolled AVX2 `_mm256_stream_si256` NT streaming + zero-fill elision in `heapfeed::flush_direct_writes`** | ALL `prep_ms` **`7.31 → 6.82 ms` (`-0.49 ms`)**; `1k–4k` **`+0.65 fps` (`49.84 → 50.49 fps`)**; **`15k+` draws `prep_ms` `14.17 → 10.89 ms` (`-3.27 ms`)**, **`15k+` FPS `33.03 → 33.96 fps` (`+0.92 fps`)**, **`15k+` P95 `33.76 → 31.29 ms` (`-2.47 ms`, now `< 33.3 ms`)**. |
| `8044cbcf` | **Port upstream PR `#5457` RT replacement shaders (`-O3`, `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` across 397 sites, `float16_t`, `Load4`, diagnostics-only `LARP_RT_COUNTS` atomics)** | **ALL `40.63 → 43.09 fps` (`+2.46 fps` / `+6.1%`), P95 `32.08 → 28.82 ms` (`-3.26 ms`), `0.0% >= 50 ms`**; **`4k–7k` `37.94 → 40.98 fps` (`+3.04 fps` / `+8.0%`, P95 `-4.33 ms`)**; **`7k–10k` `34.93 → 38.64 fps` (`+3.71 fps` / `+10.6%`, `-2.75 ms/f`, `0.0% >= 33.3 ms`)**; **`10k–15k` `34.08 → 36.65 fps` (`+2.57 fps`, P99 `-9.99 ms`)**; `compute 6d7fe7745ab9c6d8` dropped **`0.718 → < 0.127 ms/f` (`> 6×` faster)**. |
| `17f18836` | **Visual/RT/Display Batch 1 (`#716`, `#5522`, `#5507`, `#5193`, `vodka #215`/`#117`/`#154`)** | Fixes stale `16×16` tiles above 1440p, fog/cloud sky squares, water/edge haloing (`LARP_ALIAS_OVERLAP_LIMIT`), fast mouse-turn motion vectors (`0x87_52D4`), RT compaction on damaged vehicles, cross-queue RT ordering, and DLSS-G pillarbox subrect. Verified perf parity: **`43.10 fps`**, **`P95 28.72 ms`**, `0.0% >= 50 ms`. |
| `3f21de67` | **Visual Batch 2 (`#3260`, `#3261`, `#3531`, `#4584`, NVIDIA shadow min/max mip 1-texel offset)** | Fixes mirror makeup dark/glossy face, NVIDIA sun-shadow min/max mip 1-texel offset, water culling & plane-shot idle LDS, and `f16` interpolation modifiers. Verified warm perf parity: **`43.10 fps`**, **`P95 28.28 ms`**, **`P99 30.76 ms`**, `1.0% >= 33.3 ms`, `0.0% >= 50 ms`. |

---

## Tested & Reverted Experiments (Negative Results)

Per our strict A/B discipline, the following experiments were implemented, benchmarked, and reverted because they were neutral or regressed on RTX 4090 / 9950X3D2:

- **True Hardware Async Compute (`LARP_ASYNC_COMPUTE=1`, `exp12`):** Neutral in 4K DLSS-Q (`compute queue 0.00 ms` in `am_thunder_storm` sweep). Reverted.
- **4-thread `mirror_pool` for `PreSubmitPost::TextureDrain` (`exp15`):** Regressed `-0.68 fps` / `+0.97 ms` `prep_ms` due to global `texevents::REGISTRY` mutex contention + CCD0 oversubscription. Reverted.
- **Single-threaded `TextureDrain` inline mirror + sort/dedup (`exp16`):** Regressed `-0.33 fps` / `+0.16 ms` `prep_ms` (`15k+` `+2.71 ms` `prep_ms`) — sorting mostly-unique handles hurt locality and `texevents::REGISTRY` + `CreateShaderResourceView` (~2.0 us/handle) dominated. Reverted.
- **Pooling all title textures in `texheap` (`pooltex-on`):** Regressed (`43.64 fps`, `10.7% >= 33.3 ms`) because persistent RT/DS textures lost committed-RT fast-clear. Reverted (replaced by targeted `LARP_FRESH_TEXTURES=1`).
- **Descriptor-post pre-batch folding + prefix coalescing:** Regressed `-1.88 fps`. Reverted.
- **Cross-list buffer `SYNC_NONE` split-barrier fusion (`125.6 → 62.8/f`), `LARP_OPT_BARRIER_COALESCE`, `LARP_OPT_STAGE_NARROW`, `LARP_OPT_DROP_SPLIT_RELEASE`, adjacent `copy_owned` barrier coalescing:** Neutral on Ada Lovelace. Reverted.
- **`QueuedOp::Present` async present on `larp-submit`:** Regressed `-0.39 fps`. Reverted.
- **`LARP_SWAPCHAIN_BUFFERS=4` (vs 3) & `LARP_HOST_FLOAT=1`:** Neutral in 4K DLSS-Q. Left off / reverted.
