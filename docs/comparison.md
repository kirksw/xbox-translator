# Fork Comparison: `xbox-translator` vs. Upstream `larp`, `vodka`, and `Darner`

This page compares **`kirksw/xbox-translator`** against the other active Xbox Series translation layers and forks in both **measured performance** and **architectural design**.

---

## 1. Verified 3-Way Head-to-Head Benchmark (4K DLSS Quality & Performance)

Measured on the same machine (**Ryzen 9 9950X3D2 + RTX 4090**, locked 300-frame downtown city sweep at `Anchor=(-472.83, 1237.09, 8.00)`, `am_thunder_storm`, real **DLSS preset M** verified on all 3, Frame Generation **OFF**, Reflex **OFF**, Ray Tracing + distant RT shadows **ON**, warm shader caches):

| Mode | `xbox-translator` (`967bad43`, baseline) | Upstream `gamingwithhomie/larp` (`4f8d3968`) | `Darner` (`35006bc3`, ReBAR ON) | `xbox-translator` Lead |
|---|---:|---:|---:|---|
| **4K DLSS Quality** (`2560x1440 → 4K`) | **44.84 fps** (`44.81 / 44.87`, `0% >= 50 ms`) | 41.98 fps (`42.52 / 41.43`) | 29.69 fps | **`+6.8%` vs upstream `larp`**, **`+51.0%` vs `Darner`** |
| **4K DLSS Performance** (`1920x1088 → 4K`) | **51.70 fps** (`51.82 / 51.58`) | 48.24 fps (`47.38 / 49.10`) | 30.87 fps | **`+7.2%` vs upstream `larp`**, **`+67.5%` vs `Darner`** |

### Progress Since That Shootout (`967bad43 → 3f21de67`)

Since that baseline (`967bad43`), `xbox-translator` has landed **six additional measured wins** on the same 9950X3D2 + RTX 4090 system (see [PERFORMANCE.md](../PERFORMANCE.md) for every A/B table):

- **`bf11bfbd` + `82e795e7` + `dc801b9f` + `dc4d2979` + `da4bd23c` + `bb877e8c`** (City Orbit, 4K DLSS-Q):
  - Heavy (`>= 4k` draws): **`42.67 → 46.8–47.1 fps` (`+10.1%`)**, heavy P95 **`34.7 → 26.57 ms` (`-8.1 ms`)**, `gpu_wait_ms` **`1.20–3.32 ms → 0.00 ms` (`-100%`)**.
  - Steady gameplay (`>= 1k` draws): **`50.6 → 53.4 fps`**, `1k–4k` gameplay **`> 61 fps`**.
- **`7bbcd7bd` + `8044cbcf` + `17f18836` + `3f21de67`** (Heavy 600-tick ~900 m `city_drive` loop, peaks `20k–26k` draws, 4K DLSS-Q):
  - Overall `city_drive`: **`40.63 → 43.10 fps` (`+2.47 fps`)**, P95 **`32.08 → 28.28 ms` (`-3.80 ms`)**, P99 **`33.38 → 30.76 ms`**, **`0.0% >= 50 ms`**.
  - Heavy `4k–7k` draws: **`37.94 → 40.98 fps` (`+3.04 fps` / `+8.0%`)**.
  - Heavy `7k–10k` draws: **`34.93 → 38.64 fps` (`+3.71 fps` / `+10.6%`)**, **`0.0% >= 33.3 ms`**.
  - Ultra-heavy `15k–26k` draws: `prep_ms` **`14.17 → 10.89 ms` (`-3.27 ms`)**, P95 `< 33.3 ms`.

---

## 2. Architecture & Feature Matrix

| Capability | `xbox-translator` (This Fork) | `gamingwithhomie/larp` (Upstream) | `skuza-oss/vodka` | `Darner` |
|---|---|---|---|---|
| **Primary Goal** | Evidence-driven frame-time floor (`<= 33.3 ms`) & max native 4K DLSS-Q + RT throughput | Broad community compatibility (Windows NVIDIA/AMD, Linux/Proton, localization, launcher) | Feature-rich Windows fork (DLSS RR, XeSS 3, Tauri launcher, weather fix) | Original alternative translation layer (UMA/memory focus) |
| **Thin Multi-Threaded Command Lists (`LARP_THIN`)** | **Yes** + **Zero-copy single-chunk `HostList` fusion (`LARP_HOSTLIST_FUSE`, `-61.3%` lists)** + `UploadSlab` + `HostList::clear_mut` | No (direct recording on title threads) | Deferred lists + `coalesce_sends` | Separate architecture |
| **ReBAR `GPU_UPLOAD` Fed Heap (`LARP_HEAP_GPU_UPLOAD`)** | **Yes** (eliminates `26.6 MB/f` / `62%` of `COPY` queue traffic, AVX2 NT streaming flush) | No | No | ReBAR VRAM path |
| **`PreSubmitBatch` Folding into Main `ExecuteCommandLists`** | **Yes** (eliminates separate pre-submit ECL, `-6.7 ms` heavy P95) | No | Partial | N/A |
| **Fresh Zeroed Heap Pools (`LARP_SHADOW_FRESH_HEAPS`, `LARP_FRESH_TEXTURES`, `LARP_FRESH_GPU_UPLOAD`)** | **Yes** (eliminates `CreateCommittedResource` stalls on shadows, HUD LUTs, Bink planes, scratch chunks) | No | No | N/A |
| **AVX2 Snapshot-Diff Uploads (`bufobj`)** | **Yes** (bounded dirty-run packing for open-locked rings) | No | Partial (`bufobj` opts) | N/A |
| **CCD / P-Core Thread Isolation (`LARP_BG_ISOLATE=1`)** | **Yes** (pins background/compiler/I/O workers to E-cores / CCD1; eliminates `140–206 ms` preemption spikes) | No | 6C scheduler pack | No |
| **RT Replacement Shaders (`#5457` `-O3`, `SKIP_PROCEDURAL_PRIMITIVES`, `fp16`, `Load4`)** | **Yes** (`8044cbcf`, `+3.71 fps` on `7k–10k` draws) | **Yes** | **Yes** | Own RT path |
| **Visual & RT Bug Fixes (`#3260`/`#3261` mirror makeup, `#716` >1440p tiles, `#5522` fog slack, `#3531` water/plane LDS, NVIDIA shadow mip offset, water haloing `#1816`, fast-turn motion vectors `#3362`, RT compaction)** | **Yes** (`17f18836` + `3f21de67`) | Most (upstream source) | Most + DLSS RR / XeSS 3 | Own fixes |
| **Strict A/B Revert Policy** | **Yes** — every neutral or regressing experiment is reverted and logged in [`PERFORMANCE.md`](../PERFORMANCE.md) | Selective | Selective (multiple `opt.rs` / async-compute experiments kept) | N/A |
| **Linux / Proton / AMD `amdxc64` Support** | Inherited from upstream `larp`, primarily tuned & benchmarked on Windows + NVIDIA Ada | **First-class** (dedicated AMD & Linux/Proton releases) | Windows-focused | Windows |

---

## 3. Why `xbox-translator` Diverges From Upstream

1. **Pacing & Tail Latency First:** Raw average FPS hides 40–200 ms hitches caused by synchronous D3D12 resource creation, background thread preemption on CCD0/P-cores, and `COPY` queue contention. Our fork systematically eliminated every hitch source using Tracy, ETW, and per-frame `hitch:` telemetry (`LARP_HITCH_MS=33.3`).
2. **Minimal-Submission GPU Front-End:** On RTX 4090 / Ada, small command lists and separate pre-submission `ExecuteCommandLists` create GPU front-end WFI stalls. `LARP_HOSTLIST_FUSE`, `PreSubmitBatch` folding, and `LARP_HEAP_GPU_UPLOAD` collapse both CPU submission overhead and GPU queue waits (`gpu_wait_ms = 0.00 ms`).
3. **No Speculative / Unmeasured Flags:** Several popular community tweaks (hardware async compute on 4K DLSS-Q, barrier coalescing, `LARP_HOST_FLOAT=1`, 4-buffer swapchain, multi-threaded descriptor mirroring) were benchmarked head-to-head on our deterministic harness and **reverted** when they proved neutral or regressed.
