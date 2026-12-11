# Architecture & Fork-Specific Optimizations

`xbox-translator` keeps full compatibility with `gamingwithhomie/larp`'s shader cache, saves, controls, and mods while overhauling the **CPU recording, memory upload, thread placement, and GPU submission pipeline**.

---

## Key Architectural Upgrades

### 1. Thin Multi-Threaded Command Lists + Zero-Copy `HostList` Fusion
- **Thin Recording (`LARP_THIN=1`, `LARP_THIN_THREADS=6`):** Title threads append lightweight opcodes into thread-local chunks (`CHUNK = 1024`, recycled `64 KiB` `UploadSlab`s) instead of blocking on D3D12 command list recording, while dedicated worker threads translate chunks into host `ID3D12GraphicsCommandList`s.
- **Zero-Copy Single-Chunk Fusion (`LARP_HOSTLIST_FUSE=1`, `bb877e8c`):** `88.9%` of gameplay lists are single-chunk and `63.7%` have zero draws. Contiguous single-chunk lists are spliced zero-copy via `OP_FUSED_NEXT` into one `HostList`, eliminating **`61.3%`** of host lists, **`-46.7%`** of intra-submission GPU list transitions, **`-49.0%`** of post-list-start GPU bubbles, and **`100%`** of `gpu_wait_ms` stalls.
- **Lock-Free Reset (`HostList::clear_mut`):** Elides per-field mutexes when recycling exclusively owned `HostList`s and skips empty `Reset + Close` lists.

### 2. ReBAR `GPU_UPLOAD` Fed Graphics Heap (`LARP_HEAP_GPU_UPLOAD=1`)
- Places `Shadow::fed` (`174 MiB`) directly in `D3D12_HEAP_TYPE_GPU_UPLOAD` VRAM (`dc801b9f`), buffering title writes in cached RAM and replaying them at host submission time via **4×-unrolled AVX2 `_mm256_stream_si256` non-temporal streaming stores** (`7bbcd7bd`) with zero-fill elision and `_mm_sfence()`.
- Eliminates **`26.6 MB/frame`** (`62%`) of `COPY` queue traffic, cutting `behind a wait for the copy queue` by **`-71%`** (`0.900 → 0.257 ms/f`) and heavy `15k+`-draw `prep_ms` by **`-3.27 ms`**.

### 3. Folded `PreSubmitBatch` (`bf11bfbd`)
- Coalesces pre-submission graphics copy lists (`LARP_OPT_PRE_BATCH`) and folds non-descriptor, non-readback `PreSubmitBatch` work directly into the main `GRAPHICS.ExecuteCommandLists` call — eliminating an extra kernel submission boundary per batch (`-6.7 ms` heavy P95).

### 4. Background-Preallocated Fresh Zeroed D3D12 Heap Pools
- **`LARP_SHADOW_FRESH_HEAPS` (`85d496a`):** Preallocates `64 MiB` zeroed D3D12 heaps on a background worker (`larp-fresh-heap`), dropping shadow `heap_pass` creation from `24.1 ms` to `36 us` (**670× faster**).
- **`LARP_FRESH_TEXTURES=1` (`a25bf48c`, `9776ed01`):** Places `<= 8 MiB` transient non-RT/DS textures (HUD LUTs, Bink Y planes) in isolated fresh heaps, eliminating `538` slow `CreateCommittedResource3` stalls (up to `76 ms`).
- **`LARP_FRESH_GPU_UPLOAD=1` (`fcd21588`):** Places thin-list `GPU_UPLOAD` scratch chunks in fresh heaps, eliminating 100% of `take_chunk >= 1 ms` worker stalls.

### 5. AVX2 Bounded Snapshot-Diff Uploads (`82e795e7`)
- For `64 KiB..=16 MiB` open-locked `bufobj` rings, compares against a CPU snapshot using AVX2 dirty-run scanning with inline 256-byte coalescing and packs only modified spans into staging (`+1.35 fps` heavy, P99 `< 33.3 ms`).

### 6. Core Isolation & High-Refresh Frame Pacing
- **`LARP_BG_ISOLATE=1` (`fc1a5464`):** Pins background pipeline compilers, DirectStorage I/O, and audio/fresh-heap workers to E-cores / secondary CCD (`16-31` on 9950X3D2), keeping CCD0 / P-cores dedicated to title + frame threads (`0.0% >= 50 ms`, eliminating `140–206 ms` preemption spikes).
- **Triple-Buffered Swapchain (`BUFFERS = 3`, `dc4d2979`) & `> 60 Hz` Frame-Event Clock (`da4bd23c`):** Unlocks `frame_rate = 90 / 120` in `settings.ini` / `LARP_FRAME_RATE` without the console's 16.67 ms `SetFrameIntervalX` sleep cap.

### 7. Optimized RT Replacement Shaders & Visual Fixes
- **PR `#5457` RT Shaders (`8044cbcf`):** `-O3`, `-enable-16bit-types` (`float16_t`), `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` across 397 `TraceRayInline` sites, vectorized `Load4`, and diagnostics-only `LARP_RT_COUNTS` atomics (`+2.46 fps` overall, **`+3.71 fps` / `+10.6%`** on `7k–10k` draw city scenes).
- **Visual/RT/Display Fixes (`17f18836`, `3f21de67`):** Mirror makeup (`#3260`/`#3261`), NVIDIA sun-shadow min/max mip 1-texel offset, stale `16×16` tiles above 1440p (`#716`), fog/cloud sky squares (`#5522`), water/edge haloing (`LARP_ALIAS_OVERLAP_LIMIT`), fast mouse-turn motion vectors (`0x87_52D4`), RT compaction on damaged vehicles, cross-queue RT ordering (`#5507`), water/plane-shot idle LDS (`#3531`), and Streamline DLSS-G pillarbox subrect (`#5193`).

---

## Recommended High-Performance Environment Variables

For **high-core hybrid / dual-CCD CPUs (Ryzen 9 9950X3D2 / 7950X3D, Intel 12th–14th Gen) + ReBAR GPUs (RTX 4090 / 4080 / 5090)**:

```powershell
$env:LARP_BG_ISOLATE          = "1"      # Pin background workers to CCD1 / E-cores
$env:LARP_HEAP_GPU_UPLOAD     = "1"      # ReBAR GPU_UPLOAD fed graphics heap
$env:LARP_THIN_THREADS        = "6"      # Avoid CCD0/P-core oversubscription
$env:LARP_OPT_ASYNC_WORLD_PSOS = "1"     # Async world PSO creation during gameplay
$env:LARP_SCOPED_COPY_BARRIER = "1"      # Scoped buffer copy barriers
$env:LARP_OPT_SLOT_BLOCKS     = "1"      # Per-thread dynamic descriptor slot blocks
$env:LARP_DSTORAGE_IO         = "handles"
$env:LARP_DSTORAGE_WORKERS    = "auto"
$env:LARP_HITCH_MS            = "33.3"   # Log per-frame breakdown for any frame >= 33.3 ms
```

*(Recommended in `settings.ini`: `reflex = off`, `frame_rate = 120`, `upscaler_mode = quality`, and `frame_generation = 2x` if you want 85–120+ fps.)*
