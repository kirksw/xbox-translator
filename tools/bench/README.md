# Deterministic Benchmark Runner (`tools/bench/`)

This directory contains the hands-free deterministic benchmark suite used for every A/B measurement in [`PERFORMANCE.md`](../../PERFORMANCE.md) and [`docs/comparison.md`](../../docs/comparison.md).

## Components

- **`bench-xbox.ps1`** — Standalone PowerShell runner that launches `larp.exe`, configures the deterministic `city_drive` (600-tick ~900 m downtown streaming loop, peaks `20k–26k` draws) or legacy `orbit` sweep, collects per-frame CSVs via `crates/larp-gpu/src/bench.rs` (`LARP_BENCH_OUT`), optionally captures `.tracy` profiles, and prints matched summary tables.
- **`bench-mod/src/larp_bench.cpp` + `CMakeLists.txt`** — ViceHook `.asi` plugin that locks time/weather (`am_thunder_storm` 18:30), zeroes ambient traffic/peds, spawns 36 vehicles + 28 peds, steps the deterministic camera spline, and signals `Local\LarpBenchStart` / `Local\LarpBenchStop`.

## Building `larp_bench.asi`

1. Place the ViceHook SDK headers (`main.h`, `nativecaller.h`, `natives.h`, `types.h`) in `tools/bench/bench-mod/sdk/inc/` and `ViceHook.lib` in `tools/bench/bench-mod/sdk/lib/`.
2. Build with CMake + MSVC:
   ```powershell
   cmake -S tools/bench/bench-mod -B tools/bench/bench-mod/build -A x64
   cmake --build tools/bench/bench-mod/build --config Release
   ```
3. Copy `ViceHook.dll` and `tools/bench/bench-mod/build/Release/larp_bench.asi` into `%LOCALAPPDATA%\larp\mods\`.

## Running a Benchmark

```powershell
# 2 consecutive warm 600-tick heavy city_drive runs (Frame Gen OFF, hitch logging at 33.3 ms)
.\tools\bench\bench-xbox.ps1 -GameExe "C:\Path\To\game_scarlett_master.exe" -Runs 2 -Tag baseline

# Override environment variables for an A/B trial
.\tools\bench\bench-xbox.ps1 -GameExe "C:\Path\To\game_scarlett_master.exe" -Runs 2 -Tag trial -Set @('LARP_CARD_TIMES=1')

# Compare two CSV runs without launching the game
.\tools\bench\bench-xbox.ps1 -Compare @('target\bench-runs\a.csv', 'target\bench-runs\b.csv')
```

See [`docs/benchmarking-methodology.md`](../../docs/benchmarking-methodology.md) for the full Gen 1 → Gen 3 benchmark evolution and A/B rules.
