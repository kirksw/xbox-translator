# CLI Commands & Environment Variables Reference

---

## 1. CLI Subcommands (`larp.exe`)

| Command | Description |
|---|---|
| `larp.exe run "<game_exe>" --execute [--console series-x\|series-s] [--stream-budget <MB>]` | Runs the title (normally invoked via `series-s.cmd` / `series-x.cmd`). |
| `larp.exe nv-profile` | Shows the current NVIDIA driver shader heap (`0x001ABC0F`) setting for `larp.exe` (no Admin needed). |
| `larp.exe nv-profile --mb 2048` *(or `1024`)* | Creates/updates the `"Larp (shader heap)"` NVIDIA driver profile (run from **Administrator** PowerShell/CMD). |
| `larp.exe nv-profile --remove` | Removes the `"Larp (shader heap)"` NVIDIA profile (requires Administrator). |
| `larp.exe zip-logs` | Bundles `logs/*.log`, `options.ini`, `controls.ini`, `crashes.log`, and `settings.ini` into `Larp\logs\larp-logs-<timestamp>.zip` with your Windows username stripped out. |
| `larp.exe config` | Displays active `LARP_GAME_DIR`, `LARP_CACHE_DIR`, and `LARP_DATA_DIR` paths. |

---

## 2. Environment Variables (`LARP_*`)

Set these in `Larp\bin\launch.ps1` (or in your shell before running `larp.exe run`):

### Input, Mouse & DualSense
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_CONTROLS` | `auto`, `mnk`, `pad` | `auto` | `mnk` forces PC Mouse & Keyboard mode; `pad` disables Raw Input mouse capture; `auto` uses KB+M until a gamepad is used. |
| `LARP_MOUSE_SENS` | float (e.g. `1.0`, `1.5`) | `1.0` | Mouse look sensitivity multiplier (can also be set in `controls.ini`). |
| `LARP_MOUSE_INVERT_Y` | `0`, `1` | `0` | Inverts vertical mouse look when `1`. |
| `LARP_WHEEL_SCROLL_INVERT` | `0`, `1` | `0` | Inverts scroll-wheel weapon/radio cycling direction. |
| `LARP_VEHICLE_AUTO_CENTER` | `0`, `1` | `1` | Set `0` to keep the vehicle camera where you left it (no auto-center; build 1.0.2.1). Also `vehicle_auto_center` in `controls.ini`. |
| `LARP_KEYBOARD_DRIVING` | `0`, `1` | `0` | Set `1` for keyboard driving: at the wheel W / S are gas / brake, Shift / Ctrl lean, right / left mouse buttons are LB / RB (build 1.0.2.1). Also `keyboard_driving` in `controls.ini`. |
| `LARP_PROMPTS` | `auto`, `playstation`, `keys`, `xbox` | `auto` | In-game button icon style, chosen once at start. `auto` = key caps with `LARP_CONTROLS=mnk` or when no controller is connected, PlayStation symbols if a DualSense/DS4 is connected, otherwise Xbox; `keys` = PC keyboard key caps. |
| `LARP_DS_TRIGGERS` | `0`, `1` | `0` (`1` in `launch.ps1`) | Enables DualSense adaptive triggers over USB & Bluetooth. |
| `LARP_DS_TRIGGER_RUMBLE` | `0`, `1` | `0` | Mirrors controller rumble onto DualSense triggers. |
| `LARP_DS_LIGHTBAR` | `RRGGBB` hex or `off` | blue | Custom DualSense LED lightbar color (e.g. `FF0080`) or `off`. |

### Display, HDR, Upscaling & Frame Generation
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_RESOLUTION` | `<WxH>` | title default | Selects the output at startup. On retail build 1.0.2.1, `3440x1440` enables native ultrawide output. `LARP_NATIVE_OUTPUT` and `LARP_NATIVE_SIZE` take precedence, in that order. |
| `LARP_DISPLAY_MODE` | `windowed`, `borderless`, `fullscreen` | `windowed` | Automatically enters Borderless or Exclusive Fullscreen at startup. |
| `LARP_DISPLAY_REFRESH` | `<Hz>` (`24..500`) | desktop | Target refresh rate when `LARP_DISPLAY_MODE=fullscreen`. |
| `LARP_DARK_TITLE` | `auto`, `1`, `0` | `auto` | Applies Windows 10/11 dark title bar (`auto` follows system theme). |
| `LARP_SKIP_INTRO` | `0`, `1` | `0` | Skips the intro movie at start (the 3840x2160, 450-frame first movie), straight to the menu. No later movie is skipped. |
| `LARP_SKIP_BINK` | `0`, `1`, `all` | `0` | Skips Bink movies: `1` those that play once (logos, intros), `all` the looping ones too (menu backgrounds, which then stay dark). Movies looked up by `GetProcAddress` are not wrapped. |
| `LARP_EXPOSURE` | `-2.0` .. `+2.0` | `0.0` | Live brightness offset in EV (also adjustable live in the `F10` menu). The `F10` menu's choices step by `0.25` between `-1.0` and `+1.0` and by `0.5` beyond; the variable takes any value in range, e.g. `0.1`. |
| `LARP_HDR` | `0`, `1` | `0` | Enables native HDR10 (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`) when Windows HDR is on. |
| `LARP_HDR_MAX_NITS` | `200..10000` | EDID | Overrides display peak luminance reported to the title in HDR10 mode. |
| `LARP_HDR_PAPER_WHITE` | `80..500` | `150` | SDR HUD / UI brightness in nits when `LARP_HDR=1`. |
| `LARP_MFG_UNLOCKER` | `0`, `1` | `0` | Loads `winmm.dll` from `mfg\` before D3D12/NGX init to unlock DLSS Frame Gen on RTX 30-series GPUs. |
| `LARP_MFG_UNLOCKER_DLL` | `<path>` | unset | Explicit path to MFGUnlocker `winmm.dll`. |
| `LARP_CVV` | `0`, `1`, `off`, `on` | `0` (`off`) | Opt-in NVIDIA NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50; also toggleable in `F10` -> `nvapi_cvv`, applies on next start). |
| `LARP_FG_HUDLESS` | `0`, `off`, `false`, `no` to disable | on | Frame generation excludes the title's interface (DLSS-G `HUDLess` / FSR `HUDLessColor`) by capturing the frame before the UI composite. Set to `0` only if that capture misbehaves; frame generation then works as before it existed. |
| `LARP_FG_PACE_MADE` | `0` to disable | on | Frame generation paces the shown frames from when the GPU has made the first generated one, not from the title's present. Before, the generated frame reached the screen a generation's GPU time late while the title's own frame kept its slot, so the gaps alternated short and long (judder at an even frame count). `0` restores the old timing. |
| `LARP_FG_BACKEND` | `ngx`, `streamline` | `ngx` | Backend of DLSS frame generation. `ngx` is larp's own path (Windows and Wine alike). `streamline` is opt-in: NVIDIA Streamline (`sl.interposer.dll` + `sl.dlss_g`/`sl.reflex`/`sl.pcl`/`sl.common`, `nvngx_dlssg.dll`) is loaded before the device, the direct queue and swap chain are made through its proxies, and DLSS-G generates and paces frames at each present; Reflex then goes through Streamline. Without it, nothing of Streamline is loaded. Anything missing: a warning and the plain present. |
| `LARP_STREAMLINE_DIR` | `<path>` | first holding `sl.interposer.dll` of `<exe>\streamline`, `<exe>\dlss`, `LARP_DLSS_PATH` | Streamline's folder (`LARP_FG_BACKEND=streamline` only). |
| `LARP_STREAMLINE_VERIFY` | `0` to skip | on | Authenticode signature check of `sl.interposer.dll` before it is loaded (`LARP_FG_BACKEND=streamline` only). |
| `LARP_STREAMLINE_LOG` | `<folder>` | unset | Streamline's own verbose log in that folder (`LARP_FG_BACKEND=streamline` only). |
| `LARP_SL_BUFFERS` | `2..8` | `4` | Back buffers of the swap chain while Streamline owns it (`LARP_FG_BACKEND=streamline` only). |
| `LARP_SLFG_NO_CAMERA` | `0`, `1` (or `on`/`true`/`yes`, `off`/`false`/`no`, case-insensitive; read once on first use) | `0` | Streamline backend only. When enabled, gives DLSS-G identity clip-to-clip transforms and a camera at the origin instead of the title's camera, as v1.2.5 to v1.3.0-rc.1 did (#590). For comparing only: with it, a driven car's bumper and wheels can flicker in generated frames (#3838). The log's `Streamline: the first frame with depth and motion vectors tagged` line says `camera=true` when the title's camera is used. |
| `LARP_DLSS_PRESET` | `A`..`O` (or `0`..`15`; `0` is NGX's default) | `M` | The DLSS model preset asked of NGX (its render-preset hint), e.g. `K`, `L` or `M` for the transformer models (with a recent `nvngx_dlss.dll`). NVIDIA's SDK header marks `A`..`I`, `N` and `O` as removed, deprecated or reverting to the DLL's default, so `J`..`M` are the useful ones. Applies to every quality mode (DLAA to Ultra Performance). Read once at startup, so a change needs a restart. Unset or blank asks `M`; any other value (an unknown letter, a negative number, a number above `15`) also asks `M`, with one warning in the log naming the value. |
| `LARP_DITTOSR_PATH` | `<folder>` | `dittosr\` beside `larp.exe` | Folder holding DittoSR's `amd_fidelityfx_dx12.dll` (and its `dittosr.ini`): the upscaler `dittosr` and the frame generator `ditto` in the `F10` menu. DittoSR's frame generation is given the frame without the interface and the interface is put back over its frames unmoved (off with `LARP_FG_HUDLESS=0`). |
| `LARP_MOUSE_CAMERA` | `direct`, `1`, `native` / `stick`, `0`, `off` | `direct` (when MnK is on) | Direct 1:1 mouse camera (no stick deadzone/smoothing, automatic fallback in menus/wheels/non-1.0.2.1 builds), ported from Darner. Set to `stick` or `0` to restore right-stick mouse emulation; `LARP_MOUSE_CAMERA_SENS` sets radians per mouse count (default `0.0015`). |
| `LARP_WALK_KEY` | key name(s), e.g. `G` | unset (no walk key) | Hold to walk: the left stick is shortened to `LARP_WALK_SCALE`. `walk` in `controls.ini` wins. |
| `LARP_WALK_SCALE` | `0.1`-`0.95` | `0.4` | Left-stick length while the walk key is held (`walk_scale` in `controls.ini`). |
| `LARP_LMB_MELEE` | `0`, `1` | `0` | On foot and unarmed, LMB also presses X (melee); never with a weapon. Needs build 1.0.2.1 (`lmb_melee`). |
| `LARP_ADS_SENS` | `0.1`-`2.0` | `1.0` | Look sensitivity multiplier while aiming a weapon on foot, stick and direct camera (`ads_sensitivity`). Needs build 1.0.2.1. |
| `LARP_MAP_MOUSE` | `0` to disable, `wheel` for the wheel only | on (mouse & keyboard) | Mouse on the world map: click = waypoint, drag = pan, wheel = zoom, right click = back. `wheel`: the mouse stays captured on the map (no cursor; moving it does nothing there), the map is moved with the keys, each wheel notch zooms as a trigger press does, and the buttons keep their usual pad buttons (LMB / RMB are the triggers, which zoom too). |
| `LARP_MENU_MOUSE` | `0`, `off`, `false`, `no` to disable | on (mouse & keyboard) | Native UI menu mouse hover-to-select & click (ported from Darner, build 1.0.2.1): releases cursor on pause/shop/frontend menus, hovers widgets/lists directly, LMB = A, RMB = B, wheel = D-Pad Up/Down. |
| `LARP_FIRST_PERSON` | `0`, `1` | `0` | The title's own first-person view (also the `F10` `first_person` row and `F7` in game). Game build 1.0.2.1 only. |

### Audio
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_DSP_REVERB` | `0`, `1` | `1` | Set `0` to bypass the CPU convolution reverb. Convolution streams pass their dry input through with the DSP command's gain ramp; useful for comparing audio stutter, but changes the sound. |

### Mods, AMD Workarounds, Performance & Diagnostics
| Variable | Values | Default | Description |
|---|---|---|---|
| `LARP_NO_MODS` | `0`, `1` | `0` | Skips loading `.dll`/`.asi` files from `mods\` when `1`. |
| `LARP_HOST_NAME` | `<file name>` (e.g. `host.exe`) | unset | From the start of `run --execute` until the mods are loaded (a `winmm.dll` proxy beside `larp.exe`, MFG Unlocker, `mods\`; a library loaded early, such as NVIDIA's, can pull the proxy in on its own), the process' main module goes by this file name, in the same folder, for mods that only start in a host program they know (`GetModuleFileNameW(NULL)` in their `DllMain`). Put back right after, so larp's own path is unchanged. `winmm.dll` is delay-loaded, so a proxy beside `larp.exe` is loaded by full path at that point instead of at process start; the log and the run summary name the `winmm.dll` in use. |
| `LARP_AGILITY` | `0` | unset (Agility SDK 1.620 from `bin\D3D12\`) | `0` runs on Windows' own D3D12 runtime instead of the bundled Agility SDK; buffer views then fall back to by-element. Without a `bin\D3D12\D3D12Core.dll`, or with one of another version, larp also asks Windows for that runtime or version. For bisecting `0x887A0005`. |
| `LARP_TRAINER` | `0`, `1` | `0` | Maps Z-ROX shared controller-hold page at `0x5A52_4F58_0000`. |
| `LARP_AMD_GLASS_PREPASS` | `0`, `1` | `0` | Keeps breakable-glass shader `cad3ecfdcdcf2a7d` on AMD GPUs when `1` (skipped by default on AMD to prevent `amdxc64` crash). |
| `LARP_LEAVE_OUT` | `<hash1>,<hash2>` | unset | Comma-separated 16-hex-char shader hashes whose pipelines should be skipped. |
| `LARP_PRELOAD_THREADS` | `low`, `medium`, `high`, `max`, `<1..32>` | `high` (75%) | Worker thread count for background shader/pipeline compilation. |
| `LARP_PRELOAD` | `0`, `1` | `0` | Pipeline preload run: makes the pipelines earlier runs listed, saves the list and blobs, then exits before any input, so the next start's menu hold is short. `LARP_PRELOAD_FLUSH_S` (default `10`) is the wait for the blob writer before exiting. |
| `LARP_WORKER_STACK_MB` | `0`, `<1..1024>` | `64` under Wine, Rust default elsewhere | Stack size of the pipeline worker threads. Under Wine, vkd3d-proton's DXIL to SPIR-V translation can recurse past the 2 MiB default. Reserved, not committed. `0` = Rust default (2 MiB). |
| `LARP_GUARD_HOT` | `<ms>`, `0` | `20` under Wine, `0` elsewhere | A guarded memory block the title writes again within this time of its guarding stays unguarded that long and is re-copied at each refresh instead. Fewer write faults and protection changes, which are far more costly under Wine. `0` = off. |
| `LARP_WINE_NO_SPARSE` | `0`, `1` | `1` under Wine, `0` elsewhere | No reserved (tiled) buffers: ray tracing structure memory, the positions pool and streamed geometry buffers are made whole. Works around an NVIDIA driver GPU VA mapping failure under Proton + vkd3d-proton (`intermapRegisterDmaMapping: Failed to insert new mapping node`) that took the whole PC down. `0` = keep reserved buffers. |
| `LARP_WARM_MANIFEST` | `0`, `off`, `false`, `no` to disable; `verify` to check; unset/blank/`1`/`on`/`true`/`yes` (or unknown, with a warning) = on | on | Keeps `warm-manifest-v1.bin` beside the compiled pipelines (`pipelines\blobs-*\`): for each unasked graphics/mesh warmup pipeline compiled in an earlier run of the same build, the name of its file there, so the next start skips it when its file is already on disk without translating its shaders first (compute pipelines stay resident and are never skipped). Only used with compiled pipelines kept on disk (`LARP_PIPELINE_BLOBS=1` and a folder for them). Another larp build, driver, D3D12 runtime, replacement shaders, translation setting, or any other `LARP_`/`VKD3D_` setting except runtime-only ones (`LARP_LOG`, `LARP_PRELOAD*`, `LARP_KEEP_*`, `LARP_QUAD_PREWARM`, `LARP_TRACY_FINE`, `LARP_TRACY_WAIT`, ...) starts a new manifest by itself. `verify` translates each such pipeline anyway, warns of any entry naming a different file, and replaces it. |
| `LARP_PIPELINE_BLOBS_MEMORY_MB` | `<MiB>`, `0` to disable | `1024` | Cap on the compiled pipelines kept in memory for the current run when there is no folder for them on disk (the native adapter or driver identity is unavailable); the oldest are dropped first and compiled again if asked for. `0` keeps none. Has no effect while they are kept on disk. |
| `LARP_PIPELINE_WAIT_MS` | `<ms>` (e.g. `8`) | `0` (off) | Opt-in per-frame wait budget (ms) for non-lasting graphics pipelines to eliminate shader-compilation hitches while driving. |
| `LARP_LANGUAGE` | `auto`, `en`, `de`, `fr`, `es`, `pl`, `pt-BR`, `tr`, `zh-CN`, `zh-TW` | `auto` (OS UI) | UI/overlay/CLI language (also switchable live in the `F10` menu or via `--lang`). |
| `LARP_DSTORAGE_WORKERS` | `auto`, `<1..64>` | logical cores | Worker thread count for DirectStorage decompression. `auto`: a quarter of the logical cores, 2 to 8 (fewer workers contending with the frame's threads where they share one cache). |
| `LARP_DSTORAGE_PRIORITY` | `-2..2` | `0` (normal) | Thread priority of the DirectStorage workers (Win32 `THREAD_PRIORITY`: `-2` lowest of the range, `0` normal, `2` highest). |
| `LARP_DSTORAGE_BUFFERS` | `0` | on | Each DirectStorage worker keeps up to three read buffers (32 MiB at most each) between requests instead of allocating a zeroed one each time. `0` = allocate each time. |
| `LARP_DSTORAGE_BUFFER_BUDGET` | `<MiB>`, `0` | `256` | The most all DirectStorage workers keep in such buffers together. `0` = no bound. |
| `LARP_DSTORAGE_IO` | `auto`, `one`, `handles`, `overlapped`, `direct` | `auto` | How the DirectStorage workers read the title's archives. `auto` (default): uses `handles` on drives known not to incur a seek penalty (NVMe/SSD) and `one` on drives that seek or cannot be queried. `one`: explicit override forcing every worker through the title's own handle, whose reads the host does one after the other. `handles`: a handle for each worker, so their reads go side by side. `overlapped`: one handle opened for overlapped reads. `direct`: compressed sources read past the Windows file cache, straight into aligned buffers (no copy), on a handle for each worker; such reads are never served from memory, so a second start reads the archives from the disk again. All but `one` ask the host not to read ahead of the request. |
| `LARP_DSTORAGE_STAGING_MB` | `<16..512>` | `32` | DirectStorage staging buffer size in MiB for fast NVMe drives. |
| `LARP_STACKS_AT_KILL` | `0`, `1` | `0` | `1` prints every thread's stack when the title's 30 s watchdog kills the run (write to address 0, `+0x23cf683`), to name what the frame loop was stuck in. |
| `LARP_TITLE_WATCHDOG` | `0` | unset (left alone) | `0` tells the title's 30 s watchdog to quit (1.0.2.1 only), so a long stall is not ended as a crash at `+0x23cf683`. A real hang then stays a hang. |
| `LARP_NO_ADVISOR` | `0`, `1` | `0` | Silences startup NVIDIA shader heap and XMP/EXPO RAM speed warnings. |
| `LARP_D3D12_DEBUG` | `0`, `1` | `0` | Enables the Windows D3D12 debug layer (requires Graphics Tools optional feature). |
| `LARP_D3D12_DRED` | set / unset | unset | Device-removed data: on a device removal the log names the command each list stopped at and the faulting GPU address. Small CPU cost. |
| `LARP_BYTE_VIEWS` | `0` | unset (on where supported) | `0` makes every buffer view by element instead of `ID3D12Device15::TryCreateShaderResourceView` byte-offset views. For bisecting `0x887A0005`. |
| `LARP_SHADER_REPLACE` | `<folder>`, `0` | `bin\shader-replace` | Folder of replacement shaders; `0` runs every shader as translated (no folder needed). For bisecting `0x887A0005`. |
| `LARP_DXC_JOBS` | `<1..16>` | `min(cores, 4)` | Build-time worker cap for parallel `dxc` replacement shader compilation in `apps/larp/build.rs`. Every source goes through the pool, largest first; each `dxc` peaks near 260 MB, so the default stays near 1 GB. |
| `LARP_NVIDIA_SHADOW_REPLACE` | `auto`, `1`/`o3`, `od`, `0` | `auto` | Controls `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) on Windows NVIDIA. `auto` uses `-O3` on Ada/Ampere/Turing (`#1201`) and selects the `nvidia-od` `-Od` sidecar on Blackwell `616.00..620.99` to avoid `ptxas` OOM (`#249`/`#1215`); `1`/`o3` forces `-O3`, `od` forces `-Od`, `0` skips the replacement. |
| `LARP_HOST_FLOAT` | `0`/`off`/`false`/`no`, `1`/`on`/`true`/`yes`, bitmask `2..7` (takes effect on restart) | `0` (off) | Opt-in NVIDIA-only float lowering fast-paths, read once per process (`1`/`on`/`true`/`yes` enables `0b111`; `2..7` selects a bitmask where bit `0` = native DXIL `FMax`/`FMin` without explicit `-0.0`/`+0.0` signed-zero ordering repair, bit `1` = `legacy_mul` normal non-zero constant shortcut, bit `2` = `med3` clamp for two non-NaN constants; unrecognized or out-of-range values fall back to `0`). Effective lowering is gated strictly to DXGI `VendorId == 0x10de` at runtime (no-op on AMD/Intel). Both the raw env value (via `SWITCHES`) and `host_float_bits()` enter `shader_cache::build()`, so unset vs `0` vs `1` use distinct cache keys even on non-NVIDIA GPUs. |
| `LARP_HOST_NVIDIA` | `1`/`on`/`true`/`yes`, `0`/unset | unset (`false`) | Manual CLI-only override for offline `larp translate` (e.g. testing `LARP_HOST_MAX_WAVE=32` with `LARP_HOST_FLOAT=1` without a live GPU). Not a runtime GPU-detection substitute; `larp-gpu` always checks DXGI `VendorId == 0x10de`. |
| `LARP_FAST_HEAP_TABLES` | `0`/`off` to disable (takes effect on restart) | on | Fast-path `(list.id(), heaps)` cache check in `draw::State::heap_buffers` and `view_shifts`. |
| `LARP_OPT_COPY_BATCH` | `0`/`off` to disable (takes effect on restart) | on | Unifies disjoint `pieces_send` + `small_send` + `heapfeed` copies into one `copy_send`, sorts/coalesces contiguous copies, and orders overlapping runs on one `ID3D12GraphicsCommandList7` with a `COPY_DEST` global enhanced barrier. |
| `LARP_OPT_VIEW_MIRROR` | `0`/`off` to disable (takes effect on restart) | on | Skips redundant `null_for` D3D12 calls via per-slot `null_kind`, shadows `strides` to avoid no-op WC GPU memory flushes, and uses a lock-free `is_buffer` bitset in `HostHeap::note_buffer` (on top of 64-stripe `HostHeap::made`). |
| `LARP_OPT_LIST_REUSE` | `0`/`off` to disable (takes effect on restart) | on | Skips redundant `HostList::clear()` in `HostList::reset()` on already-released lists, guards empty `own_back()`, and batches `SPARE_STATES`/`IDLE` locks in `list::recycle()`. |
| `LARP_OPT_RELEASE_HELD` | `0`/`off` to disable (takes effect on restart) | on | Skips contending on `RELEASING` during speculative `queue::release_held` calls (`try_lock` + `RECHECK` handoff), and drops completed release-only COM uploads/shadows on a bounded low-priority `larp-reaper` thread. |
| `LARP_OPT_ASYNC_COPY` | `0`/`off` to disable (takes effect on restart) | on | Offloads copy-queue recording/submission to a dedicated `larp-copy` worker thread, uses `O(N log N)` `copy_runs`, and coalesces contiguous upload ranges. |
| `LARP_OPT_FAST_BIND` | `0`/`off` to disable (takes effect on restart) | on | Adds dirty-root fast binding, `stage_lists` last-view caching, per-list PSO dedup, and `HeapSpans` snapshot materialization in `draw::State` / `Host::submit`. |
| `LARP_OPT_ASYNC_RESET` | `0`/`off` to disable (takes effect on restart) | on | Offloads allocator resets and deferred COM drops to background workers and uses `VecDeque` for held queue entries. |
| `LARP_OPT_TEX_POOL` | `0`/`off` to disable (takes effect on restart) | on | Pools 32 MiB `texevents` upload arenas, paces large reaper batches, drops `shadow::loose` outside locks, and expands `HostHeap::made` to 256 stripes. |
| `LARP_OPT_ASYNC_WORLD_PSOS` | `1`/`on` to enable (opt-in, takes effect on restart) | off | Compiles newly-seen non-lasting graphics PSOs asynchronously on background workers once steady 3D world rendering is active (>= 120 consecutive frames with >= 500 draws). **Tradeoff:** eliminates 90–125 ms streaming compile hitches at the cost of repeated draw omission across multiple frames (momentary geometry/decal/prop pop-in, for a CPU-dependent duration) until background compilation finishes; unlike `LARP_PIPELINE_WAIT_MS`, this is not capped to a single frame. Lasting, compute, lighting, hair, and LUT pipelines still wait synchronously. |
| `LARP_BG_ISOLATE` | `1`/`on`/`true`/`yes` to enable; `0`/`off`/`false`/`no`/empty to disable (case-insensitive, trimmed; unrecognized values warn and default to `off`; read once at startup, takes effect on restart) | `0` (`off`, opt-in) | Pins background worker threads (`dstorage`, `dstorage store`, `larp-textures`, `larp-pipelines-*`, `larp-watchdog-feed`, `larp-pipelines-listed`, `larp-pipelines-progress`, `larp-pipeline-blobs`, `larp-fresh-heap`, `larp-reaper`, `larp-land` when `LARP_OPT_ASYNC_RESET=1`, `larp-alloc-reset`, `larp-stall`, `larp XAPU`, `larp DSP`) to non-gameplay cores (`allowed & !better`, e.g. E-cores on Intel hybrid CPUs or secondary CCD on AMD dual-CCD CPUs like Ryzen 9 9950X3D2) while keeping thread priorities unchanged and leaving title and frame-critical threads on `better`. Automatic no-op on uniform CPUs, `LARP_CORES=free`/`title`, or restricted process masks where `allowed & !better == 0`. When `0`/unset, `larp-textures` keeps its baseline `better`-core placement and other background workers remain free across the process mask. |
| `LARP_OPT_FAST_STAND` | `0`/`off` to disable (takes effect on restart) | on | Uses `TableScratch` bump allocation, in-place `memcmp` table diffing, single-read transient table decode, and `Memo::find_ref` in `draw::State::stand`. |
| `LARP_OPT_FAST_VIEWS` | `0`/`off` to disable (takes effect on restart) | on | Uses a lock-free `note_buffer` dirty bitmap, `mirror_written` single-read view mirroring, and `ExecuteIndirect` / descriptor copy fast paths. |
