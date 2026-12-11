//! DLSS 5's 3D-Guided Neural Rendering (DLSS-NR) on the upscaled picture:
//! NVIDIA's model (`nvngx_dlssnr.dll`, from RTX Remix 1.6; looked for in the
//! model folder `LARP_DLSS_PATH` beside DLSS's) re-lights and re-shades the
//! frame from its colour, motion vectors and depth. Run where DLSS's
//! evaluation succeeded (`crate::dlss::dispatch`), before the sharpening:
//! the upscaled picture is copied, the copy is the model's colour and the
//! title's output its output, as NIS's pass does (`crate::sharpen`).
//!
//! The feature goes through NGX's core like DLSS. Its parameter names are the
//! model's own (`DLSSNR.*`, as RTX Remix's `rtx_ngx_wrapper.cpp` sets them
//! through NVIDIA's helpers); its feature number is not in the public SDK, so
//! the free numbers after Ray Reconstruction's (14 to 18) are tried at its
//! first making, the one that makes it kept (`LARP_DLSS_NR_FEATURE` names it).
//!
//! Switches: `LARP_DLSS_NR=1` on; `LARP_DLSS_NR_INTENSITY` (1.0),
//! `_STRUCTURE` (0.7), `_TONE` (0.3), `_SKIN` (0.5, characters' structure),
//! `_MODEL` (0 to 2: models A to C), `_PRESET` (`a`, `b`: the network; B the
//! lighter, RTX Remix's), `_AUTOMASK` (1: the model finds characters itself).
//! GeForce RTX 50 only by NVIDIA's word; the FP16 build of the model is for
//! older RTX cards.
//!
//! Ported from `cuddlyblanket/larp-frontier` (`5dff199`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::dlss::{Map, Ngx, Params, succeeded};
use crate::host::HostList;

const FIRST: [u32; 6] = [0; 6];

/// The settings, read once.
struct Settings {
    intensity: f32,
    structure: f32,
    tone: f32,
    skin: f32,
    model: i32,
    preset: u32,
    auto_mask: bool,
    feature: Option<u32>,
}

fn number<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn settings() -> &'static Settings {
    static S: OnceLock<Settings> = OnceLock::new();
    S.get_or_init(|| {
        let preset = match std::env::var("LARP_DLSS_NR_PRESET").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "a" | "1" => 1,
            "" | "b" | "2" | "default" => 2,
            _ => 2,
        };
        Settings {
            intensity: number("LARP_DLSS_NR_INTENSITY", 1.0f32).clamp(0.0, 1.0),
            structure: number("LARP_DLSS_NR_STRUCTURE", 0.7f32).clamp(0.0, 1.0),
            tone: number("LARP_DLSS_NR_TONE", 0.3f32).clamp(0.0, 1.0),
            skin: number("LARP_DLSS_NR_SKIN", 0.5f32).clamp(0.0, 1.0),
            model: number("LARP_DLSS_NR_MODEL", 0i32).clamp(0, 2),
            preset,
            auto_mask: number("LARP_DLSS_NR_AUTOMASK", 1i32) != 0,
            feature: std::env::var("LARP_DLSS_NR_FEATURE").ok().and_then(|v| v.trim().parse().ok()),
        }
    })
}

/// Whether DLSS 5 neural rendering is currently enabled (0 unread, 1 off, 2 on).
static ENABLED: AtomicU32 = AtomicU32::new(0);

fn enabled() -> bool {
    let v = ENABLED.load(Relaxed);
    if v != 0 {
        return v == 2;
    }
    let env_on = std::env::var("LARP_DLSS_NR").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
    let _ = ENABLED.compare_exchange(0, if env_on { 2 } else { 1 }, Relaxed, Relaxed);
    let on = ENABLED.load(Relaxed) == 2;
    if on {
        let s = settings();
        tracing::info!(
            intensity = s.intensity,
            structure = s.structure,
            tone = s.tone,
            skin = s.skin,
            model = s.model,
            preset = if s.preset == 1 { "A" } else { "B" },
            auto_mask = s.auto_mask,
            "DLSS 5 neural rendering: on (LARP_DLSS_NR); made at the first upscaled frame"
        );
    }
    on
}

/// Turns DLSS 5 neural rendering on or off live from the F10 menu or `settings.ini`.
pub fn ask_enabled(on: bool) {
    let prev = ENABLED.swap(if on { 2 } else { 1 }, Relaxed);
    if on && prev != 2 {
        let s = settings();
        tracing::info!(
            intensity = live(0, s.intensity),
            structure = live(1, s.structure),
            tone = live(2, s.tone),
            skin = live(3, s.skin),
            model = live(4, s.model as f32).round() as i32,
            preset = if s.preset == 1 { "A" } else { "B" },
            auto_mask = live(5, if s.auto_mask { 1.0 } else { 0.0 }) >= 0.5,
            "DLSS 5 neural rendering: enabled"
        );
    } else if !on && prev == 2 {
        tracing::info!("DLSS 5 neural rendering: disabled");
    }
}

/// The F10 menu's live values (`ask`), as f32 bits; [`UNSET`]: the start's.
static LIVE: [AtomicU32; 6] = [const { AtomicU32::new(UNSET) }; 6];
const UNSET: u32 = u32::MAX;

/// The F10 menu's DLSS 5 row `field` (0 intensity, 1 structure, 2 tone, 3 characters, 4 look, 5 auto mask):
/// `value` from the next evaluation on, or the start's where `None`.
pub fn ask(field: u8, value: Option<f64>) {
    let Some(slot) = LIVE.get(usize::from(field)) else { return };
    let v = value.map(|v| v as f32).filter(|v| v.is_finite());
    slot.store(v.map_or(UNSET, f32::to_bits), Relaxed);
}

fn live(field: usize, start: f32) -> f32 {
    match LIVE[field].load(Relaxed) {
        UNSET => start,
        bits => f32::from_bits(bits),
    }
}

/// Whether neural rendering is asked for and has not given up.
pub(crate) fn on() -> bool {
    enabled() && GIVEN_UP.get().is_none()
}

/// Whether neural rendering has evaluated at least one frame and is active.
pub(crate) fn active() -> bool {
    on() && RUNS.load(Relaxed) > 0
}

/// Why it stopped for the run.
static GIVEN_UP: OnceLock<String> = OnceLock::new();

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS 5 neural rendering: off for this run: {why}");
    }
}

/// The feature number that made it (0: not found yet).
static FEATURE: AtomicU32 = AtomicU32::new(0);
static RUNS: AtomicU64 = AtomicU64::new(0);

/// A made feature, released when the last list that evaluated it has run.
struct Feature {
    handle: usize,
    params: usize,
    output: [u32; 2],
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core that no list to run still uses.
        unsafe {
            (ngx.release)(self.handle as *mut c_void);
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

static MADE: Mutex<Option<Arc<Feature>>> = Mutex::new(None);
/// The copy of the upscaled picture the model reads.
static COPY: Mutex<Option<ID3D12Resource>> = Mutex::new(None);

/// Whether the core says the feature is there (`DLSSNR.Available`), said once.
fn available(ngx: &Ngx) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.swap(true, Relaxed) {
        return;
    }
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    if !succeeded(unsafe { (ngx.capability)(&mut caps) }) || caps.is_null() {
        return;
    }
    let map = Map { params: caps, layout: ngx.layout };
    tracing::info!(
        available = ?map.get_i32(c"DLSSNR.Available"),
        needs_newer_driver = ?map.get_i32(c"DLSSNR.NeedsUpdatedDriver"),
        init_result = ?map.get_i32(c"DLSSNR.FeatureInitResult"),
        "DLSS 5 neural rendering: what NGX's core says of it"
    );
    // SAFETY: the capability map, ours to destroy.
    unsafe { (ngx.destroy)(caps) };
}

/// Makes the feature for an `output`-sized picture on `list`, trying the
/// feature numbers (module comment).
fn make(ngx: &Ngx, s: &Settings, list: *mut c_void, output: [u32; 2]) -> Option<Feature> {
    available(ngx);
    let found = FEATURE.load(Relaxed);
    let tries: Vec<u32> = match (found, s.feature) {
        (0, Some(f)) => vec![f],
        (0, None) => (14..=18).collect(),
        (f, _) => vec![f],
    };
    let mut last = 0;
    for feature in tries {
        let mut params = std::ptr::null_mut();
        // SAFETY: the export; it writes the map's pointer.
        let result = unsafe { (ngx.allocate)(&mut params) };
        if !succeeded(result) || params.is_null() {
            give_up(format!("no parameter map ({result:#x})"));
            return None;
        }
        let map = Map { params, layout: ngx.layout };
        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", output[0]);
        map.set_u32(c"Height", output[1]);
        map.set_u32(c"DLSSNR.Width", output[0]);
        map.set_u32(c"DLSSNR.Height", output[1]);
        map.set_i32(c"DLSSNR.Hint.Render.Preset", s.preset as i32);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        let mut handle = std::ptr::null_mut();
        // SAFETY: an open host list, a map of the core's and its out pointer.
        let result = unsafe { (ngx.create)(list, feature as i32, params, &mut handle) };
        if succeeded(result) && !handle.is_null() {
            if FEATURE.swap(feature, Relaxed) != feature {
                tracing::info!(feature, output = format_args!("{}x{}", output[0], output[1]), "DLSS 5 neural rendering: made");
            }
            return Some(Feature { handle: handle as usize, params: params as usize, output });
        }
        last = result;
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
    }
    give_up(format!(
        "NGX made no DLSS-NR feature (last result {last:#x}); nvngx_dlssnr.dll is looked for in the model folder \
         (LARP_DLSS_PATH / dlss\\), and the driver must know DLSS 5"
    ));
    None
}

/// The model's copy of the picture, of `desc`'s size and format.
fn copy_for(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let mut slot = COPY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = slot.as_ref() {
        // SAFETY: a live resource.
        let d = unsafe { c.GetDesc() };
        if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
            return Some(c.clone());
        }
    }
    let made_desc = D3D12_RESOURCE_DESC {
        MipLevels: 1,
        Alignment: 0,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..*desc
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture in the common state.
    let result = unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &made_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
    };
    let made = match (result, made) {
        (Ok(()), Some(t)) => t,
        (result, _) => {
            give_up(format!("no copy of the picture ({}x{}: {result:?})", desc.Width, desc.Height));
            return None;
        }
    };
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    *slot = Some(made.clone());
    Some(made)
}

/// What the upscaler's dispatch knows of the frame.
pub(crate) struct Frame {
    pub output: *mut c_void,
    pub depth: *mut c_void,
    pub vectors: *mut c_void,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub reset: bool,
    pub depth_inverted: bool,
}

/// Records the model over `frame.output` into `list`, after DLSS's
/// evaluation; the title's state is set again by its next draw.
pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, ngx: &Ngx, frame: &Frame) {
    if !on() {
        return;
    }
    let s = settings();
    let Some(host) = crate::host::host() else { return };
    // SAFETY: the host texture of the title's output, alive through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&frame.output) }) else { return };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let Some(copy) = copy_for(&host.device, &desc) else { return };
    let raw = list.list.as_raw();
    let size = [desc.Width as u32, desc.Height];
    let feature = {
        let mut slot = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = slot.as_ref().filter(|f| f.output == size) {
            f.clone()
        } else {
            let made = {
                let _held = crate::dlss::lock();
                make(ngx, s, raw, size)
            };
            state.after_foreign(list);
            let Some(made) = made else { return };
            let made = Arc::new(made);
            // The one replaced goes once the lists that named it have run.
            if let Some(old) = slot.replace(made.clone()) {
                list.hold(Box::new(old));
            }
            made
        }
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let [output_there, output_back] = crate::barriers::around(output, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
    let [copy_there, copy_back] = crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let [read_there, read_back] = crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_SHADER_RESOURCE);
    crate::cardzones::own(list, "layer: DLSS 5 neural rendering");
    let l = &list.list;
    // SAFETY: an open list; the output, live, and our copy, which the list keeps.
    unsafe {
        crate::barriers::record_textures(l, &[output_there, copy_there]);
        l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(output), None);
        crate::barriers::record_textures(l, &[output_back, copy_back, read_there]);
    }
    let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
    let result = {
        let _held = crate::dlss::lock();
        map.set_resource(c"DLSSNR.Color", copy.as_raw());
        map.set_resource(c"DLSSNR.Output", frame.output);
        map.set_resource(c"DLSSNR.MVec", frame.vectors);
        map.set_resource(c"DLSSNR.Depth", frame.depth);
        for (keys, [x, y, w, h]) in [
            (
                [c"DLSSNR.ColorSubrectBaseX", c"DLSSNR.ColorSubrectBaseY", c"DLSSNR.ColorSubrectWidth", c"DLSSNR.ColorSubrectHeight"],
                [0, 0, size[0], size[1]],
            ),
            (
                [c"DLSSNR.OutputSubrectBaseX", c"DLSSNR.OutputSubrectBaseY", c"DLSSNR.OutputSubrectWidth", c"DLSSNR.OutputSubrectHeight"],
                [0, 0, size[0], size[1]],
            ),
            (
                [c"DLSSNR.MVecSubrectBaseX", c"DLSSNR.MVecSubrectBaseY", c"DLSSNR.MVecSubrectWidth", c"DLSSNR.MVecSubrectHeight"],
                [0, 0, frame.render[0], frame.render[1]],
            ),
            (
                [c"DLSSNR.DepthSubrectBaseX", c"DLSSNR.DepthSubrectBaseY", c"DLSSNR.DepthSubrectWidth", c"DLSSNR.DepthSubrectHeight"],
                [0, 0, frame.render[0], frame.render[1]],
            ),
        ] {
            map.set_u32(keys[0], x);
            map.set_u32(keys[1], y);
            map.set_u32(keys[2], w);
            map.set_u32(keys[3], h);
        }
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        map.set_f32(c"DLSSNR.MVecScaleX", scale(frame.vectors_scale[0]));
        map.set_f32(c"DLSSNR.MVecScaleY", scale(frame.vectors_scale[1]));
        map.set_f32(c"Jitter.Offset.X", frame.jitter[0]);
        map.set_f32(c"Jitter.Offset.Y", frame.jitter[1]);
        map.set_i32(c"DLSSNR.Reset", i32::from(frame.reset));
        map.set_i32(c"DLSSNR.DepthInverted", i32::from(frame.depth_inverted));
        map.set_i32(c"DLSSNR.Enabled", 1);
        // The F10 menu's values where set (`ask`), else the start's.
        let auto_mask = live(5, if s.auto_mask { 1.0 } else { 0.0 }) >= 0.5;
        map.set_f32(c"DLSSNR.Intensity", live(0, s.intensity).clamp(0.0, 1.0));
        map.set_f32(c"DLSSNR.LocalStructureStrength", live(1, s.structure).clamp(0.0, 1.0));
        map.set_f32(c"DLSSNR.LocalToneStrength", live(2, s.tone).clamp(0.0, 1.0));
        map.set_f32(c"DLSSNR.SkinStructureStrength", if auto_mask { live(3, s.skin).clamp(0.0, 1.0) } else { 0.0 });
        map.set_i32(c"DLSSNR.Style", (live(4, s.model as f32).round() as i32).clamp(0, 2));
        map.set_i32(c"DLSSNR.UseAutoMask", i32::from(auto_mask));
        // SAFETY: an open host list, a live feature and its map.
        unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) }
    };
    crate::barriers::record_textures(l, &[read_back]);
    list.keep(&copy);
    list.hold(Box::new(feature));
    state.after_foreign(list);
    if succeeded(result) {
        let n = RUNS.fetch_add(1, Relaxed);
        if n == 0 {
            tracing::info!(
                output = format_args!("{}x{}", size[0], size[1]),
                upscale = format_args!("{}x{}", frame.upscale[0], frame.upscale[1]),
                render = format_args!("{}x{}", frame.render[0], frame.render[1]),
                "DLSS 5 neural rendering: first frame evaluated"
            );
        }
    } else {
        give_up(format!("an evaluation failed ({result:#x})"));
    }
}

/// For the settings menu and the log.
pub fn status() -> String {
    if !enabled() {
        return String::new();
    }
    match GIVEN_UP.get() {
        Some(why) => format!("DLSS 5 neural rendering is off: {why}."),
        None if RUNS.load(Relaxed) > 0 => "DLSS 5 neural rendering active.".to_owned(),
        None => "DLSS 5 neural rendering waiting for DLSS's first frame.".to_owned(),
    }
}
