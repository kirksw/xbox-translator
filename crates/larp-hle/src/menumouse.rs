//! Native UI menu mouse hover-to-select & click (`LARP_MENU_MOUSE`, on by
//! default when MnK is enabled; `0` disables it), for build 1.0.2.1 (RVAs from
//! preferred base `0x140000000`).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, git.gtahub.st/trustno1/Darner): hooks `UI_SCREENS_LOOP`
//! (`0x1422bf310`) to hit-test active `fwuiFocusController` / `fwuiFocusManager`
//! widgets and dynamic lists under the OS cursor, updating the title's live
//! UI focus target directly so pause/shop/frontend menus support hovering,
//! clicking (LMB = A, RMB = B), and wheel scrolling (D-Pad Up/Down).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};
use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use crate::modules::gameinput::mouse;

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";
const PREFERRED: usize = 0x1_4000_0000;

// UI / Frontend / Pause / HUD globals (v1.0.2.1, base `0x140000000`).
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const EXTRA_PAUSE: usize = 0x0745_3ed0;
const UI_MODAL_MGR: usize = 0x09e2_4df8;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select")
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

// UI focus & hover hit-test RVAs & prologues (v1.0.2.1, base `0x140000000`).
const UI_SCREENS_LOOP: usize = 0x022b_f310;
const UI_SCREENS_LOOP_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
const FWUI_GET_BOUNDS: usize = 0x0108_abf0;
const FWUI_GET_BOUNDS_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48];
const FWUI_IS_FOCUSABLE_1: usize = 0x0232_f250;
const FWUI_IS_FOCUSABLE_1_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d];
const FWUI_IS_FOCUSABLE_2: usize = 0x02a2_95f0;
const FWUI_IS_FOCUSABLE_2_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d];
const FWUI_DYN_LIST_WIDGET: usize = 0x008e_84e0;
const FWUI_DYN_LIST_WIDGET_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d];
const FWUI_LIST_ITEM_ID0: usize = 0x02a2_bc50;
const FWUI_LIST_ITEM_ID0_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6];
const FWUI_CTRL_PROCESS_FOCUS: usize = 0x0232_e580;
const FWUI_CTRL_PROCESS_FOCUS_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57];
const FWUI_CTRL_SET_TARGET: usize = 0x0232_f300;
const FWUI_CTRL_SET_TARGET_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const FWUI_MGR_PROCESS_FOCUS: usize = 0x02a2_8670;
const FWUI_MGR_PROCESS_FOCUS_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const FWUI_MGR_SET_TARGET: usize = 0x02a2_8820;
const FWUI_MGR_SET_TARGET_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57];

const HALF_F32_BITS: u32 = 0.5_f32.to_bits();
const CLICK_PULSE: Duration = Duration::from_millis(70);
const WHEEL_PULSE: Duration = Duration::from_millis(45);
const WHEEL_GAP: Duration = Duration::from_millis(30);
const WHEEL_DELTA: i32 = 120;
const WHEEL_QUEUE_MAX: usize = 8;

static BASE: AtomicUsize = AtomicUsize::new(0);
static CURSOR_NX_BITS: AtomicU32 = AtomicU32::new(HALF_F32_BITS);
static CURSOR_NY_BITS: AtomicU32 = AtomicU32::new(HALF_F32_BITS);
static MENU_HOVER_SEQ: AtomicU64 = AtomicU64::new(0);
static MENU_HOVER_CONSUMED_SEQ: AtomicU64 = AtomicU64::new(0);
/// Published on the title's UI thread (`ui_screens_before`) where `UI_HUD_MGR`
/// and `UI_MODAL_MGR` are known to be live, so input/WndProc threads never
/// dereference HUD/modal heap pointers concurrently with a title rebuild.
static HUD_MENU_ACTIVE: AtomicBool = AtomicBool::new(false);
static HUD_MENU_TICK_US: AtomicU64 = AtomicU64::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);
const HUD_MENU_STALE_US: u64 = 250_000;

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

static WANTED: LazyLock<bool> = LazyLock::new(|| {
    mouse::mnk_enabled() && menu_mouse_enabled_from(std::env::var("LARP_MENU_MOUSE").ok().as_deref())
});

fn menu_mouse_enabled_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers (`e_lfanew` at 0x3c, `SizeOfImage` at +0x50).
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the native UI menu mouse hook is active.
pub fn active() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Button pulses produced by menu mouse clicks and wheel notches.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct MenuPad {
    pub a: bool,
    pub b: bool,
    pub up: bool,
    pub down: bool,
}

#[derive(Default)]
struct MenuUi {
    last_client_xy: Option<(i32, i32)>,
    a_until: Option<Instant>,
    b_until: Option<Instant>,
    wheel_rest: i32,
    wheel_queue: std::collections::VecDeque<bool>, // true = up, false = down
    wheel_active: Option<(bool, Instant)>,
    wheel_free_at: Option<Instant>,
}

static UI: LazyLock<Mutex<MenuUi>> = LazyLock::new(|| Mutex::new(MenuUi::default()));

impl MenuUi {
    fn clear(&mut self) {
        self.last_client_xy = None;
        self.a_until = None;
        self.b_until = None;
        self.wheel_rest = 0;
        self.wheel_queue.clear();
        self.wheel_active = None;
        self.wheel_free_at = None;
    }

    fn note_scroll(&mut self, delta: i32) {
        if delta != 0 && self.wheel_rest != 0 && (delta < 0) != (self.wheel_rest < 0) {
            self.wheel_rest = 0;
        }
        self.wheel_rest = self.wheel_rest.saturating_add(delta);
        while self.wheel_rest >= WHEEL_DELTA {
            self.wheel_rest -= WHEEL_DELTA;
            if self.wheel_queue.len() < WHEEL_QUEUE_MAX {
                self.wheel_queue.push_back(true);
            }
        }
        while self.wheel_rest <= -WHEEL_DELTA {
            self.wheel_rest += WHEEL_DELTA;
            if self.wheel_queue.len() < WHEEL_QUEUE_MAX {
                self.wheel_queue.push_back(false);
            }
        }
    }

    fn sample(&mut self, now: Instant) -> MenuPad {
        let a = self.a_until.is_some_and(|t| now < t);
        if !a {
            self.a_until = None;
        }
        let b = self.b_until.is_some_and(|t| now < t);
        if !b {
            self.b_until = None;
        }

        if let Some((_, until)) = self.wheel_active
            && now >= until
        {
            self.wheel_active = None;
            self.wheel_free_at = Some(now + WHEEL_GAP);
        }
        if self.wheel_active.is_none()
            && self.wheel_free_at.is_none_or(|t| now >= t)
            && let Some(dir_up) = self.wheel_queue.pop_front()
        {
            self.wheel_active = Some((dir_up, now + WHEEL_PULSE));
            self.wheel_free_at = None;
        }
        let (up, down) = match self.wheel_active {
            Some((true, _)) => (true, false),
            Some((false, _)) => (false, true),
            None => (false, false),
        };
        MenuPad { a, b, up, down }
    }
}

fn client_norm(hwnd: HWND, x: i32, y: i32) -> Option<[f32; 2]> {
    let mut rect = RECT::default();
    // SAFETY: a plain query on a live window.
    if unsafe { wm::GetClientRect(hwnd, &mut rect) } == 0 {
        return None;
    }
    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
    (w > 0 && h > 0).then(|| {
        [
            (x as f32 / w as f32).clamp(0.0, 1.0),
            (y as f32 / h as f32).clamp(0.0, 1.0),
        ]
    })
}

fn update_cursor(hwnd: HWND, x: i32, y: i32, force_hover: bool) {
    let Some([nx, ny]) = client_norm(hwnd, x, y) else {
        return;
    };
    CURSOR_NX_BITS.store(nx.to_bits(), Ordering::Relaxed);
    CURSOR_NY_BITS.store(ny.to_bits(), Ordering::Relaxed);
    let mut ui = lock(&UI);
    if force_hover || ui.last_client_xy != Some((x, y)) {
        ui.last_client_xy = Some((x, y));
        MENU_HOVER_SEQ.fetch_add(1, Ordering::Release);
    }
}

fn take_menu_hover_cursor_if_moved() -> Option<[f32; 2]> {
    let seq = MENU_HOVER_SEQ.load(Ordering::Acquire);
    let consumed = MENU_HOVER_CONSUMED_SEQ.load(Ordering::Relaxed);
    if seq == consumed {
        return None;
    }
    MENU_HOVER_CONSUMED_SEQ.store(seq, Ordering::Release);
    Some([
        f32::from_bits(CURSOR_NX_BITS.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_NY_BITS.load(Ordering::Relaxed)),
    ])
}

/// Handles a window mouse message while a native title menu is open.
pub(crate) fn on_message(hwnd: HWND, message: u32, wparam: usize, lparam: isize) {
    match message {
        wm::WM_MOUSEMOVE => {
            let x = (lparam as u32 & 0xFFFF) as i16 as i32;
            let y = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
            update_cursor(hwnd, x, y, false);
        }
        wm::WM_LBUTTONDOWN => {
            let x = (lparam as u32 & 0xFFFF) as i16 as i32;
            let y = ((lparam as u32 >> 16) & 0xFFFF) as i16 as i32;
            update_cursor(hwnd, x, y, true);
            lock(&UI).a_until = Some(Instant::now() + CLICK_PULSE);
        }
        wm::WM_RBUTTONDOWN => {
            lock(&UI).b_until = Some(Instant::now() + CLICK_PULSE);
        }
        wm::WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) as u16) as i16 as i32;
            lock(&UI).note_scroll(delta);
        }
        _ => {}
    }
}

/// Clears any pending menu click/scroll pulses when focus is lost.
pub(crate) fn on_focus_lost() {
    lock(&UI).clear();
}

/// Active menu mouse button pulses to merge into the MnK pad.
/// Clears any queued/in-flight pulses and pending hover sequence when `menu_active`
/// is `false` so menu clicks or wheel bursts never escape into gameplay.
pub(crate) fn pad(menu_active: bool) -> MenuPad {
    if !active() || !menu_active {
        let mut ui = lock(&UI);
        if ui.a_until.is_some()
            || ui.b_until.is_some()
            || ui.wheel_active.is_some()
            || !ui.wheel_queue.is_empty()
            || ui.wheel_rest != 0
        {
            ui.clear();
        }
        let seq = MENU_HOVER_SEQ.load(Ordering::Acquire);
        MENU_HOVER_CONSUMED_SEQ.store(seq, Ordering::Release);
        return MenuPad::default();
    }
    lock(&UI).sample(Instant::now())
}

// ---------------------------------------------------------------------------
// Title menu state detection & fwui hit-testing (build 1.0.2.1).
// ---------------------------------------------------------------------------

unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before reading.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// Evaluates the full HUD/modal menu state on the title's UI thread (where
/// `UI_HUD_MGR` and `UI_MODAL_MGR` are live) and publishes `HUD_MENU_ACTIVE`
/// for input/WndProc threads.
unsafe fn refresh_hud_menu_on_ui_thread(base: usize) -> bool {
    // SAFETY: called on the title's UI thread inside `UI_SCREENS_LOOP`, after
    // build 1.0.2.1's BLAKE3 hash and prologues matched.
    let active = unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            true
        } else {
            let mut found = false;
            let mut radial_only = false;
            let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
            if ptr_ok(mgr) {
                let entries = ((mgr + 0x20) as *const u64).read_unaligned();
                let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
                if (1..=4096).contains(&count) && ptr_ok(entries) {
                    if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                        || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
                    {
                        found = true;
                    } else if hud_comp_visible(base, entries, count, HUD_QUICK_SELECT) {
                        radial_only = true;
                    }
                }
            }
            if found {
                true
            } else if radial_only {
                false
            } else if ((base + EXTRA_PAUSE) as *const u32).read_unaligned() != 0 {
                true
            } else {
                let modal_mgr = ((base + UI_MODAL_MGR) as *const u64).read_unaligned();
                ptr_ok(modal_mgr) && ((modal_mgr + 0x14) as *const u32).read_unaligned() != 0
            }
        }
    };
    HUD_MENU_ACTIVE.store(active, Ordering::Release);
    HUD_MENU_TICK_US.store(now_us(), Ordering::Release);
    active
}

/// Returns `true` when the title is on a pause menu, shop menu, frontend UI,
/// modal UI, or startup screen (and NOT on the F10 overlay or world map).
/// Safe to call from GameInput poll and WndProc threads: reads only flat
/// `.data` scalars plus the UI-thread-published `HUD_MENU_ACTIVE` flag.
pub fn is_menu_active() -> bool {
    if !*WANTED || crate::settings::is_open() || crate::mapmouse::is_map_active() {
        return false;
    }
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // SAFETY: `BASE` is set only for verified build 1.0.2.1; these are flat
    // `.data` scalars with no pointer chasing.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
            || ((base + EXTRA_PAUSE) as *const u32).read_unaligned() != 0
        {
            return true;
        }
    }
    let last_tick = HUD_MENU_TICK_US.load(Ordering::Acquire);
    last_tick != 0
        && now_us().saturating_sub(last_tick) <= HUD_MENU_STALE_US
        && HUD_MENU_ACTIVE.load(Ordering::Acquire)
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedVec4([f32; 4]);

#[repr(C)]
#[derive(Clone, Copy)]
struct FwuiHitTarget {
    widget: u64,
    slot_idx: i32,
    sub_idx: i32,
    item_id0: i32,
    item_id1: i32,
}

impl FwuiHitTarget {
    fn widget(widget: u64) -> Self {
        Self {
            widget,
            slot_idx: -1,
            sub_idx: -1,
            item_id0: -1,
            item_id1: -1,
        }
    }
}

unsafe fn widget_from_holder(holder: u64) -> Option<u64> {
    if !ptr_ok(holder) {
        return None;
    }
    // SAFETY: `holder` is a validated widget holder (`0x14530dc70` reads `+0x10`).
    let w = unsafe { ((holder + 0x10) as *const u64).read_unaligned() };
    ptr_ok(w).then_some(w)
}

unsafe fn is_widget_visible(w: u64) -> bool {
    if !ptr_ok(w) {
        return false;
    }
    // SAFETY: `w` is a validated `fwuiWidget*`.
    unsafe {
        let vtbl = (w as *const u64).read_unaligned();
        if !ptr_ok(vtbl) {
            return false;
        }
        let flags = ((w + 0x148) as *const u32).read_unaligned();
        (flags & 0x400) == 0
            && ((w + 0x153) as *const u8).read() == 1
            && ((w + 0x155) as *const u8).read() == 1
    }
}

unsafe fn is_focus_input_active(ctrl_or_mgr: u64) -> bool {
    if !ptr_ok(ctrl_or_mgr) {
        return false;
    }
    // SAFETY: matches `0x14232f2f0`: `*(ptr + 0x48) != 0 && u8[p48 + 0x20] != 0`.
    unsafe {
        let p48 = ((ctrl_or_mgr + 0x48) as *const u64).read_unaligned();
        ptr_ok(p48) && ((p48 + 0x20) as *const u8).read() != 0
    }
}

unsafe fn top_root_widget(mut w: u64) -> u64 {
    for _ in 0..16 {
        if !ptr_ok(w) {
            break;
        }
        // SAFETY: `w` is a validated `fwuiWidget*` with parent link at `+0x70`.
        let parent = unsafe { ((w + 0x70) as *const u64).read_unaligned() };
        if !ptr_ok(parent) || parent == w {
            break;
        }
        w = parent;
    }
    w
}

unsafe fn widget_bounds(base: usize, w: u64) -> Option<[f32; 4]> {
    if base == 0 || !ptr_ok(w) {
        return None;
    }
    let mut rect = AlignedVec4::default();
    // SAFETY: `w` is a validated `fwuiWidget*` and `FWUI_GET_BOUNDS` prologue was verified.
    unsafe {
        type GetBoundsFn = unsafe extern "C" fn(u64, *mut [f32; 4]);
        let get_bounds: GetBoundsFn = std::mem::transmute(base + FWUI_GET_BOUNDS);
        get_bounds(w, &mut rect.0);
    }
    if rect.0.iter().all(|v| v.is_finite()) && rect.0[2] > 1e-4 && rect.0[3] > 1e-4 {
        Some(rect.0)
    } else {
        None
    }
}

fn rect_contains(rect: [f32; 4], px: f32, py: f32) -> Option<f32> {
    let [x, y, w, h] = rect;
    if !px.is_finite()
        || !py.is_finite()
        || !x.is_finite()
        || !y.is_finite()
        || !w.is_finite()
        || !h.is_finite()
        || w <= 0.0
        || h <= 0.0
    {
        return None;
    }
    const EPS: f32 = 0.001;
    if px >= x - EPS && px <= x + w + EPS && py >= y - EPS && py <= y + h + EPS {
        Some(w * h)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoverAction {
    CtrlWidget {
        root_ctrl: u64,
        widget: u64,
    },
    CtrlListItem {
        root_ctrl: u64,
        list_ctrl: u64,
        list_ctrl_widget: u64,
        id0: i32,
    },
    MgrWidget {
        root_mgr: u64,
        widget: u64,
    },
    MgrListItem {
        root_mgr: u64,
        list_mgr: u64,
        list_mgr_widget: u64,
        id0: i32,
    },
}

struct HoverBest {
    area: f32,
    action: HoverAction,
}

impl HoverBest {
    fn consider(&mut self, area: f32, action: HoverAction) {
        if area > 0.0 && area < self.area {
            self.area = area;
            self.action = action;
        }
    }
}

unsafe fn find_hovered_list_item(
    base: usize,
    root_w: u64,
    px: f32,
    py: f32,
    depth: usize,
) -> Option<(i32, f32)> {
    // SAFETY: `root_w` is validated and helper prologues matched.
    unsafe {
        if depth > 5 || !is_widget_visible(root_w) {
            return None;
        }
        let count = ((root_w + 0x16c) as *const i32).read_unaligned();
        let arr = ((root_w + 0x170) as *const u64).read_unaligned();
        if !(1..=512).contains(&count) || !ptr_ok(arr) {
            return None;
        }
        type DynListFn = unsafe extern "C" fn(u64) -> u64;
        type ItemId0Fn = unsafe extern "C" fn(u64, i32) -> i32;
        let dyn_list: DynListFn = std::mem::transmute(base + FWUI_DYN_LIST_WIDGET);
        let item_id0: ItemId0Fn = std::mem::transmute(base + FWUI_LIST_ITEM_ID0);
        let is_list = dyn_list(root_w) != 0;

        let mut best: Option<(i32, f32)> = None;
        for i in 0..(count as usize) {
            let child = ((arr + (i * 8) as u64) as *const u64).read_unaligned();
            if !is_widget_visible(child) {
                continue;
            }
            if let Some((nested_id, nested_area)) =
                find_hovered_list_item(base, child, px, py, depth + 1)
                && best.is_none_or(|(_, b_area)| nested_area < b_area)
            {
                best = Some((nested_id, nested_area));
            }
            if is_list
                && let Some(bounds) = widget_bounds(base, child)
                && let Some(area) = rect_contains(bounds, px, py)
                && best.is_none_or(|(_, b_area)| area < b_area)
            {
                let id0 = item_id0(root_w, i as i32);
                if id0 != -1 {
                    best = Some((id0, area));
                }
            }
        }
        best
    }
}

unsafe fn walk_focus_ctrl(
    base: usize,
    root_ctrl: u64,
    node: u64,
    px: f32,
    py: f32,
    depth: usize,
    best: &mut Option<HoverBest>,
) {
    // SAFETY: caller validated `root_ctrl` and `node` as active `fwuiFocusController` instances.
    unsafe {
        if depth > 6 || !ptr_ok(node) || !is_focus_input_active(node) {
            return;
        }
        let child_count = ((node + 0x68) as *const u16).read_unaligned() as usize;
        let children = ((node + 0x60) as *const u64).read_unaligned();
        type IsFocus1Fn = unsafe extern "C" fn(u64) -> u8;
        let is_focus1: IsFocus1Fn = std::mem::transmute(base + FWUI_IS_FOCUSABLE_1);

        if child_count > 0 && child_count <= 256 && ptr_ok(children) {
            for i in 0..child_count {
                let child_ctrl = ((children + (i * 8) as u64) as *const u64).read_unaligned();
                if !ptr_ok(child_ctrl) || !is_focus_input_active(child_ctrl) {
                    continue;
                }
                let Some(cw) =
                    widget_from_holder(((child_ctrl + 0x30) as *const u64).read_unaligned())
                else {
                    continue;
                };
                if !is_widget_visible(cw) {
                    continue;
                }
                let sub_count = ((child_ctrl + 0x68) as *const u16).read_unaligned();
                if sub_count > 0 {
                    walk_focus_ctrl(base, root_ctrl, child_ctrl, px, py, depth + 1, best);
                }
                if is_focus1(child_ctrl) == 0 {
                    continue;
                }
                if ((child_ctrl + 0x1a8) as *const u32).read_unaligned() != 0 {
                    if let Some((id0, area)) = find_hovered_list_item(base, cw, px, py, 0) {
                        let action = HoverAction::CtrlListItem {
                            root_ctrl,
                            list_ctrl: child_ctrl,
                            list_ctrl_widget: cw,
                            id0,
                        };
                        match best {
                            Some(b) => b.consider(area, action),
                            None => *best = Some(HoverBest { area, action }),
                        }
                    }
                } else if sub_count == 0
                    && let Some(bounds) = widget_bounds(base, cw)
                    && let Some(area) = rect_contains(bounds, px, py)
                {
                    let action = HoverAction::CtrlWidget {
                        root_ctrl,
                        widget: cw,
                    };
                    match best {
                        Some(b) => b.consider(area, action),
                        None => *best = Some(HoverBest { area, action }),
                    }
                }
            }
        } else if ((node + 0x1a8) as *const u32).read_unaligned() != 0
            && is_focus1(node) != 0
            && let Some(nw) = widget_from_holder(((node + 0x30) as *const u64).read_unaligned())
            && let Some((id0, area)) = find_hovered_list_item(base, nw, px, py, 0)
        {
            let action = HoverAction::CtrlListItem {
                root_ctrl,
                list_ctrl: node,
                list_ctrl_widget: nw,
                id0,
            };
            match best {
                Some(b) => b.consider(area, action),
                None => *best = Some(HoverBest { area, action }),
            }
        }
    }
}

unsafe fn walk_focus_mgr(
    base: usize,
    root_mgr: u64,
    node: u64,
    px: f32,
    py: f32,
    depth: usize,
    best: &mut Option<HoverBest>,
) {
    // SAFETY: caller validated `root_mgr` and `node` as active sibling focus manager instances.
    unsafe {
        if depth > 6 || !ptr_ok(node) || !is_focus_input_active(node) {
            return;
        }
        let child_count = ((node + 0x60) as *const u16).read_unaligned() as usize;
        let children = ((node + 0x58) as *const u64).read_unaligned();
        type IsFocus2Fn = unsafe extern "C" fn(u64) -> u8;
        let is_focus2: IsFocus2Fn = std::mem::transmute(base + FWUI_IS_FOCUSABLE_2);

        if child_count > 0 && child_count <= 256 && ptr_ok(children) {
            for i in 0..child_count {
                let child_mgr = ((children + (i * 8) as u64) as *const u64).read_unaligned();
                if !ptr_ok(child_mgr) || !is_focus_input_active(child_mgr) {
                    continue;
                }
                let Some(cw) =
                    widget_from_holder(((child_mgr + 0x30) as *const u64).read_unaligned())
                else {
                    continue;
                };
                if !is_widget_visible(cw) {
                    continue;
                }
                let sub_count = ((child_mgr + 0x60) as *const u16).read_unaligned();
                if sub_count > 0 {
                    walk_focus_mgr(base, root_mgr, child_mgr, px, py, depth + 1, best);
                }
                if is_focus2(child_mgr) == 0 {
                    continue;
                }
                if ((child_mgr + 0x198) as *const u32).read_unaligned() != 0 {
                    if let Some((id0, area)) = find_hovered_list_item(base, cw, px, py, 0) {
                        let action = HoverAction::MgrListItem {
                            root_mgr,
                            list_mgr: child_mgr,
                            list_mgr_widget: cw,
                            id0,
                        };
                        match best {
                            Some(b) => b.consider(area, action),
                            None => *best = Some(HoverBest { area, action }),
                        }
                    }
                } else if sub_count == 0
                    && let Some(bounds) = widget_bounds(base, cw)
                    && let Some(area) = rect_contains(bounds, px, py)
                {
                    let action = HoverAction::MgrWidget {
                        root_mgr,
                        widget: cw,
                    };
                    match best {
                        Some(b) => b.consider(area, action),
                        None => *best = Some(HoverBest { area, action }),
                    }
                }
            }
        } else if ((node + 0x198) as *const u32).read_unaligned() != 0
            && is_focus2(node) != 0
            && let Some(nw) = widget_from_holder(((node + 0x30) as *const u64).read_unaligned())
            && let Some((id0, area)) = find_hovered_list_item(base, nw, px, py, 0)
        {
            let action = HoverAction::MgrListItem {
                root_mgr,
                list_mgr: node,
                list_mgr_widget: nw,
                id0,
            };
            match best {
                Some(b) => b.consider(area, action),
                None => *best = Some(HoverBest { area, action }),
            }
        }
    }
}

unsafe extern "C" fn ui_screens_before(regs: *mut Regs) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !*WANTED {
        return;
    }
    // SAFETY: running on the title's UI thread where HUD/modal tables are live.
    let menu_open = unsafe { refresh_hud_menu_on_ui_thread(base) };
    if crate::settings::is_open()
        || crate::mapmouse::is_map_active()
        || !menu_open
    {
        return;
    }
    let Some([nx, ny]) = take_menu_hover_cursor_if_moved() else {
        return;
    };
    // SAFETY: `callhook`'s saved volatile registers.
    let regs = unsafe { &*regs };
    let count = (regs.rcx as u32) as usize;
    let screens = regs.rdx;
    if !(1..=64).contains(&count) || !ptr_ok(screens) {
        return;
    }

    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `screens` is a validated array of `count` active screen focus wrappers,
        // and all `fwui*` prologues were verified before installing this hook.
        unsafe {
            let mut best: Option<HoverBest> = None;
            for idx in 0..count {
                let wrapper = ((screens + (idx * 8) as u64) as *const u64).read_unaligned();
                if !ptr_ok(wrapper) {
                    continue;
                }
                let kind = ((wrapper + 8) as *const u8).read();
                let obj = (wrapper as *const u64).read_unaligned();
                if !ptr_ok(obj) || !is_focus_input_active(obj) {
                    continue;
                }
                let Some(root_w) =
                    widget_from_holder(((obj + 0x30) as *const u64).read_unaligned())
                else {
                    continue;
                };
                if !is_widget_visible(root_w) {
                    continue;
                }
                let top_w = top_root_widget(root_w);
                let (px, py) = if let Some([rx, ry, rw, rh]) = widget_bounds(base, top_w) {
                    (rx + nx * rw, ry + ny * rh)
                } else {
                    (nx, ny)
                };
                match kind {
                    0 => walk_focus_ctrl(base, obj, obj, px, py, 0, &mut best),
                    1 => walk_focus_mgr(base, obj, obj, px, py, 0, &mut best),
                    _ => {}
                }
            }

            let Some(HoverBest { action, .. }) = best else {
                return;
            };
            match action {
                HoverAction::CtrlWidget { root_ctrl, widget } => {
                    type SetTargetFn = unsafe extern "C" fn(u64, *const FwuiHitTarget, u32);
                    let set_target: SetTargetFn = std::mem::transmute(base + FWUI_CTRL_SET_TARGET);
                    let target = FwuiHitTarget::widget(widget);
                    set_target(root_ctrl, &target, 3);
                }
                HoverAction::CtrlListItem {
                    root_ctrl,
                    list_ctrl,
                    list_ctrl_widget,
                    id0,
                } => {
                    if list_ctrl != root_ctrl {
                        type SetTargetFn = unsafe extern "C" fn(u64, *const FwuiHitTarget, u32);
                        let set_target: SetTargetFn =
                            std::mem::transmute(base + FWUI_CTRL_SET_TARGET);
                        let target = FwuiHitTarget::widget(list_ctrl_widget);
                        set_target(root_ctrl, &target, 3);
                    }
                    if ((list_ctrl + 0x19c) as *const i32).read_unaligned() != id0 {
                        ((list_ctrl + 0x180) as *mut u32).write_unaligned(id0 as u32);
                        ((list_ctrl + 0x184) as *mut u32).write_unaligned(u32::MAX);
                        type ProcessFocusFn = unsafe extern "C" fn(u64, u32, u8);
                        let process_focus: ProcessFocusFn =
                            std::mem::transmute(base + FWUI_CTRL_PROCESS_FOCUS);
                        process_focus(list_ctrl, 3, 1);
                    }
                }
                HoverAction::MgrWidget { root_mgr, widget } => {
                    type SetTargetFn = unsafe extern "C" fn(u64, *const FwuiHitTarget, u32);
                    let set_target: SetTargetFn = std::mem::transmute(base + FWUI_MGR_SET_TARGET);
                    let target = FwuiHitTarget::widget(widget);
                    set_target(root_mgr, &target, 2);
                }
                HoverAction::MgrListItem {
                    root_mgr,
                    list_mgr,
                    list_mgr_widget,
                    id0,
                } => {
                    if list_mgr != root_mgr {
                        type SetTargetFn = unsafe extern "C" fn(u64, *const FwuiHitTarget, u32);
                        let set_target: SetTargetFn =
                            std::mem::transmute(base + FWUI_MGR_SET_TARGET);
                        let target = FwuiHitTarget::widget(list_mgr_widget);
                        set_target(root_mgr, &target, 2);
                    }
                    if ((list_mgr + 0x190) as *const i32).read_unaligned() != id0 {
                        ((list_mgr + 0x178) as *mut u32).write_unaligned(id0 as u32);
                        ((list_mgr + 0x17c) as *mut u32).write_unaligned(u32::MAX);
                        type ProcessFocusFn = unsafe extern "C" fn(u64, u32, u8);
                        let process_focus: ProcessFocusFn =
                            std::mem::transmute(base + FWUI_MGR_PROCESS_FOCUS);
                        process_focus(list_mgr, 2, 1);
                    }
                }
            }
        }
    });
}

/// Installs the native UI menu hover-to-select hook when `LARP_MENU_MOUSE` is
/// enabled and the mapped image matches build 1.0.2.1's BLAKE3 hash and `fwui*`
/// prologues.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !*WANTED {
        return;
    }
    if !blake3_hex.starts_with(BUILD_1_0_2_1) {
        tracing::info!(
            hash = &blake3_hex[..blake3_hex.len().min(16)],
            "menu mouse: unknown build hash (only 1.0.2.1 supported); skipped"
        );
        return;
    }
    let fwui_ok = bytes(base, FWUI_GET_BOUNDS, FWUI_GET_BOUNDS_PROLOGUE.len())
        == FWUI_GET_BOUNDS_PROLOGUE
        && bytes(base, FWUI_IS_FOCUSABLE_1, FWUI_IS_FOCUSABLE_1_PROLOGUE.len())
            == FWUI_IS_FOCUSABLE_1_PROLOGUE
        && bytes(base, FWUI_IS_FOCUSABLE_2, FWUI_IS_FOCUSABLE_2_PROLOGUE.len())
            == FWUI_IS_FOCUSABLE_2_PROLOGUE
        && bytes(base, FWUI_DYN_LIST_WIDGET, FWUI_DYN_LIST_WIDGET_PROLOGUE.len())
            == FWUI_DYN_LIST_WIDGET_PROLOGUE
        && bytes(base, FWUI_LIST_ITEM_ID0, FWUI_LIST_ITEM_ID0_PROLOGUE.len())
            == FWUI_LIST_ITEM_ID0_PROLOGUE
        && bytes(base, FWUI_CTRL_PROCESS_FOCUS, FWUI_CTRL_PROCESS_FOCUS_PROLOGUE.len())
            == FWUI_CTRL_PROCESS_FOCUS_PROLOGUE
        && bytes(base, FWUI_CTRL_SET_TARGET, FWUI_CTRL_SET_TARGET_PROLOGUE.len())
            == FWUI_CTRL_SET_TARGET_PROLOGUE
        && bytes(base, FWUI_MGR_PROCESS_FOCUS, FWUI_MGR_PROCESS_FOCUS_PROLOGUE.len())
            == FWUI_MGR_PROCESS_FOCUS_PROLOGUE
        && bytes(base, FWUI_MGR_SET_TARGET, FWUI_MGR_SET_TARGET_PROLOGUE.len())
            == FWUI_MGR_SET_TARGET_PROLOGUE;
    if !fwui_ok {
        tracing::warn!("menu mouse: fwui helper prologues differ (another build?); skipped");
        return;
    }
    // SAFETY: caller's promise; `hook_entry` validates the exact 7-byte prologue.
    match unsafe {
        callhook::hook_entry(base + UI_SCREENS_LOOP, &UI_SCREENS_LOOP_PROLOGUE, ui_screens_before)
    } {
        Ok(()) => {
            BASE.store(base, Ordering::Release);
            tracing::info!(
                at = format_args!("{:#x}", PREFERRED + UI_SCREENS_LOOP),
                "menu mouse: native UI hover-to-select hook installed"
            );
        }
        Err(e) => tracing::warn!(
            error = %e,
            "menu mouse: UI_SCREENS_LOOP prologue differs; skipped"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_mouse_defaults_on_and_honors_disable_switches() {
        assert!(menu_mouse_enabled_from(None));
        assert!(menu_mouse_enabled_from(Some("1")));
        assert!(menu_mouse_enabled_from(Some("on")));
        for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!menu_mouse_enabled_from(Some(off)), "{off}");
        }
    }

    #[test]
    fn rect_contains_rejects_non_finite_and_selects_smallest_area() {
        assert_eq!(rect_contains([0.1, 0.2, 0.4, 0.5], 0.3, 0.4), Some(0.2));
        assert_eq!(rect_contains([0.1, 0.2, 0.4, 0.5], 0.9, 0.9), None);
        assert_eq!(rect_contains([f32::NAN, 0.0, 1.0, 1.0], 0.5, 0.5), None);
        assert_eq!(rect_contains([0.0, 0.0, 0.0, 1.0], 0.0, 0.5), None);

        let outer = HoverAction::CtrlWidget { root_ctrl: 1, widget: 10 };
        let inner = HoverAction::CtrlWidget { root_ctrl: 1, widget: 20 };
        let mut best = HoverBest { area: 0.5, action: outer };
        best.consider(0.1, inner);
        assert_eq!(best.action, inner);
        best.consider(0.8, outer);
        assert_eq!(best.action, inner);
    }

    #[test]
    fn wheel_notches_pulse_with_gap_and_clear_on_focus_loss() {
        let mut ui = MenuUi::default();
        let t0 = Instant::now();
        ui.note_scroll(WHEEL_DELTA * 2);
        assert_eq!(ui.sample(t0), MenuPad { a: false, b: false, up: true, down: false });
        assert_eq!(
            ui.sample(t0 + WHEEL_PULSE),
            MenuPad { a: false, b: false, up: false, down: false }
        );
        assert_eq!(
            ui.sample(t0 + WHEEL_PULSE + WHEEL_GAP),
            MenuPad { a: false, b: false, up: true, down: false }
        );
        ui.clear();
        assert_eq!(
            ui.sample(t0 + WHEEL_PULSE + WHEEL_GAP),
            MenuPad { a: false, b: false, up: false, down: false }
        );
    }
}
