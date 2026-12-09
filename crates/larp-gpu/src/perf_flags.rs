//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Rendering-exact optimizations default to ON (`<FLAG>=0` or `<FLAG>=off`
//! disables them for A/B testing without rebuilding). Flags that trade visual
//! accuracy for frame-time consistency (such as `LARP_OPT_ASYNC_WORLD_PSOS`)
//! default to OFF (`<FLAG>=1` or `<FLAG>=on` enables them).

use std::sync::OnceLock;

/// Canonical boolean environment-variable parser shared by all `perf_flags`
/// switches. Recognises `1/on/true/yes` and `0/off/false/no` (trimmed,
/// ASCII case-insensitive), falling back to `default` when unset or unrecognised.
#[inline]
pub(crate) fn parse_bool(value: Option<&str>, default: bool) -> bool {
    let Some(v) = value else { return default };
    let v = v.trim();
    if v == "1"
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
    {
        true
    } else if v == "0"
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
    {
        false
    } else {
        default
    }
}

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = parse_bool(std::env::var(var).ok().as_deref(), true);
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

#[inline]
pub(crate) fn env_bool_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = parse_bool(std::env::var(var).ok().as_deref(), false);
        tracing::info!(on, "perf: {label} ({var}, opt-in)");
        on
    })
}

/// An optimization not yet measured on this tree: OFF unless enabled via
/// `parse_bool` (`1`/`on`/`true`/`yes`).
#[inline]
pub(crate) fn env_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    env_bool_opt_in(cell, var, label)
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_slot_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_opt_in(&ON, "LARP_OPT_SLOT_BLOCKS", "blocks of dynamic descriptor slots per thread")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

#[inline]
pub(crate) fn slfg_no_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_SLFG_NO_CAMERA",
        "Streamline FG identity clip-to-clip transforms (skip title camera)",
    )
}

/// Static registry of GPU performance flags, their defaults, and cross-flag notes.
#[allow(dead_code)]
pub(crate) struct FlagSpec {
    pub(crate) name: &'static str,
    pub(crate) default: bool,
    pub(crate) notes: &'static str,
}

#[allow(dead_code)]
pub(crate) const REGISTRY: &[FlagSpec] = &[
    FlagSpec { name: "LARP_FAST_HEAP_TABLES", default: true, notes: "fast heap table cache" },
    FlagSpec { name: "LARP_OPT_COPY_BATCH", default: true, notes: "copy-upload batching & coalescing" },
    FlagSpec { name: "LARP_OPT_VIEW_MIRROR", default: true, notes: "descriptor view mirror fast path" },
    FlagSpec { name: "LARP_OPT_LIST_REUSE", default: true, notes: "command-list reset/recycle fast path" },
    FlagSpec { name: "LARP_OPT_SLOT_BLOCKS", default: false, notes: "opt-in per-thread 256-slot descriptor blocks" },
    FlagSpec { name: "LARP_OPT_RELEASE_HELD", default: true, notes: "non-blocking release_held + bounded COM reaper" },
    FlagSpec { name: "LARP_OPT_ASYNC_WORLD_PSOS", default: false, notes: "opt-in async non-lasting graphics PSOs in steady world" },
    FlagSpec { name: "LARP_OPT_ASYNC_COPY", default: true, notes: "async larp-copy worker + upload coalescing (also affects heapfeed staging independently of LARP_OPT_COPY_BATCH)" },
    FlagSpec { name: "LARP_OPT_FAST_BIND", default: true, notes: "heap_buffers cache + stand/stage_lists + dirty-root fast bind" },
    FlagSpec { name: "LARP_OPT_ASYNC_RESET", default: true, notes: "non-settling coalescing peek + async allocator reset + COM reaper" },
    FlagSpec { name: "LARP_OPT_TEX_POOL", default: true, notes: "normal-priority reaper + texevents 32 MiB arena pool" },
    FlagSpec { name: "LARP_OPT_FAST_STAND", default: true, notes: "4B TableScratch bump + memcmp stand + single-read decode" },
    FlagSpec { name: "LARP_OPT_FAST_VIEWS", default: true, notes: "lock-free note_buffer bitmap + mirror_written + fast ExecuteIndirect/copy" },
    FlagSpec { name: "LARP_SLFG_NO_CAMERA", default: false, notes: "Streamline FG identity clip-to-clip transforms instead of title camera (#3838 comparison)" },
    FlagSpec { name: "LARP_OPT_FAST_DRAW", default: true, notes: "P13 stand fast-path, single decode, per-bind hoist, PSO-switch root caching" },
    FlagSpec { name: "LARP_SCOPED_COPY_BARRIER", default: false, notes: "opt-in scoped buffer-copy barriers (barriers.rs)" },
    FlagSpec { name: "LARP_HEAP_COALESCE", default: true, notes: "small fed-heap write coalescing (heapfeed.rs)" },
    FlagSpec { name: "LARP_WARM_MANIFEST", default: true, notes: "warm pipeline manifest skipping unasked graphics/mesh blobs already on disk (0/off/false/no disables, verify checks)" },
    FlagSpec { name: "LARP_BG_ISOLATE", default: false, notes: "opt-in pin background worker threads to non-better cores (E-cores / secondary CCD)" },
    FlagSpec { name: "LARP_OPT_PRE_BATCH", default: true, notes: "coalesce pre-submission graphics copy lists + async allocator reset in card_before" },
];

/// Opt-in (`LARP_OPT_ASYNC_WORLD_PSOS=1`, default OFF): skips blocking
/// `wait_for()` for newly-seen non-lasting graphics PSOs during steady 3D
/// world rendering (`>= 120` consecutive frames with `>= 500` draws). Trades
/// brief missing first draws / momentary pop-in while background workers
/// compile for much lower worst-frame hitches; lasting/compute/LUT pipelines
/// still wait synchronously.
#[inline]
pub(crate) fn opt_async_world_psos() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_OPT_ASYNC_WORLD_PSOS",
        "async non-lasting graphics PSOs in steady open world",
    )
}

#[inline]
pub(crate) fn opt_async_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_ASYNC_COPY",
        "async larp-copy worker + upload coalescing",
    )
}

#[inline]
pub(crate) fn opt_fast_bind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FAST_BIND",
        "heap_buffers cache + stand/stage_lists + dirty-root fast bind",
    )
}

#[inline]
pub(crate) fn opt_async_reset() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_ASYNC_RESET",
        "non-settling coalescing peek + async allocator reset + COM reaper",
    )
}

#[inline]
pub(crate) fn opt_tex_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_TEX_POOL",
        "normal-priority reaper + texevents 32 MiB arena pool + lock fixes",
    )
}

#[inline]
pub(crate) fn opt_fast_stand() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FAST_STAND",
        "4B TableScratch bump + memcmp stand + single-read decode + Memo::find_ref",
    )
}

#[inline]
pub(crate) fn opt_fast_views() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FAST_VIEWS",
        "lock-free note_buffer bitmap + mirror_written + fast ExecuteIndirect/copy",
    )
}

#[inline]
pub(crate) fn opt_fast_draw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FAST_DRAW",
        "P13 stand fast-path, single decode, per-bind hoist, and PSO-switch root caching",
    )
}

/// Opt-in (`LARP_BG_ISOLATE=1`, default OFF): pins background worker threads
/// to non-gameplay cores (`allowed & !better`, e.g. Intel E-cores or AMD
/// secondary CCD) when `LARP_CORES=fast` placement is active.
#[inline]
pub fn bg_isolate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_BG_ISOLATE",
        "isolate background workers to E-cores / secondary CCD",
    )
}

/// Default ON (`LARP_OPT_PRE_BATCH=0` disables): coalesces pre-submission
/// graphics-queue copy/upload lists (`object_send`, `mips_send`,
/// `texture_drain`, and readback `small_and_heap_send`/`small_send`) into one
/// shared `small_list()` + `ExecuteCommandLists`, and replaces inline
/// `allocator.Reset()` in `card_before` with async-reset `small_list()` leases.
#[inline]
pub fn opt_pre_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_PRE_BATCH",
        "pre-submission graphics copy-list coalescing + async card_before reset",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_handles_standard_tokens_and_defaults() {
        for truthy in ["1", "on", "ON", "true", "True", "yes", " YES "] {
            assert!(parse_bool(Some(truthy), false), "{truthy}");
        }
        for falsy in ["0", "off", "OFF", "false", "False", "no", " no "] {
            assert!(!parse_bool(Some(falsy), true), "{falsy}");
        }
        assert!(parse_bool(None, true));
        assert!(!parse_bool(None, false));
        assert!(parse_bool(Some("bogus"), true));
        assert!(!parse_bool(Some("bogus"), false));
    }

    #[test]
    fn registry_has_unique_flag_names() {
        let mut names = std::collections::HashSet::new();
        for spec in REGISTRY {
            assert!(spec.name.starts_with("LARP_"), "unexpected prefix: {}", spec.name);
            assert!(names.insert(spec.name), "duplicate flag in REGISTRY: {}", spec.name);
        }
    }
}
