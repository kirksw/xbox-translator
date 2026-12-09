//! Static samplers given to NVIDIA's Windows driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin (gamingwithhomie/larp #1554, #1607; Linux: #1007).
//!
//! Measured on an RTX 5080, driver 617.42: a compute pipeline loaded from its
//! blob read 0.800 for 0.500 with one to thirty other samplers made before
//! its own, and 0.500 with its samplers made first in a fixed order.
//!
//! So the title's samplers ([`TITLE`]) are made right after the device, in
//! the table's order, and kept ([`prime`]). The places are part of a blob's
//! name ([`places`]): blobs written before this are not read.
//!
//! So is a [`GENERATION`]: blobs with static samplers written before it
//! (larp 1.2.2 to 1.2.6-rc.1, whose names had none) are not read either, and
//! their pipelines are compiled again, once, in the same order and places.
//! Only larp's own blob names change: the serialized root signatures stay
//! byte for byte the same, so the driver's own shader cache still serves
//! what it holds, and pipelines without static samplers, AMD, Intel and Wine
//! are as before.
//!
//! The primed state is immutable once published in [`STATE`]: [`places`] takes
//! no global mutex and makes no D3D12 calls. If the adapter vendor could not be
//! determined, priming failed, or a shader uses a sampler outside [`TITLE`],
//! [`places`] fails closed with a run-local nonce so legacy pre-generation
//! NVIDIA blobs can never be loaded.
//!
//! The same idea as Darner's static sampler order (TrustNo1/Darner,
//! GPL-3.0-or-later) and its Wine version in larpcity/larp #1008.

use std::sync::OnceLock;

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
/// border, least and greatest LOD (bits).
type Words = [u32; 10];

/// Resolved vendor of the created D3D12 host device (`host::create`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Vendor {
    Nvidia,
    NonNvidia,
    Unknown,
}

/// Every static sampler of the title's shaders and of `shaders/replace`.
/// Append only: an entry's index is its place, which blobs are named by.
const TITLE: [Words; 25] = [
    [0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
];

/// Part of the name of every blob with static samplers ([`places`]). Bumped
/// when a release must pass over the blobs with static samplers written
/// before it on native Windows NVIDIA, without touching the serialized root
/// signatures or the driver's own shader cache. The old blobs stay on disk
/// under names no longer asked for.
const GENERATION: u32 = 1;

/// Sentinel place encoded for samplers not in [`TITLE`] or when priming could
/// not complete (`PrimeOutcome::RunOnly`). Always accompanied by `run()`.
const UNLISTED_PLACE: u32 = u32::MAX;

/// Immutable priming outcome published once in [`STATE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrimeOutcome {
    /// Wine or confirmed non-NVIDIA: static sampler order does not matter.
    NotNeeded,
    /// Native Windows NVIDIA with all [`TITLE`] samplers primed in fixed order.
    Primed,
    /// Vendor probe failed (`Vendor::Unknown`) or priming failed: fail closed
    /// with a run-local nonce so legacy pre-generation NVIDIA blobs never load.
    RunOnly,
}

/// Held root signatures keeping the driver's primed static-sampler table alive
/// for the process, paired with the immutable [`PrimeOutcome`].
struct State {
    outcome: PrimeOutcome,
    _roots: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 root signatures are free-threaded immutable COM objects; these
// are only kept alive for the lifetime of the process.
unsafe impl Send for State {}
// SAFETY: as above; `State` is immutable after publication in `STATE`.
unsafe impl Sync for State {}

/// Published once by [`prime`]. Lock-free reads in [`places`] and [`identity`].
static STATE: OnceLock<State> = OnceLock::new();

/// Makes the title's samplers in their fixed order on native Windows NVIDIA.
/// Called right after the device is created, before anything else has a static
/// sampler. Fails closed to [`PrimeOutcome::RunOnly`] if the adapter vendor is
/// unknown or any [`TITLE`] sampler root signature is refused.
pub(crate) fn prime(device: &ID3D12Device, vendor: Vendor) {
    if crate::host::on_wine() || vendor == Vendor::NonNvidia {
        let _ = STATE.set(State { outcome: PrimeOutcome::NotNeeded, _roots: Vec::new() });
        return;
    }
    if vendor == Vendor::Unknown {
        tracing::warn!(
            "static samplers: host adapter vendor is unknown on native Windows; pipelines with static samplers use run-local blob names"
        );
        let _ = STATE.set(State { outcome: PrimeOutcome::RunOnly, _roots: Vec::new() });
        return;
    }
    let mut roots = Vec::with_capacity(TITLE.len());
    for w in &TITLE {
        match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => {
                // The places after it would be off: [`places`] then names
                // every static-sampler blob for this run alone.
                tracing::warn!(
                    error = %e,
                    sampler = ?w,
                    "static samplers: one was refused, pipelines with any are not kept across runs"
                );
                let _ = STATE.set(State { outcome: PrimeOutcome::RunOnly, _roots: roots });
                return;
            }
        }
    }
    tracing::info!(samplers = roots.len(), "static samplers: made first, in a fixed order (NVIDIA)");
    let _ = STATE.set(State { outcome: PrimeOutcome::Primed, _roots: roots });
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
/// For a sampler not in [`TITLE`], or when priming failed / vendor was unknown,
/// encodes a run-local nonce without taking any lock or calling D3D12, so a
/// later run never reads the blob and legacy pre-generation blobs never load.
pub(crate) fn places(samplers: &[StaticSampler]) -> Vec<u8> {
    if samplers.is_empty() {
        return Vec::new();
    }
    let outcome = STATE.get().map_or(PrimeOutcome::RunOnly, |s| s.outcome);
    places_for(outcome, samplers, || {
        RUN_OWN.set(true);
        run()
    })
}

/// Pure lookup and encoding for [`places`]: lock-free and device-free.
fn places_for(outcome: PrimeOutcome, samplers: &[StaticSampler], run: impl Fn() -> u128) -> Vec<u8> {
    if samplers.is_empty() || outcome == PrimeOutcome::NotNeeded {
        return Vec::new();
    }
    let mut places = Vec::with_capacity(samplers.len());
    for s in samplers {
        let w = words(s);
        match outcome {
            PrimeOutcome::Primed => {
                if let Some(place) = TITLE.iter().position(|m| *m == w) {
                    places.push((place as u32, None));
                } else {
                    tracing::warn!(
                        sampler = ?w,
                        "static samplers: one not in the list, its pipelines are compiled at every start"
                    );
                    places.push((UNLISTED_PLACE, Some(run())));
                }
            }
            PrimeOutcome::RunOnly => {
                places.push((UNLISTED_PLACE, Some(run())));
            }
            PrimeOutcome::NotNeeded => unreachable!(),
        }
    }
    encode(&places)
}

/// The bytes [`places`] gives: the [`GENERATION`], then each place, followed
/// by this run's number for one not in [`TITLE`] (or `RunOnly`). Nothing for
/// no places.
fn encode(places: &[(u32, Option<u128>)]) -> Vec<u8> {
    if places.is_empty() {
        return Vec::new();
    }
    let mut name = b"sampler places".to_vec();
    name.extend(GENERATION.to_le_bytes());
    for &(place, run) in places {
        name.extend(place.to_le_bytes());
        if let Some(run) = run {
            name.extend(run.to_le_bytes());
        }
    }
    name
}

thread_local! {
    /// A name [`places`] made on this thread since [`take_run_own`] holds
    /// this run's own number.
    static RUN_OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a name [`places`] made on this thread since the last call holds
/// this run's own number: its blob is never read in a later run, which must
/// not pass the pipeline over for it (`super::manifest`).
pub(crate) fn take_run_own() -> bool {
    RUN_OWN.replace(false)
}

/// What [`places`] puts in this run's names, for the identity of the
/// pipelines' warm manifest (`super::manifest`): nothing where the order does
/// not matter, the places of [`TITLE`] when [`prime`] made it whole, or this
/// run's own places when priming failed or vendor was unknown.
pub(crate) fn identity() -> &'static [u8] {
    match STATE.get().map(|s| s.outcome) {
        Some(PrimeOutcome::NotNeeded) => b"unordered",
        Some(PrimeOutcome::Primed) => b"title places",
        Some(PrimeOutcome::RunOnly) | None => b"this run's places",
    }
}

/// A number of this run's own.
fn run() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| {
        std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos()) ^ u128::from(std::process::id()) << 96
    })
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumStaticSamplers: 1, pStaticSamplers: &sampler, ..Default::default() };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(w: &Words) -> StaticSampler {
        StaticSampler {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison: w[6],
            border: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
        }
    }

    #[test]
    fn the_titles_samplers_are_distinct() {
        let distinct: std::collections::HashSet<_> = TITLE.iter().collect();
        assert_eq!(distinct.len(), TITLE.len());
    }

    /// A blob written by larp 1.2.2 to 1.2.6-rc.1 was named by
    /// `"sampler places"` and the places alone. With the [`GENERATION`] after
    /// the tag, the same root signature names another blob, so those are
    /// never read; a blob with no static samplers keeps its name.
    #[test]
    fn generation_passes_over_earlier_blobs() {
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        for place in [0u32, 1, 7, 24] {
            let before = [b"sampler places".as_slice(), &place.to_le_bytes()].concat();
            let now = encode(&[(place, None)]);
            assert_eq!(now, [b"sampler places".as_slice(), &GENERATION.to_le_bytes(), &place.to_le_bytes()].concat());
            assert_ne!(now, before);
            assert_ne!(named(&now), named(&before));
        }
        let two = encode(&[(3, None), (5, None)]);
        assert_ne!(two, [b"sampler places".as_slice(), &3u32.to_le_bytes(), &5u32.to_le_bytes()].concat());
        assert_eq!(encode(&[(3, Some(9))]).len(), 14 + 4 + 4 + 16);
        assert!(encode(&[]).is_empty());
        assert_eq!(named(&encode(&[])), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    /// Pure lookup on the immutable primed [`TITLE`] table: every listed
    /// sampler gets its index after [`GENERATION`]; an unlisted sampler gets a
    /// run-local nonce without mutating any table or calling D3D12; no
    /// samplers, no bytes.
    #[test]
    fn places_lookup_encodes_title_and_unlisted_with_generation() {
        use std::cell::Cell;
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        let tag = |places: &[u32]| {
            let mut bytes = b"sampler places".to_vec();
            bytes.extend(GENERATION.to_le_bytes());
            places.iter().for_each(|p| bytes.extend(p.to_le_bytes()));
            bytes
        };
        let run_id = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;
        let runs = Cell::new(0);
        let run = || {
            runs.set(runs.get() + 1);
            run_id
        };

        for (i, w) in TITLE.iter().enumerate() {
            let now = places_for(PrimeOutcome::Primed, &[sampler(w)], run);
            let before = [b"sampler places".as_slice(), &(i as u32).to_le_bytes()].concat();
            assert_eq!(now, tag(&[i as u32]));
            assert_ne!(now, before);
            assert_ne!(named(&now), named(&before));
        }
        let two = places_for(PrimeOutcome::Primed, &[sampler(&TITLE[3]), sampler(&TITLE[5])], run);
        assert_eq!(two, tag(&[3, 5]));
        assert_ne!(
            named(&two),
            named(&[b"sampler places".as_slice(), &3u32.to_le_bytes(), &5u32.to_le_bytes()].concat())
        );
        assert_eq!(runs.get(), 0);

        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let first = places_for(PrimeOutcome::Primed, &[sampler(&TITLE[2]), sampler(&other)], run);
        let mut own = tag(&[2, UNLISTED_PLACE]);
        own.extend(run_id.to_le_bytes());
        assert_eq!(first, own);
        assert_eq!(runs.get(), 1);
        let again = places_for(PrimeOutcome::Primed, &[sampler(&TITLE[2]), sampler(&other)], run);
        assert_eq!(again, first);
        assert_eq!(runs.get(), 2);

        let none = places_for(PrimeOutcome::Primed, &[], run);
        assert!(none.is_empty());
        assert_eq!(runs.get(), 2);
        assert_eq!(named(&none), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    /// A failed prime or unknown vendor (`PrimeOutcome::RunOnly`) fails closed
    /// with a run-local nonce that never matches a legacy pre-generation blob
    /// name (nor an empty non-NVIDIA suffix) and never reuses across runs.
    #[test]
    fn unknown_vendor_or_failed_prime_fails_closed_with_run_local_key() {
        use std::cell::Cell;
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        let runs = Cell::new(0);
        let key_run1 = places_for(PrimeOutcome::RunOnly, &[sampler(&TITLE[0])], || {
            runs.set(runs.get() + 1);
            0x1111_2222_3333_4444_5555_6666_7777_8888u128
        });
        let key_run2 = places_for(PrimeOutcome::RunOnly, &[sampler(&TITLE[0])], || {
            runs.set(runs.get() + 1);
            0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000u128
        });
        assert_eq!(runs.get(), 2);
        assert!(!key_run1.is_empty());
        assert_ne!(key_run1, key_run2, "different runs never share a RunOnly blob name");
        let legacy_no_places = super::super::blobs::name("compute", root, &[b"code"], "");
        let legacy_pre_gen = [b"sampler places".as_slice(), &0u32.to_le_bytes()].concat();
        assert_ne!(named(&key_run1), legacy_no_places, "must not match empty/non-NVIDIA blob name");
        assert_ne!(named(&key_run1), named(&legacy_pre_gen), "must not match legacy pre-generation blob name");
        // Non-NVIDIA / Wine (`NotNeeded`) still returns empty bytes.
        assert!(places_for(PrimeOutcome::NotNeeded, &[sampler(&TITLE[0])], || unreachable!()).is_empty());
    }

    /// Needs an NVIDIA card on native Windows, where [`prime`] makes the
    /// list: every listed sampler is accepted and has its index as its place;
    /// one not listed gets a name of this run's own. Skipped elsewhere.
    #[test]
    #[ignore = "needs an NVIDIA card on native Windows"]
    fn places_are_the_lists() {
        let _host = crate::host::host().expect("a device");
        if crate::host::on_wine() || STATE.get().is_none_or(|s| s.outcome == PrimeOutcome::NotNeeded) {
            assert_eq!(identity(), b"unordered");
            eprintln!("not NVIDIA on native Windows, static samplers are not primed; skipped");
            return;
        }
        assert_eq!(identity(), b"title places");
        let _ = take_run_own();
        for (i, w) in TITLE.iter().enumerate() {
            let name = places(&[sampler(w)]);
            assert_eq!(
                name,
                [b"sampler places".as_slice(), &GENERATION.to_le_bytes(), &(i as u32).to_le_bytes()].concat()
            );
            assert!(!take_run_own(), "a listed sampler's place is every run's");
        }
        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let name = places(&[sampler(&other)]);
        assert_eq!(name.len(), 14 + 4 + 4 + 16);
        assert!(take_run_own(), "one not listed has this run's own");
        assert!(!take_run_own(), "taken");
        assert_eq!(name, places(&[sampler(&other)]));
        assert!(take_run_own());
        assert!(places(&[]).is_empty());
        assert!(!take_run_own());
        // Unlisted samplers leave the identity as it was.
        assert_eq!(identity(), b"title places");
    }
}
