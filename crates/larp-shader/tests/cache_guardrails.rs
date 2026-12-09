//! Guardrail tests verifying that `larp_shader::sources()` and
//! `larp_shader::SWITCHES` stay complete as files and env flags are added.
//! Kept in `tests/` (outside `src/`) so editing tests never invalidates the
//! shader cache.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read_dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn sources_covers_every_non_table_shader_rs_file() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    files.sort();

    let included: Vec<&'static str> = larp_shader::sources()
        .iter()
        .chain(larp_shader::scoped_sources())
        .chain(larp_shader::aux_sources())
        .copied()
        .collect();
    let mut missing = Vec::new();

    for file in files {
        let rel = file
            .strip_prefix(&src_root)
            .expect("strip_prefix")
            .to_string_lossy()
            .replace('\\', "/");
        // Per-hash rule data tables are intentionally excluded from `sources()`
        // because each shader's cache key hashes only the rules matching it.
        if rel.starts_with("emit/by_hash/") || rel == "emit/sites/table.rs" {
            continue;
        }
        let content = std::fs::read_to_string(&file).expect("read_to_string");
        if !included.iter().any(|&s| s == content) {
            missing.push(rel);
        }
    }

    assert!(
        missing.is_empty(),
        "larp_shader::sources() is missing source files (add them to src/lib.rs): {missing:?}"
    );
}

#[test]
fn switches_covers_every_larp_env_var_read_by_shader_crate() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);

    let known: BTreeSet<&str> = larp_shader::SWITCHES.iter().copied().collect();
    // Non-translation env vars (DXIL validator DLL path and test-only D3D12/WARP
    // harness knobs) that do not alter translated shader bytes.
    let non_translation: BTreeSet<&str> =
        ["LARP_D3D12_DEBUG", "LARP_DXIL", "LARP_WARP"].into_iter().collect();
    let mut found = BTreeSet::new();

    for file in files {
        let text = std::fs::read_to_string(&file).expect("read_to_string");
        for needle in ["var(\"LARP_", "var_os(\"LARP_"] {
            let mut rest = text.as_str();
            while let Some(pos) = rest.find(needle) {
                let start = pos + needle.len() - "LARP_".len();
                let tail = &rest[start..];
                if let Some(end) = tail.find('"') {
                    found.insert(tail[..end].to_owned());
                    rest = &tail[end + 1..];
                } else {
                    break;
                }
            }
        }
    }

    let missing: Vec<String> = found
        .iter()
        .filter(|name| !known.contains(name.as_str()) && !non_translation.contains(name.as_str()))
        .cloned()
        .collect();
    assert!(
        missing.is_empty(),
        "larp_shader::SWITCHES is missing LARP_* env vars read in crates/larp-shader/src/: {missing:?}"
    );
}
