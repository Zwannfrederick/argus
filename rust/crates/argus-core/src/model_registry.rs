use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::gguf::inspect_gguf_layout;

const EXCLUDED_PREFIXES: &[&str] = &["mmproj-", "mtp-", "dspark-", "dflash-"];
const MIN_MODEL_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalModelInfo {
    pub name: String,
    pub path: String,
    pub size_gib: f64,
    pub architecture: String,
    pub n_layers: usize,
    pub is_moe: bool,
    pub moe_q4_0: bool,
    pub has_vision: bool,
    pub active: bool,
}

/// Find a sibling `mmproj` GGUF matching a vision-capable model, preferring Q8_0 > F16 > BF16.
pub fn match_mmproj_for_model(model_path: &Path) -> Option<String> {
    let parent = model_path.parent()?;
    if !parent.is_dir() {
        return None;
    }
    let low = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = fs::read_dir(parent) {
        let mut items: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        items.sort();
        for p in items {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if p.is_file() && fname.starts_with("mmproj") && fname.ends_with(".gguf") {
                candidates.push(p);
            } else if p.is_dir() && fname.starts_with("mmproj") {
                if let Ok(sub) = fs::read_dir(&p) {
                    let mut sub_items: Vec<PathBuf> = sub.flatten().map(|e| e.path()).collect();
                    sub_items.sort();
                    for sp in sub_items {
                        if sp.is_file()
                            && sp
                                .extension()
                                .and_then(|e| e.to_str())
                                .map(|e| e.eq_ignore_ascii_case("gguf"))
                                .unwrap_or(false)
                        {
                            candidates.push(sp);
                        }
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }

    let keys = [
        "gemma-4-26b",
        "gemma-4-e4b",
        "inkling-2-mini",
        "inkling2",
        "qwen3.6",
        "ui-mate-9b",
    ];
    let mut matched: Vec<PathBuf> = Vec::new();
    for key in keys {
        if low.contains(key) {
            let tok = if key.contains("inkling") {
                "inkling"
            } else if key.contains("qwen3.6") {
                "qwen36"
            } else {
                key
            };
            matched = candidates
                .iter()
                .filter(|p| {
                    let n = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let pn = p
                        .parent()
                        .and_then(|d| d.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    n.contains(tok) || pn.contains(tok)
                })
                .cloned()
                .collect();
            if !matched.is_empty() {
                break;
            }
        }
    }
    if matched.is_empty() {
        return None;
    }

    matched.sort_by_key(|p| {
        let n = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if n.contains("q8_0") {
            0u8
        } else if n.contains("f16") && !n.contains("bf16") {
            1
        } else if n.contains("bf16") {
            2
        } else {
            3
        };
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX);
        (rank, sz)
    });

    matched.first().map(|p| p.to_string_lossy().into_owned())
}

pub fn list_local_models(scan_dirs: &[PathBuf], active_model: Option<&str>) -> Vec<LocalModelInfo> {
    let active_canon = active_model.and_then(|s| {
        if s.trim().is_empty() {
            None
        } else {
            fs::canonicalize(s).ok().or_else(|| Some(PathBuf::from(s)))
        }
    });

    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut items: Vec<LocalModelInfo> = Vec::new();

    for dir in scan_dirs {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();

        for p in paths {
            if !p.is_file() {
                continue;
            }
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !fname.ends_with(".gguf")
                || EXCLUDED_PREFIXES.iter().any(|pre| fname.starts_with(pre))
            {
                continue;
            }
            let Ok(rp) = fs::canonicalize(&p) else {
                continue;
            };
            let Ok(sz) = fs::metadata(&rp).map(|m| m.len()) else {
                continue;
            };
            if sz < MIN_MODEL_BYTES || !seen.insert(rp.clone()) {
                continue;
            }
            let Ok(layout) = inspect_gguf_layout(&rp, false) else {
                continue;
            };
            if layout.is_lora {
                continue;
            }
            let is_active = active_canon.as_ref().map(|a| a == &rp).unwrap_or(false);
            let name = rp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            items.push(LocalModelInfo {
                name,
                path: rp.to_string_lossy().into_owned(),
                size_gib: ((sz as f64 / 1_073_741_824.0) * 100.0).round() / 100.0,
                architecture: if layout.architecture.is_empty() {
                    "unknown".into()
                } else {
                    layout.architecture
                },
                n_layers: layout.block_count,
                is_moe: !layout.moe_layers_mib.is_empty(),
                moe_q4_0: layout.moe_q4_0,
                has_vision: match_mmproj_for_model(&rp).is_some(),
                active: is_active,
            });
        }
    }

    items.sort_by(|a, b| {
        (!a.active).cmp(&(!b.active)).then_with(|| {
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase())
        })
    });
    items
}

pub fn default_model_scan_dirs(repo_root: Option<&Path>, extra: Option<&[String]>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(rr) = repo_root {
        dirs.push(rr.join("scratch/models"));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        dirs.push(home.join("models"));
    }
    if let Some(list) = extra {
        for raw in list {
            if !raw.trim().is_empty() {
                dirs.push(PathBuf::from(raw.trim()));
            }
        }
    }
    dirs
}
