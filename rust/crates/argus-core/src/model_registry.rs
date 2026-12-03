use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::gguf::{inspect_gguf_layout, GgufLayout};

const EXCLUDED_PREFIXES: &[&str] = &["mmproj-", "mtp-", "dspark-", "dflash-"];
/// Allow small dedicated embedding models (~20–90 MiB) while skipping tiny helper files.
const MIN_MODEL_BYTES: u64 = 10 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalModelInfo {
    pub name: String,
    pub path: String,
    pub size_gib: f64,
    pub architecture: String,
    #[serde(default)]
    pub architecture_class: String,
    pub n_layers: usize,
    pub is_moe: bool,
    #[serde(default)]
    pub is_recurrent: bool,
    #[serde(default)]
    pub is_embedding: bool,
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

    let model_tokens = extract_model_family_tokens(&low);
    if model_tokens.is_empty() {
        return None;
    }
    let base_embd_dim = inspect_gguf_layout(model_path, false)
        .ok()
        .map(|l| l.capabilities.structure.embd_dim)
        .filter(|&d| d > 0);

    let scored: Vec<(usize, PathBuf)> = candidates
        .into_iter()
        .filter_map(|p| {
            // Primary signal: when both GGUF headers are real & declare dimensions, reject mismatched clip projection_dim!
            let mut metadata_bonus = 0usize;
            if let Ok(mm_layout) = inspect_gguf_layout(&p, false) {
                let vis = &mm_layout.capabilities.vision;
                if !vis.is_projector_file {
                    return None;
                }
                if let Some(embd) = base_embd_dim {
                    if vis.projection_dim > 0 && vis.projection_dim != embd {
                        return None;
                    }
                    if vis.projection_dim == embd {
                        metadata_bonus = 100;
                    }
                }
            }
            let n = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut cand_tokens = extract_model_family_tokens(&n);
            if p.parent() != Some(parent) {
                if let Some(pn) = p
                    .parent()
                    .and_then(|d| d.file_name())
                    .and_then(|s| s.to_str())
                {
                    cand_tokens.extend(extract_model_family_tokens(&pn.to_ascii_lowercase()));
                }
            }
            if cand_tokens.is_empty() {
                return None;
            }
            // Every family/size token in the candidate mmproj must appear in the target model
            // so e.g. `gemma-4-12B` never false-matches `mmproj-gemma-4-26B`.
            cand_tokens
                .is_subset(&model_tokens)
                .then_some((metadata_bonus + cand_tokens.len(), p))
        })
        .collect();
    if scored.is_empty() {
        return None;
    }
    let best_overlap = scored.iter().map(|(s, _)| *s).max().unwrap_or(0);
    let mut matched: Vec<PathBuf> = scored
        .into_iter()
        .filter(|(s, _)| *s == best_overlap)
        .map(|(_, p)| p)
        .collect();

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

fn extract_model_family_tokens(raw: &str) -> BTreeSet<String> {
    const STOP_TOKENS: &[&str] = &[
        "mmproj",
        "gguf",
        "it",
        "instruct",
        "chat",
        "base",
        "uncensored",
        "heretic",
        "unbound",
        "i1",
        "f16",
        "bf16",
        "f32",
        "q8",
        "q6",
        "q5",
        "q4",
        "q3",
        "q2",
        "0",
        "k",
        "s",
        "m",
        "l",
        "xl",
        "iq4",
        "nl",
        "xs",
        "qat",
        "model",
        "models",
        "scratch",
    ];
    // Collapse decimal version dots between digits (e.g. `3.6` -> `36`, `2.5` -> `25`)
    // generically so dotted and undotted naming schemes match without hardcoding models.
    let bytes = raw.as_bytes();
    let mut normalized = String::with_capacity(raw.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'.'
            && i > 0
            && i + 1 < bytes.len()
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
        {
            continue;
        }
        normalized.push(b as char);
    }
    let mut out = BTreeSet::new();
    for part in normalized.split(|c: char| !c.is_ascii_alphanumeric()) {
        if part.is_empty() || STOP_TOKENS.contains(&part) {
            continue;
        }
        // Skip pure quantization suffixes like q4_k_m split pieces or single letters
        if part.len() == 1 && !part.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        out.insert(part.to_string());
    }
    out
}

pub fn list_local_models(scan_dirs: &[PathBuf], active_model: Option<&str>) -> Vec<LocalModelInfo> {
    list_local_models_with_inspector(scan_dirs, active_model, |p| {
        inspect_gguf_layout(p, false).ok()
    })
}

pub fn list_local_models_with_inspector<F>(
    scan_dirs: &[PathBuf],
    active_model: Option<&str>,
    mut inspect: F,
) -> Vec<LocalModelInfo>
where
    F: FnMut(&Path) -> Option<GgufLayout>,
{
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
            let Some(layout) = inspect(&rp) else {
                continue;
            };
            if layout.is_lora || layout.capabilities.vision.is_projector_file {
                continue;
            }
            let is_active = active_canon.as_ref().map(|a| a == &rp).unwrap_or(false);
            let name = rp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let architecture_class = layout.capabilities.architecture_class_label();
            let is_recurrent = layout.capabilities.has_recurrent();
            let is_embedding = layout.capabilities.embedding.is_embedding_only;
            let is_moe = layout.capabilities.has_routed_moe() || !layout.moe_layers_mib.is_empty();
            items.push(LocalModelInfo {
                name,
                path: rp.to_string_lossy().into_owned(),
                size_gib: ((sz as f64 / 1_073_741_824.0) * 100.0).round() / 100.0,
                architecture: if layout.architecture.is_empty() {
                    "unknown".into()
                } else {
                    layout.architecture
                },
                architecture_class,
                n_layers: layout.block_count,
                is_moe,
                is_recurrent,
                is_embedding,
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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn match_mmproj_handles_arbitrary_families_subdirs_and_rejects_wrong_sizes() {
        let tmp = TempDir::new().unwrap();
        let d = tmp.path();
        fs::write(d.join("gemma-4-26B_q4_0-it.gguf"), b"x").unwrap();
        fs::write(d.join("gemma-4-E4B-it-Q4_K_M.gguf"), b"x").unwrap();
        fs::write(d.join("gemma-4-12B-it-Q4_K_M.gguf"), b"x").unwrap();
        fs::write(d.join("Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf"), b"x").unwrap();
        fs::write(
            d.join("Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf"),
            b"x",
        )
        .unwrap();
        fs::write(d.join("qwen2.5-0.5b-instruct-q4_k_m.gguf"), b"x").unwrap();
        fs::write(d.join("NovaVision-7B-Q4_K_M.gguf"), b"x").unwrap();

        fs::write(d.join("mmproj-gemma-4-26B-BF16.gguf"), b"x").unwrap();
        fs::write(d.join("mmproj-gemma-4-E4B-BF16.gguf"), b"x").unwrap();
        fs::write(d.join("mmproj-Inkling-2-Mini-Q8_0.gguf"), b"x").unwrap();
        fs::write(d.join("mmproj-NovaVision-7B-F16.gguf"), b"x").unwrap();
        fs::write(d.join("mmproj-NovaVision-7B-Q8_0.gguf"), b"x").unwrap();
        let qdir = d.join("mmproj-qwen36");
        fs::create_dir_all(&qdir).unwrap();
        fs::write(qdir.join("mmproj-Qwen3.6-35B-A3B-Q8_0.gguf"), b"x").unwrap();

        assert!(match_mmproj_for_model(&d.join("gemma-4-26B_q4_0-it.gguf"))
            .unwrap()
            .ends_with("mmproj-gemma-4-26B-BF16.gguf"));
        assert!(
            match_mmproj_for_model(&d.join("gemma-4-E4B-it-Q4_K_M.gguf"))
                .unwrap()
                .ends_with("mmproj-gemma-4-E4B-BF16.gguf")
        );
        // Cross-size rejection: 12B must NOT match 26B or E4B mmproj.
        assert!(match_mmproj_for_model(&d.join("gemma-4-12B-it-Q4_K_M.gguf")).is_none());
        assert!(
            match_mmproj_for_model(&d.join("Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf"))
                .unwrap()
                .ends_with("mmproj-Inkling-2-Mini-Q8_0.gguf")
        );
        assert!(match_mmproj_for_model(
            &d.join("Qwen3.6-35B-A3B-uncensored-heretic.i1-Q4_K_S.gguf")
        )
        .unwrap()
        .ends_with("mmproj-Qwen3.6-35B-A3B-Q8_0.gguf"));
        assert!(match_mmproj_for_model(&d.join("qwen2.5-0.5b-instruct-q4_k_m.gguf")).is_none());
        // Brand-new model family not hardcoded anywhere, preferring Q8_0 over F16.
        assert!(match_mmproj_for_model(&d.join("NovaVision-7B-Q4_K_M.gguf"))
            .unwrap()
            .ends_with("mmproj-NovaVision-7B-Q8_0.gguf"));
    }
}
