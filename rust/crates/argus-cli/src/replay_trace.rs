//! Binary `ARGETRC` v1 expert trace reader, SHA-256 prompt-hash disjointness verifier,
//! per-layer distribution statistics, and 1st-order Markov cross-layer predictor.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const HEADER_SIZE: usize = 128;
pub const REC_SIZE: usize = 140;
pub const MAGIC: &[u8; 8] = b"ARGETRC\0";
pub const ENDIAN_MAGIC: u32 = 0x0102_0304;

pub const PHASE_PREFILL: u8 = 1;
pub const PHASE_DECODE: u8 = 2;
pub const PHASE_MIXED: u8 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceHeader {
    pub version: u32,
    pub n_layers: usize,
    pub n_experts: usize,
    pub max_k: usize,
    pub flags: u32,
    pub created_unix_s: u64,
    pub model_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct TraceRecord {
    pub step: u32,
    pub layer: usize,
    pub k: usize,
    pub phase: u8,
    pub _n_tokens_batch: u16,
    pub backend_kind: u8,
    pub _flags: u8,
    pub ids: Vec<i32>,
}

pub(crate) fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
pub(crate) fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
pub(crate) fn r4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

pub fn read_trace(path: &Path) -> Result<(TraceHeader, Vec<TraceRecord>), String> {
    let raw = fs::read(path).map_err(|e| format!("{}: okunamadı ({e})", path.display()))?;
    if raw.len() < HEADER_SIZE {
        return Err(format!(
            "{}: kesik trace ({} < {HEADER_SIZE} bayt)",
            path.display(),
            raw.len()
        ));
    }
    if &raw[0..8] != MAGIC {
        return Err(format!("{}: geçersiz magic", path.display()));
    }
    let version = u32_le(&raw, 8);
    let endian = u32_le(&raw, 12);
    let hbytes = u32_le(&raw, 16) as usize;
    let rbytes = u32_le(&raw, 20) as usize;
    let n_layers = u32_le(&raw, 24) as usize;
    let n_experts = u32_le(&raw, 28) as usize;
    let max_k = u32_le(&raw, 32) as usize;
    let flags = u32_le(&raw, 36);
    let created_unix_s = u64_le(&raw, 40);
    if version != 1 {
        return Err(format!(
            "{}: desteklenmeyen sürüm {version}",
            path.display()
        ));
    }
    if endian != ENDIAN_MAGIC {
        return Err(format!(
            "{}: endian uyuşmazlığı {endian:#x}",
            path.display()
        ));
    }
    if hbytes != HEADER_SIZE || rbytes != REC_SIZE {
        return Err(format!(
            "{}: düzen uyuşmazlığı hdr={hbytes} rec={rbytes}",
            path.display()
        ));
    }
    let fp_slice = &raw[48..112];
    let nul = fp_slice
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(fp_slice.len());
    let model_fingerprint = String::from_utf8_lossy(&fp_slice[..nul]).into_owned();

    let hdr = TraceHeader {
        version,
        n_layers,
        n_experts,
        max_k,
        flags,
        created_unix_s,
        model_fingerprint,
    };

    let n_recs = (raw.len() - HEADER_SIZE) / REC_SIZE;
    let mut recs = Vec::with_capacity(n_recs);
    let mut off = HEADER_SIZE;
    for _ in 0..n_recs {
        let step = u32_le(&raw, off);
        let layer = u16_le(&raw, off + 4) as usize;
        let k = (raw[off + 6] as usize).min(32);
        let phase = raw[off + 7];
        let n_tokens_batch = u16_le(&raw, off + 8);
        let backend_kind = raw[off + 10];
        let rflags = raw[off + 11];
        let mut ids = Vec::with_capacity(k);
        for j in 0..k {
            ids.push(i32_le(&raw, off + 12 + j * 4));
        }
        recs.push(TraceRecord {
            step,
            layer,
            k,
            phase,
            _n_tokens_batch: n_tokens_batch,
            backend_kind,
            _flags: rflags,
            ids,
        });
        off += REC_SIZE;
    }
    Ok((hdr, recs))
}

pub fn verify_disjoint_prompt_hashes(
    train_hashes: &[String],
    eval_hashes: &[String],
) -> Result<Value, String> {
    let tset: BTreeSet<&str> = train_hashes.iter().map(|s| s.as_str()).collect();
    let eset: BTreeSet<&str> = eval_hashes.iter().map(|s| s.as_str()).collect();
    let overlap: Vec<&str> = tset.intersection(&eset).copied().collect();
    if !overlap.is_empty() {
        return Err(format!(
            "Train/Eval prompt sızıntısı: {} ortak SHA-256 ({:?})",
            overlap.len(),
            &overlap[..overlap.len().min(3)]
        ));
    }
    Ok(json!({
        "train_unique_prompts": tset.len(),
        "eval_unique_prompts": eset.len(),
        "overlap_count": 0,
        "verified_disjoint": true,
    }))
}

fn gini(counts: &[u64]) -> f64 {
    let n = counts.len();
    let total: u64 = counts.iter().sum();
    if n == 0 || total == 0 {
        return 0.0;
    }
    let mut s = counts.to_vec();
    s.sort_unstable();
    let num: f64 = s
        .iter()
        .enumerate()
        .map(|(i, &v)| (2 * (i + 1) as i64 - n as i64 - 1) as f64 * v as f64)
        .sum();
    num / (n as f64 * total as f64)
}

pub fn analyze_distribution(hdr: &TraceHeader, recs: &[TraceRecord]) -> Value {
    let decode_recs: Vec<&TraceRecord> = recs.iter().filter(|r| r.phase == PHASE_DECODE).collect();
    let prefill_count = recs.iter().filter(|r| r.phase == PHASE_PREFILL).count();
    let mixed_count = recs.iter().filter(|r| r.phase == PHASE_MIXED).count();
    let cpu_layers: Vec<usize> = decode_recs
        .iter()
        .filter(|r| r.backend_kind == 0)
        .map(|r| r.layer)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let gpu_layers: Vec<usize> = decode_recs
        .iter()
        .filter(|r| r.backend_kind == 1)
        .map(|r| r.layer)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let n_layers = if hdr.n_layers > 0 {
        hdr.n_layers
    } else {
        decode_recs.iter().map(|r| r.layer + 1).max().unwrap_or(0)
    };
    let n_experts = hdr.n_experts;
    let mut layer_counts = vec![vec![0u64; n_experts]; n_layers];
    let mut layer_tokens = vec![0u64; n_layers];
    let mut ks_seen = BTreeSet::new();
    let mut steps_seen = BTreeSet::new();

    for r in &decode_recs {
        if r.layer < n_layers {
            layer_tokens[r.layer] += 1;
            ks_seen.insert(r.k);
            steps_seen.insert(r.step);
            for &eid in &r.ids {
                if eid >= 0 && (eid as usize) < n_experts {
                    layer_counts[r.layer][eid as usize] += 1;
                }
            }
        }
    }

    let top25_n = (n_experts / 4).max(1);
    let top50_n = (n_experts / 2).max(1);
    let h_max = if n_experts > 1 {
        (n_experts as f64).log2()
    } else {
        1.0
    };

    let mut per_layer = Vec::new();
    let (mut entropies, mut ginis) = (Vec::new(), Vec::new());
    let (mut t8, mut t16, mut t32, mut t25p, mut t50p) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (l, cnts) in layer_counts.iter().enumerate() {
        let tot: u64 = cnts.iter().sum();
        if tot == 0 {
            continue;
        }
        let mut sorted_c = cnts.clone();
        sorted_c.sort_unstable_by(|a, b| b.cmp(a));
        let unique_e = cnts.iter().filter(|&&c| c > 0).count();
        let h: f64 = -cnts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / tot as f64;
                p * p.log2()
            })
            .sum::<f64>();
        let h_norm = h / h_max;
        let g = gini(cnts);
        let cov = |n: usize| sorted_c.iter().take(n).sum::<u64>() as f64 / tot as f64;
        let (c8, c16, c32, c25, c50) = (cov(8), cov(16), cov(32), cov(top25_n), cov(top50_n));
        entropies.push(h_norm);
        ginis.push(g);
        t8.push(c8);
        t16.push(c16);
        t32.push(c32);
        t25p.push(c25);
        t50p.push(c50);
        per_layer.push(json!({
            "layer": l,
            "tokens": layer_tokens[l],
            "unique_experts": unique_e,
            "active_frac": r4(unique_e as f64 / n_experts.max(1) as f64),
            "norm_entropy": r4(h_norm),
            "gini": r4(g),
            "top8_cov": r4(c8),
            "top16_cov": r4(c16),
            "top32_cov": r4(c32),
            "top25pct_cov": r4(c25),
            "top50pct_cov": r4(c50),
        }));
    }

    let mean = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            r4(xs.iter().sum::<f64>() / xs.len() as f64)
        }
    };
    let min_e = entropies
        .iter()
        .copied()
        .reduce(f64::min)
        .map(r4)
        .unwrap_or(0.0);
    let max_e = entropies
        .iter()
        .copied()
        .reduce(f64::max)
        .map(r4)
        .unwrap_or(0.0);

    json!({
        "model_fingerprint": hdr.model_fingerprint,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "ks_seen": ks_seen.into_iter().collect::<Vec<_>>(),
        "total_records": recs.len(),
        "decode_records": decode_recs.len(),
        "prefill_records": prefill_count,
        "mixed_records": mixed_count,
        "decode_steps": steps_seen.len(),
        "cpu_layers_observed": cpu_layers,
        "gpu_layers_observed": gpu_layers,
        "summary": {
            "mean_norm_entropy": mean(&entropies),
            "min_norm_entropy": min_e,
            "max_norm_entropy": max_e,
            "mean_gini": mean(&ginis),
            "mean_top8_cov": mean(&t8),
            "mean_top16_cov": mean(&t16),
            "mean_top32_cov": mean(&t32),
            "mean_top25pct_cov": mean(&t25p),
            "mean_top50pct_cov": mean(&t50p),
        },
        "per_layer": per_layer,
    })
}

pub fn evaluate_prefetch_markov(
    train_recs: &[TraceRecord],
    eval_recs: &[TraceRecord],
    n_layers: usize,
    prefetch_k: usize,
) -> Value {
    let mut train_by_step: HashMap<u32, HashMap<usize, &[i32]>> = HashMap::new();
    for r in train_recs {
        if r.phase == PHASE_DECODE && r.layer < n_layers {
            train_by_step
                .entry(r.step)
                .or_default()
                .insert(r.layer, &r.ids);
        }
    }
    let mut trans: Vec<HashMap<i32, HashMap<i32, u64>>> = (0..n_layers.saturating_sub(1))
        .map(|_| HashMap::new())
        .collect();
    let mut layer_marginal: Vec<HashMap<i32, u64>> =
        (0..n_layers).map(|_| HashMap::new()).collect();
    for step_map in train_by_step.values() {
        for (&l, &ids) in step_map {
            for &e in ids {
                *layer_marginal[l].entry(e).or_insert(0) += 1;
            }
            if let Some(&nxt) = step_map.get(&(l + 1)) {
                for &e0 in ids {
                    let row = trans[l].entry(e0).or_default();
                    for &e1 in nxt {
                        *row.entry(e1).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let marginal_sorted: Vec<Vec<(i32, u64)>> = layer_marginal
        .iter()
        .map(|m| {
            let mut v: Vec<(i32, u64)> = m.iter().map(|(&e, &c)| (e, c)).collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            v
        })
        .collect();

    let mut eval_by_step: HashMap<u32, HashMap<usize, &[i32]>> = HashMap::new();
    for r in eval_recs {
        if r.phase == PHASE_DECODE && r.layer < n_layers {
            eval_by_step
                .entry(r.step)
                .or_default()
                .insert(r.layer, &r.ids);
        }
    }

    let (mut markov_hits, mut marginal_hits, mut total_targets) = (0usize, 0usize, 0usize);
    for step_map in eval_by_step.values() {
        for l in 0..n_layers.saturating_sub(1) {
            let (Some(&cur_ids), Some(&nxt_raw)) = (step_map.get(&l), step_map.get(&(l + 1)))
            else {
                continue;
            };
            let nxt_set: BTreeSet<i32> = nxt_raw.iter().copied().collect();
            let mut scores: HashMap<i32, f64> = HashMap::new();
            for &e0 in cur_ids {
                if let Some(row) = trans[l].get(&e0) {
                    for (&dst, &cnt) in row {
                        *scores.entry(dst).or_insert(0.0) += cnt as f64;
                    }
                }
            }
            if scores.len() < prefetch_k {
                for &(eid, cnt) in marginal_sorted[l + 1].iter().take(prefetch_k * 2) {
                    scores.entry(eid).or_insert(cnt as f64 * 1e-6);
                }
            }
            let mut scored: Vec<(i32, f64)> = scores.into_iter().collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let pred_markov: BTreeSet<i32> =
                scored.iter().take(prefetch_k).map(|(e, _)| *e).collect();
            let pred_marg: BTreeSet<i32> = marginal_sorted[l + 1]
                .iter()
                .take(prefetch_k)
                .map(|(e, _)| *e)
                .collect();
            markov_hits += pred_markov.intersection(&nxt_set).count();
            marginal_hits += pred_marg.intersection(&nxt_set).count();
            total_targets += nxt_set.len();
        }
    }

    let denom = total_targets.max(1) as f64;
    json!({
        "prefetch_budget_k": prefetch_k,
        "eval_targets": total_targets,
        "markov_hit_rate": r4(markov_hits as f64 / denom),
        "static_marginal_hit_rate": r4(marginal_hits as f64 / denom),
        "markov_lift_over_static": r4((markov_hits as f64 - marginal_hits as f64) / denom),
    })
}
