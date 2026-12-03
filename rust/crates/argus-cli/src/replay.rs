//! Split Train->Eval VRAM expert cache replay simulator and CLI runner.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::replay_trace::{
    analyze_distribution, evaluate_prefetch_markov, r2, r3, r4, read_trace,
    verify_disjoint_prompt_hashes, TraceHeader, TraceRecord, PHASE_DECODE,
};

pub struct ReplayOptions {
    pub train_path: PathBuf,
    pub eval_path: PathBuf,
    pub train_meta: Option<PathBuf>,
    pub eval_meta: Option<PathBuf>,
    pub expert_mib: f64,
    pub profile_json: PathBuf,
    pub budgets_mib: Vec<usize>,
    pub compute_overhead_mib: f64,
    pub out_path: Option<PathBuf>,
}

pub struct ReplaySuiteInput<'a> {
    pub train_hdr: &'a TraceHeader,
    pub train_recs: &'a [TraceRecord],
    pub eval_hdr: &'a TraceHeader,
    pub eval_recs: &'a [TraceRecord],
    pub expert_mib: f64,
    pub baseline_profile: &'a Value,
    pub budgets_mib: &'a [usize],
    pub compute_overhead_mib: f64,
}

#[derive(Debug, Clone)]
struct PolicyStats {
    hit_rate: f64,
    all_k_hit_rate: f64,
    partial_hit_layer_rate: f64,
    promotions_per_tok: f64,
}

fn train_counts(recs: &[TraceRecord], n_layers: usize, n_experts: usize) -> Vec<Vec<u64>> {
    let mut cnt = vec![vec![0u64; n_experts]; n_layers];
    for r in recs {
        if r.phase == PHASE_DECODE && r.layer < n_layers {
            for &e in &r.ids {
                if e >= 0 && (e as usize) < n_experts {
                    cnt[r.layer][e as usize] += 1;
                }
            }
        }
    }
    cnt
}

fn eval_static_set(eval_decode: &[&TraceRecord], pinned: &BTreeSet<(usize, usize)>) -> PolicyStats {
    let (mut total_exp, mut hits, mut steps, mut all_k, mut partial) = (0, 0, 0, 0, 0);
    for r in eval_decode {
        steps += 1;
        let lh = r
            .ids
            .iter()
            .filter(|&&e| e >= 0 && pinned.contains(&(r.layer, e as usize)))
            .count();
        hits += lh;
        total_exp += r.k;
        if lh == r.k {
            all_k += 1;
        } else if lh > 0 {
            partial += 1;
        }
    }
    PolicyStats {
        hit_rate: hits as f64 / total_exp.max(1) as f64,
        all_k_hit_rate: all_k as f64 / steps.max(1) as f64,
        partial_hit_layer_rate: partial as f64 / steps.max(1) as f64,
        promotions_per_tok: 0.0,
    }
}

fn eval_dynamic_lru(
    eval_decode: &[&TraceRecord],
    initial_order: &[(usize, usize)],
    capacity: usize,
    n_layers: usize,
) -> PolicyStats {
    if capacity == 0 {
        return PolicyStats {
            hit_rate: 0.0,
            all_k_hit_rate: 0.0,
            partial_hit_layer_rate: 0.0,
            promotions_per_tok: 0.0,
        };
    }
    let mut key_to_tick: HashMap<(usize, usize), u64> = HashMap::with_capacity(capacity);
    let mut tick_to_key: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    let mut tick: u64 = 0;
    for &key in initial_order.iter().take(capacity).rev() {
        tick += 1;
        key_to_tick.insert(key, tick);
        tick_to_key.insert(tick, key);
    }

    let (mut total_exp, mut hits, mut steps, mut all_k, mut partial, mut promos) =
        (0, 0, 0, 0, 0, 0);
    let mut misses = Vec::with_capacity(16);

    for r in eval_decode {
        steps += 1;
        let mut lh = 0usize;
        misses.clear();
        for &e in &r.ids {
            if e < 0 {
                continue;
            }
            let key = (r.layer, e as usize);
            if let Some(old_t) = key_to_tick.get(&key).copied() {
                lh += 1;
                tick_to_key.remove(&old_t);
                tick += 1;
                key_to_tick.insert(key, tick);
                tick_to_key.insert(tick, key);
            } else {
                misses.push(key);
            }
        }
        for &key in &misses {
            if let Some(old_t) = key_to_tick.get(&key).copied() {
                tick_to_key.remove(&old_t);
            } else if key_to_tick.len() >= capacity {
                if let Some((&oldest_t, &oldest_k)) = tick_to_key.iter().next() {
                    tick_to_key.remove(&oldest_t);
                    key_to_tick.remove(&oldest_k);
                }
            }
            tick += 1;
            key_to_tick.insert(key, tick);
            tick_to_key.insert(tick, key);
            promos += 1;
        }
        hits += lh;
        total_exp += r.k;
        if lh == r.k {
            all_k += 1;
        } else if lh > 0 {
            partial += 1;
        }
    }

    let n_toks = (steps as f64 / n_layers.max(1) as f64).max(1.0);
    PolicyStats {
        hit_rate: hits as f64 / total_exp.max(1) as f64,
        all_k_hit_rate: all_k as f64 / steps.max(1) as f64,
        partial_hit_layer_rate: partial as f64 / steps.max(1) as f64,
        promotions_per_tok: promos as f64 / n_toks,
    }
}

fn eval_dynamic_lfu_hysteresis(
    eval_decode: &[&TraceRecord],
    train_cnt: &[Vec<u64>],
    initial_order: &[(usize, usize)],
    capacity: usize,
    n_layers: usize,
) -> PolicyStats {
    if capacity == 0 {
        return PolicyStats {
            hit_rate: 0.0,
            all_k_hit_rate: 0.0,
            partial_hit_layer_rate: 0.0,
            promotions_per_tok: 0.0,
        };
    }
    const PROMOTE_MARGIN: f64 = 1.25;
    const DECAY: f64 = 0.995;
    let mut scores: HashMap<(usize, usize), f64> = HashMap::new();
    for (l, row) in train_cnt.iter().enumerate() {
        for (e, &c) in row.iter().enumerate() {
            if c > 0 {
                scores.insert((l, e), c as f64 * 0.25);
            }
        }
    }
    let mut resident: BTreeSet<(usize, usize)> =
        initial_order.iter().take(capacity).copied().collect();
    let (mut total_exp, mut hits, mut steps, mut all_k, mut partial, mut promos) =
        (0, 0, 0, 0, 0, 0);
    let mut last_step: Option<u32> = None;
    let mut misses = Vec::with_capacity(16);

    for r in eval_decode {
        if last_step != Some(r.step) {
            last_step = Some(r.step);
            if r.step % 8 == 0 {
                for v in scores.values_mut() {
                    *v *= DECAY;
                }
            }
        }
        steps += 1;
        let mut lh = 0usize;
        misses.clear();
        for &e in &r.ids {
            if e < 0 {
                continue;
            }
            let key = (r.layer, e as usize);
            *scores.entry(key).or_insert(0.0) += 1.0;
            if resident.contains(&key) {
                lh += 1;
            } else {
                misses.push(key);
            }
        }
        for &key in &misses {
            if resident.contains(&key) {
                continue;
            }
            if resident.len() < capacity {
                resident.insert(key);
                promos += 1;
            } else if let Some(&victim) = resident.iter().min_by(|a, b| {
                scores
                    .get(a)
                    .copied()
                    .unwrap_or(0.0)
                    .total_cmp(&scores.get(b).copied().unwrap_or(0.0))
            }) {
                let sk = scores.get(&key).copied().unwrap_or(0.0);
                let sv = scores.get(&victim).copied().unwrap_or(0.0);
                if sk > sv * PROMOTE_MARGIN {
                    resident.remove(&victim);
                    resident.insert(key);
                    promos += 1;
                }
            }
        }
        hits += lh;
        total_exp += r.k;
        if lh == r.k {
            all_k += 1;
        } else if lh > 0 {
            partial += 1;
        }
    }

    let n_toks = (steps as f64 / n_layers.max(1) as f64).max(1.0);
    PolicyStats {
        hit_rate: hits as f64 / total_exp.max(1) as f64,
        all_k_hit_rate: all_k as f64 / steps.max(1) as f64,
        partial_hit_layer_rate: partial as f64 / steps.max(1) as f64,
        promotions_per_tok: promos as f64 / n_toks,
    }
}

struct LatencyBaseline {
    n_layers: usize,
    k: usize,
    expert_mib: f64,
    wall_ms: f64,
    cpu_mmid_compute_ms: f64,
    cpu_fixed_ms: f64,
    gpu_pre_hw_ms: f64,
}

fn estimate_latency_sensitivity(st: &PolicyStats, b: &LatencyBaseline) -> (Value, f64, bool) {
    // Measured PCIe Gen3 x4 H2D bandwidth on RTX 3050 Ti laptop (3.14 GB/s)
    #[allow(clippy::approx_constant)]
    const PCIE_GB_S: f64 = 3.14;
    let expert_bytes = b.expert_mib * 1024.0 * 1024.0;
    let nl = b.n_layers.max(1) as f64;
    let gpu_pre_l = b.gpu_pre_hw_ms / nl;
    let cpu_comp_l = b.cpu_mmid_compute_ms / nl;
    let cpu_fix_l = b.cpu_fixed_ms / nl;
    let base_l = gpu_pre_l.max(cpu_comp_l + cpu_fix_l);
    let non_moe = (b.wall_ms - nl * base_l).max(0.0);
    let h_partial = if st.partial_hit_layer_rate > 1e-6 {
        ((st.hit_rate - st.all_k_hit_rate) / st.partial_hit_layer_rate).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let zero_rate = (1.0 - st.all_k_hit_rate - st.partial_hit_layer_rate).max(0.0);

    let specs = [
        ("optimistic", 140.0, 0.015, 0.00, 0.5),
        ("conservative", 100.0, 0.030, 0.02, 1.0),
        ("pessimistic", 65.0, 0.060, 0.05, 1.5),
    ];
    let mut scenarios = serde_json::Map::new();
    let (mut cons_speedup, mut cons_pos) = (0.0, false);

    for (name, bw, launch, extra_split, pcie_mult) in specs {
        let gpu_ms_exp = (expert_bytes / (bw * 1e9)) * 1000.0;
        let t_all_k = gpu_pre_l + (b.k as f64) * gpu_ms_exp + launch;
        let t_p_cpu = cpu_fix_l + (1.0 - h_partial) * cpu_comp_l;
        let t_p_gpu = gpu_pre_l + (h_partial * b.k as f64) * gpu_ms_exp + launch;
        let t_partial = t_p_cpu.max(t_p_gpu) + extra_split;
        let new_moe = nl
            * (st.all_k_hit_rate * t_all_k
                + st.partial_hit_layer_rate * t_partial
                + zero_rate * base_l);
        let promo_dma =
            st.promotions_per_tok * (expert_bytes / (PCIE_GB_S * 1e9)) * 1000.0 * pcie_mult;
        let new_wall = non_moe + new_moe + promo_dma;
        let delta_ms = b.wall_ms - new_wall;
        let speedup_pct = (delta_ms / b.wall_ms.max(1e-6)) * 100.0;
        if name == "conservative" {
            cons_speedup = r2(speedup_pct);
            cons_pos = delta_ms > 0.0;
        }
        scenarios.insert(
            name.into(),
            json!({
                "params": {
                    "gpu_eff_gb_s": bw,
                    "gpu_launch_ms": launch,
                    "extra_split_ms": extra_split,
                    "pcie_contention": pcie_mult,
                },
                "est_gpu_ms_per_expert": r4(gpu_ms_exp),
                "promo_dma_ms_per_tok": r3(promo_dma),
                "est_new_wall_ms": r3(new_wall),
                "est_delta_ms": r3(delta_ms),
                "est_speedup_pct": r2(speedup_pct),
                "positive_net_gain": delta_ms > 0.0,
            }),
        );
    }

    (
        json!({
            "epistemic_label": "[TAHMİN — ölçülmemiş GPU expert compute & hybrid split maliyeti duyarlılık aralığı]",
            "baseline_decode_wall_ms": r3(b.wall_ms),
            "pcie_gb_s_measured": PCIE_GB_S,
            "scenarios": scenarios,
        }),
        cons_speedup,
        cons_pos,
    )
}

pub fn simulate_replay_suite(inp: ReplaySuiteInput<'_>) -> Result<Value, String> {
    let n_layers = if inp.eval_hdr.n_layers > 0 {
        inp.eval_hdr.n_layers
    } else {
        inp.train_hdr.n_layers
    };
    let n_experts = if inp.eval_hdr.n_experts > 0 {
        inp.eval_hdr.n_experts
    } else {
        inp.train_hdr.n_experts
    };
    let eval_decode: Vec<&TraceRecord> = inp
        .eval_recs
        .iter()
        .filter(|r| r.phase == PHASE_DECODE && r.layer < n_layers)
        .collect();
    if eval_decode.is_empty() {
        return Err("Eval trace içinde decode kaydı yok".into());
    }
    let k_eff = (eval_decode.iter().map(|r| r.k).sum::<usize>() as f64 / eval_decode.len() as f64)
        .round() as usize;

    let train_cnt = train_counts(inp.train_recs, n_layers, n_experts);
    let eval_cnt = train_counts(inp.eval_recs, n_layers, n_experts);

    let mut global_train_order: Vec<(usize, usize)> = (0..n_layers)
        .flat_map(|l| (0..n_experts).map(move |e| (l, e)))
        .collect();
    global_train_order.sort_by(|a, b| {
        train_cnt[b.0][b.1]
            .cmp(&train_cnt[a.0][a.1])
            .then_with(|| a.cmp(b))
    });

    let mut global_eval_order: Vec<(usize, usize)> = (0..n_layers)
        .flat_map(|l| (0..n_experts).map(move |e| (l, e)))
        .collect();
    global_eval_order.sort_by(|a, b| {
        eval_cnt[b.0][b.1]
            .cmp(&eval_cnt[a.0][a.1])
            .then_with(|| a.cmp(b))
    });

    let fget = |k: &str| {
        inp.baseline_profile
            .get(k)
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    };
    let wall_ms = fget("decode_wall_ms");
    let cpu_split_ms = fget("cpu_split_ms");
    let cpu_mmid = inp
        .baseline_profile
        .get("cpu_mmid_compute_ms")
        .and_then(|v| v.as_f64())
        .filter(|&v| v > 0.0)
        .unwrap_or(cpu_split_ms * 0.85);
    let base = LatencyBaseline {
        n_layers,
        k: k_eff,
        expert_mib: inp.expert_mib,
        wall_ms,
        cpu_mmid_compute_ms: cpu_mmid,
        cpu_fixed_ms: (cpu_split_ms - cpu_mmid).max(0.0),
        gpu_pre_hw_ms: fget("gpu_pre_hw_ms"),
    };

    let total_experts_all = n_layers * n_experts;
    let mut by_budget = Vec::new();
    for &gross_mib in inp.budgets_mib {
        let alloc_mib = gross_mib as f64 * 0.08;
        let net_mib = (gross_mib as f64 - inp.compute_overhead_mib - alloc_mib).max(0.0);
        let cap = ((net_mib / inp.expert_mib.max(1e-6)).floor() as usize).min(total_experts_all);

        let pinned_global: BTreeSet<(usize, usize)> =
            global_train_order.iter().take(cap).copied().collect();
        let st_global = eval_static_set(&eval_decode, &pinned_global);

        let per_l_cap = cap / n_layers.max(1);
        let mut pinned_unif = BTreeSet::new();
        for (l, row) in train_cnt.iter().enumerate().take(n_layers) {
            let mut es: Vec<usize> = (0..n_experts).collect();
            es.sort_by(|&a, &b| row[b].cmp(&row[a]).then_with(|| a.cmp(&b)));
            for e in es.into_iter().take(per_l_cap) {
                pinned_unif.insert((l, e));
            }
        }
        let st_unif = eval_static_set(&eval_decode, &pinned_unif);
        let st_lru = eval_dynamic_lru(&eval_decode, &global_train_order, cap, n_layers);
        let st_lfu = eval_dynamic_lfu_hysteresis(
            &eval_decode,
            &train_cnt,
            &global_train_order,
            cap,
            n_layers,
        );
        let pinned_oracle: BTreeSet<(usize, usize)> =
            global_eval_order.iter().take(cap).copied().collect();
        let st_oracle = eval_static_set(&eval_decode, &pinned_oracle);

        let mut policies = serde_json::Map::new();
        for (pname, pstats) in [
            ("static_train_global", &st_global),
            ("static_train_uniform", &st_unif),
            ("dynamic_lru", &st_lru),
            ("dynamic_lfu_hysteresis", &st_lfu),
            ("oracle_eval_upper_bound", &st_oracle),
        ] {
            let (lat, cons_sp, cons_pos) = estimate_latency_sensitivity(pstats, &base);
            policies.insert(
                pname.into(),
                json!({
                    "hit_rate": r4(pstats.hit_rate),
                    "all_k_hit_rate": r4(pstats.all_k_hit_rate),
                    "partial_hit_layer_rate": r4(pstats.partial_hit_layer_rate),
                    "promotions_per_tok": r2(pstats.promotions_per_tok),
                    "latency_model": lat,
                    "conservative_speedup_pct": cons_sp,
                    "conservative_go": pname != "oracle_eval_upper_bound" && cap > 0 && cons_pos && cons_sp >= 15.0,
                }),
            );
        }

        let opp = if gross_mib > 512 {
            "displaces_kv_mirror_and_p3_arena_on_4gb"
        } else if gross_mib >= 256 {
            "tight_on_4gb_reduces_kv_mirror_headroom"
        } else {
            "minimal"
        };

        by_budget.push(json!({
            "gross_budget_mib": gross_mib,
            "gpu_compute_buf_overhead_mib": inp.compute_overhead_mib,
            "allocator_overhead_mib": (alloc_mib * 10.0).round() / 10.0,
            "net_expert_pool_mib": (net_mib * 10.0).round() / 10.0,
            "expert_mib": r3(inp.expert_mib),
            "cached_experts_capacity": cap,
            "cached_fraction_of_model": r4(cap as f64 / total_experts_all.max(1) as f64),
            "fits_on_4gb_rtx3050ti": gross_mib <= 1500,
            "vram_opportunity_cost": opp,
            "policies": policies,
        }));
    }

    let prefetch = evaluate_prefetch_markov(inp.train_recs, inp.eval_recs, n_layers, k_eff);
    Ok(json!({
        "model_fingerprint": inp.eval_hdr.model_fingerprint,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "k_effective": k_eff,
        "expert_mib": r3(inp.expert_mib),
        "train_decode_records": inp.train_recs.iter().filter(|r| r.phase == PHASE_DECODE).count(),
        "eval_decode_records": eval_decode.len(),
        "budgets": by_budget,
        "prefetch_markov_eval": prefetch,
    }))
}

pub fn run_replay(opts: ReplayOptions) -> i32 {
    let (train_hdr, train_recs) = match read_trace(&opts.train_path) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("Train trace hatası: {e}");
            return 1;
        }
    };
    let (eval_hdr, eval_recs) = match read_trace(&opts.eval_path) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("Eval trace hatası: {e}");
            return 1;
        }
    };

    let isolation = match (&opts.train_meta, &opts.eval_meta) {
        (Some(tm), Some(em)) => {
            let load_hashes = |p: &Path| -> Result<Vec<String>, String> {
                let v: Value = serde_json::from_str(
                    &fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?,
                )
                .map_err(|e| format!("{}: {e}", p.display()))?;
                Ok(v.get("prompt_hashes")
                    .and_then(|a| a.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default())
            };
            match (load_hashes(tm), load_hashes(em)) {
                (Ok(th), Ok(eh)) => match verify_disjoint_prompt_hashes(&th, &eh) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("{e}");
                        return 1;
                    }
                },
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!("Meta JSON hatası: {e}");
                    return 1;
                }
            }
        }
        _ => json!({ "verified_disjoint": false, "reason": "meta_not_provided" }),
    };

    let profile: Value = match fs::read_to_string(&opts.profile_json)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
    {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Profil JSON hatası ({}): {e}", opts.profile_json.display());
            return 1;
        }
    };

    let replay = match simulate_replay_suite(ReplaySuiteInput {
        train_hdr: &train_hdr,
        train_recs: &train_recs,
        eval_hdr: &eval_hdr,
        eval_recs: &eval_recs,
        expert_mib: opts.expert_mib,
        baseline_profile: &profile,
        budgets_mib: &opts.budgets_mib,
        compute_overhead_mib: opts.compute_overhead_mib,
    }) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Replay hatası: {e}");
            return 1;
        }
    };

    let report = json!({
        "isolation": isolation,
        "train_distribution": analyze_distribution(&train_hdr, &train_recs),
        "eval_distribution": analyze_distribution(&eval_hdr, &eval_recs),
        "replay": replay,
    });
    let text = serde_json::to_string_pretty(&report).unwrap() + "\n";
    if let Some(ref out) = opts.out_path {
        if let Some(p) = out.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Err(e) = fs::write(out, &text) {
            eprintln!("Çıktı yazılamadı ({}): {e}", out.display());
            return 1;
        }
    } else {
        print!("{text}");
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay_trace::{ENDIAN_MAGIC, HEADER_SIZE, MAGIC, REC_SIZE};
    use tempfile::TempDir;

    fn build_synthetic_trace(
        n_layers: u32,
        n_experts: u32,
        steps: &[(u32, u16, &[i32])],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&ENDIAN_MAGIC.to_le_bytes());
        buf.extend_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf.extend_from_slice(&(REC_SIZE as u32).to_le_bytes());
        buf.extend_from_slice(&n_layers.to_le_bytes());
        buf.extend_from_slice(&n_experts.to_le_bytes());
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1_700_000_000u64.to_le_bytes());
        let mut fp = [0u8; 64];
        fp[..10].copy_from_slice(b"test-model");
        buf.extend_from_slice(&fp);
        buf.extend_from_slice(&[0u8; 16]);
        assert_eq!(buf.len(), HEADER_SIZE);

        for &(step, layer, ids) in steps {
            buf.extend_from_slice(&step.to_le_bytes());
            buf.extend_from_slice(&layer.to_le_bytes());
            buf.push(ids.len() as u8);
            buf.push(PHASE_DECODE);
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.push(0);
            buf.push(0);
            for i in 0..32 {
                let v = ids.get(i).copied().unwrap_or(0);
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn parses_argetrc_v1_rejects_leakage_and_replays_caches() {
        let tmp = TempDir::new().unwrap();
        let tr_path = tmp.path().join("train.bin");
        let ev_path = tmp.path().join("eval.bin");
        let train_bytes = build_synthetic_trace(
            2,
            8,
            &[
                (0, 0, &[0, 1]),
                (0, 1, &[2, 3]),
                (1, 0, &[0, 1]),
                (1, 1, &[2, 3]),
            ],
        );
        let eval_bytes = build_synthetic_trace(2, 8, &[(0, 0, &[0, 1]), (0, 1, &[2, 4])]);
        fs::write(&tr_path, train_bytes).unwrap();
        fs::write(&ev_path, eval_bytes).unwrap();

        let (th, tr) = read_trace(&tr_path).unwrap();
        let (eh, er) = read_trace(&ev_path).unwrap();
        assert_eq!(th.model_fingerprint, "test-model");
        assert_eq!(tr.len(), 4);
        assert_eq!(er.len(), 2);

        assert!(verify_disjoint_prompt_hashes(&["a".into()], &["b".into()]).is_ok());
        assert!(verify_disjoint_prompt_hashes(&["a".into()], &["a".into()]).is_err());

        let prof = json!({
            "decode_wall_ms": 20.0,
            "cpu_split_ms": 10.0,
            "cpu_mmid_compute_ms": 8.5,
            "gpu_pre_hw_ms": 3.0
        });
        let rep = simulate_replay_suite(ReplaySuiteInput {
            train_hdr: &th,
            train_recs: &tr,
            eval_hdr: &eh,
            eval_recs: &er,
            expert_mib: 55.0,
            baseline_profile: &prof,
            budgets_mib: &[512],
            compute_overhead_mib: 240.0,
        })
        .unwrap();
        let hit = rep["budgets"][0]["policies"]["static_train_global"]["hit_rate"]
            .as_f64()
            .unwrap();
        assert!((hit - 0.75).abs() < 1e-6);
    }
}
