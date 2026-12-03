//! Architecture-specific execution policies backing `plan_universal_placement`:
//! - `plan_cpu_only`: clean `-ngl 0`, zero GPU/P3 flags.
//! - `plan_unknown_upstream`: safe `--fit on --fit-target <reserve>` fallback for future architectures.
//! - `plan_embedding`: dedicated embedding models (`--embeddings --pooling <default>`).
//! - `plan_dense_or_hybrid`: Full GPU or exact per-layer Partial GPU `-ngl k` for Dense, SWA, Hybrid-SSM, Pure-SSM.
//! - `plan_hetero_moe`: preserves v2.2.1 proven MoE wins + fixes the `mmproj -> p3buf=1 -> mmap` cascade bug.

use std::collections::BTreeSet;

use crate::gguf::GgufLayout;

use super::{
    cuda_runtime_and_compute_mib, kv_bytes_per_elem, resolve_avail_ram, resolve_reserve_mib,
    resolve_simd, round1, KvPlacement, MmprojPlacement, PlacementMode, PlacementPlan,
    RecurrentStatePlacement, UniversalPlanRequest, CPU_REPACK_MIN_FREE_RAM_MIB,
    GPU_MOE_COMPUTE_OVERHEAD_MIB, MMPROJ_RUNTIME_OVERHEAD_MIB,
};

pub const LLM_FFN_EXPS_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

fn effective_mmproj_vram(req: &UniversalPlanRequest<'_>) -> f64 {
    if req.vision_enabled && req.mmproj_size_mib > 0.0 {
        req.mmproj_size_mib + MMPROJ_RUNTIME_OVERHEAD_MIB
    } else {
        0.0
    }
}

fn decide_mmproj_gate(
    req: &UniversalPlanRequest<'_>,
    available_surplus_vram_mib: f64,
    cpu_only: bool,
) -> (MmprojPlacement, bool, f64) {
    if !req.vision_enabled || req.mmproj_size_mib <= 0.0 {
        return (MmprojPlacement::Disabled, false, 0.0);
    }
    if cpu_only {
        return (MmprojPlacement::CpuFallback, true, 0.0);
    }
    if let Some(explicit_no_offload) = req.explicit_no_mmproj_offload {
        return if explicit_no_offload {
            (MmprojPlacement::CpuFallback, true, 0.0)
        } else {
            (MmprojPlacement::Gpu, false, effective_mmproj_vram(req))
        };
    }
    let need = effective_mmproj_vram(req);
    if need <= available_surplus_vram_mib {
        (MmprojPlacement::Gpu, false, need)
    } else {
        (MmprojPlacement::CpuFallback, true, 0.0)
    }
}

fn resolve_dense_load_mode(
    layout: Option<&GgufLayout>,
    host_weights_mib: f64,
    req: &UniversalPlanRequest<'_>,
) -> (Option<String>, bool, &'static str) {
    let (simd_ok, is_neon_only) = resolve_simd(req);
    let repack_ratio = layout
        .map(|l| l.capabilities.quants.dense_repackable_ratio(is_neon_only))
        .unwrap_or(0.0);
    let repack_eligible = simd_ok && repack_ratio >= 0.70;
    let avail_ram = resolve_avail_ram(req);
    let ram_ok = avail_ram
        .map(|r| (r - host_weights_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB)
        .unwrap_or(false);

    match req.explicit_load_mode {
        Some(m) if m != "auto" => {
            let nh = req
                .explicit_no_host
                .unwrap_or(m == "none" && repack_eligible);
            (Some(m.to_string()), nh, "explicit_load_mode")
        }
        _ if req.allow_dense_repack_in_safe
            && repack_eligible
            && ram_ok
            && req.profile != "coexist"
            && host_weights_mib > 64.0 =>
        {
            (
                Some("none".into()),
                req.explicit_no_host.unwrap_or(true),
                "dense_cpu_repack",
            )
        }
        _ => (
            Some("mmap".into()),
            req.explicit_no_host.unwrap_or(false),
            "mmap",
        ),
    }
}

pub fn plan_cpu_only(layout: Option<&GgufLayout>, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = layout.map(|l| &l.capabilities);
    let total_layers = layout.map(|l| l.block_count).unwrap_or(0);
    let total_mib = caps
        .map(|c| c.total_weight_mib)
        .or_else(|| layout.map(|l| l.non_moe_mib + l.moe_total_mib))
        .unwrap_or(0.0);
    let bpe = kv_bytes_per_elem(req.kv_cache_type);
    let kv_mib = caps
        .map(|c| c.kv_cache_mib(req.num_ctx, bpe))
        .unwrap_or(0.0);
    let rec_mib = caps
        .map(|c| c.recurrent_state_mib(req.n_seq_max))
        .unwrap_or(0.0);
    let has_attn = caps.map(|c| c.has_attention()).unwrap_or(true);
    let has_rec = caps.map(|c| c.has_recurrent()).unwrap_or(false);
    let (load_mode, no_host, lm_reason) = resolve_dense_load_mode(layout, total_mib, req);
    let (mmproj_placement, no_mmproj_offload, _) = decide_mmproj_gate(req, 0.0, true);

    PlacementPlan {
        mode: PlacementMode::CpuOnly,
        architecture_class: caps
            .map(|c| c.architecture_class_label())
            .unwrap_or_else(|| "Unknown".into()),
        profile: req.profile.to_string(),
        n_gpu_layers: 0,
        total_layers,
        use_upstream_fit: false,
        fit_target_mib: None,
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: layout.map(|l| l.moe_layers_mib.len()).unwrap_or(0),
        tensor_overrides: Vec::new(),
        kv_placement: if has_attn {
            KvPlacement::Cpu
        } else {
            KvPlacement::NotApplicable
        },
        kv_offload: true, // irrelevant at -ngl 0; avoids unnecessary -nkvo flag
        recurrent_state_placement: if has_rec {
            RecurrentStatePlacement::Cpu
        } else {
            RecurrentStatePlacement::NotApplicable
        },
        rs_gpu_opt: has_rec.then_some(false),
        mmproj_placement,
        no_mmproj_offload,
        p3_enabled: false,
        p3_buffers: 0,
        use_libargus_auto: false,
        embeddings_only: caps.map(|c| c.embedding.is_embedding_only).unwrap_or(false),
        default_pooling: caps
            .filter(|c| c.embedding.is_embedding_only)
            .map(|c| c.embedding.default_pooling.clone()),
        load_mode,
        no_host,
        vram_reserve_mib: 0.0,
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: 0.0,
        estimated_idle_vram_mib: 0.0,
        estimated_peak_prefill_vram_mib: 0.0,
        remaining_idle_vram_mib: round1(req.free_vram_mib),
        remaining_prefill_vram_mib: round1(req.free_vram_mib),
        host_weights_mib: round1(total_mib),
        reason: format!("cpu_only,ngl=0,{lm_reason}"),
    }
}

pub fn plan_unknown_upstream(
    layout: Option<&GgufLayout>,
    req: &UniversalPlanRequest<'_>,
) -> PlacementPlan {
    let reserve = resolve_reserve_mib(req);
    let total_layers = layout.map(|l| l.block_count).unwrap_or(0);
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, (req.free_vram_mib * 0.25).max(0.0), false);

    PlacementPlan {
        mode: PlacementMode::UnknownUpstreamFit,
        architecture_class: "Unknown-Upstream".into(),
        profile: req.profile.to_string(),
        n_gpu_layers: -1,
        total_layers,
        use_upstream_fit: true,
        fit_target_mib: Some(reserve.round().max(256.0) as u32),
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: 0,
        tensor_overrides: Vec::new(),
        kv_placement: KvPlacement::Gpu,
        kv_offload: true,
        recurrent_state_placement: RecurrentStatePlacement::NotApplicable,
        rs_gpu_opt: None,
        mmproj_placement,
        no_mmproj_offload,
        p3_enabled: false,
        p3_buffers: 0,
        use_libargus_auto: false,
        embeddings_only: false,
        default_pooling: None,
        load_mode: Some("mmap".into()),
        no_host: false,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: 0.0,
        recurrent_state_mib: 0.0,
        base_vram_mib: round1(mmproj_used),
        estimated_idle_vram_mib: round1(mmproj_used),
        estimated_peak_prefill_vram_mib: round1(mmproj_used),
        remaining_idle_vram_mib: round1(req.free_vram_mib - mmproj_used),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - mmproj_used),
        host_weights_mib: 0.0,
        reason: format!(
            "unknown_arch_upstream_fit,target_mib={}",
            reserve.round() as u32
        ),
    }
}

pub fn plan_embedding(
    layout: &GgufLayout,
    req: &UniversalPlanRequest<'_>,
    force_cpu: bool,
) -> PlacementPlan {
    if force_cpu {
        return plan_cpu_only(Some(layout), req);
    }
    let caps = &layout.capabilities;
    let reserve = resolve_reserve_mib(req);
    let runtime_mib = 180.0;
    let needed_vram = caps.total_weight_mib + runtime_mib + reserve + req.extra_vram_mib.max(0.0);
    let pooling = if caps.embedding.default_pooling == "none" {
        "mean".to_string()
    } else {
        caps.embedding.default_pooling.clone()
    };

    if needed_vram <= req.free_vram_mib {
        let idle = caps.total_weight_mib + runtime_mib + req.extra_vram_mib.max(0.0);
        PlacementPlan {
            mode: PlacementMode::FullGpu,
            architecture_class: "Embedding".into(),
            profile: req.profile.to_string(),
            n_gpu_layers: (layout.block_count as i32) + 1,
            total_layers: layout.block_count,
            use_upstream_fit: false,
            fit_target_mib: None,
            n_cpu_moe: None,
            emit_cpu_moe_flag: false,
            gpu_moe_layers: 0,
            total_moe_layers: 0,
            tensor_overrides: Vec::new(),
            kv_placement: KvPlacement::NotApplicable,
            kv_offload: true,
            recurrent_state_placement: RecurrentStatePlacement::NotApplicable,
            rs_gpu_opt: None,
            mmproj_placement: MmprojPlacement::Disabled,
            no_mmproj_offload: false,
            p3_enabled: false,
            p3_buffers: 0,
            use_libargus_auto: false,
            embeddings_only: true,
            default_pooling: Some(pooling),
            load_mode: Some("mmap".into()),
            no_host: false,
            vram_reserve_mib: round1(reserve),
            kv_cache_mib: 0.0,
            recurrent_state_mib: 0.0,
            base_vram_mib: round1(idle),
            estimated_idle_vram_mib: round1(idle),
            estimated_peak_prefill_vram_mib: round1(idle),
            remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
            remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
            host_weights_mib: 0.0,
            reason: "embedding_full_gpu".into(),
        }
    } else {
        plan_cpu_only(Some(layout), req)
    }
}

/// Dense, Dense+SWA, Hybrid-Recurrent-Dense, and Pure-SSM placement (Full GPU or exact Partial `-ngl k`).
pub fn plan_dense_or_hybrid(layout: &GgufLayout, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = &layout.capabilities;
    let reserve = resolve_reserve_mib(req);
    let bpe = kv_bytes_per_elem(req.kv_cache_type);
    let has_attn = caps.has_attention();
    let has_rec = caps.has_recurrent();
    let kv_mib = caps.kv_cache_mib(req.num_ctx, bpe);
    let rec_mib = caps.recurrent_state_mib(req.n_seq_max);
    let runtime_mib =
        cuda_runtime_and_compute_mib(req.num_ctx, false, caps.structure.has_loop_layers);
    let n_layers = layout.block_count;

    // In llama.cpp, `token_embd` stays on CPU when separate `output.weight` exists;
    // when tied (no `output.weight`), `token_embd` acts as lm_head on GPU when ngl > 0.
    let lm_head_gpu_mib = if caps.structure.has_output_weight {
        caps.lm_head_mib
    } else {
        caps.embd_mib
    };
    let all_layers_mib: f64 = if !caps.layers.is_empty() {
        caps.layers.iter().map(|l| l.total_mib()).sum()
    } else {
        (layout.gpu_non_moe_mib - lm_head_gpu_mib).max(0.0)
    };

    let budget_for_model = (req.free_vram_mib - reserve - req.extra_vram_mib.max(0.0)).max(0.0);

    // 1. Check Full GPU residency first (all layers + lm_head + KV + recurrent state + runtime).
    let full_gpu_need = runtime_mib + lm_head_gpu_mib + all_layers_mib + kv_mib + rec_mib;
    let explicit_ngl = req.explicit_n_gpu_layers;
    let force_full = explicit_ngl.is_some_and(|n| n >= (n_layers as i32));

    if (explicit_ngl.is_none() && full_gpu_need <= budget_for_model) || force_full {
        let surplus = (budget_for_model - full_gpu_need).max(0.0);
        let (mmproj_placement, no_mmproj_offload, mmproj_used) =
            decide_mmproj_gate(req, surplus, false);
        let idle = full_gpu_need + req.extra_vram_mib.max(0.0) + mmproj_used;
        let host_mib = if caps.structure.has_output_weight {
            caps.embd_mib
        } else {
            0.0
        };
        return PlacementPlan {
            mode: PlacementMode::FullGpu,
            architecture_class: caps.architecture_class_label(),
            profile: req.profile.to_string(),
            n_gpu_layers: (n_layers as i32) + 1,
            total_layers: n_layers,
            use_upstream_fit: false,
            fit_target_mib: None,
            n_cpu_moe: None,
            emit_cpu_moe_flag: false,
            gpu_moe_layers: 0,
            total_moe_layers: 0,
            tensor_overrides: Vec::new(),
            kv_placement: if has_attn {
                KvPlacement::Gpu
            } else {
                KvPlacement::NotApplicable
            },
            kv_offload: true,
            recurrent_state_placement: if has_rec {
                RecurrentStatePlacement::Gpu
            } else {
                RecurrentStatePlacement::NotApplicable
            },
            rs_gpu_opt: has_rec.then_some(true),
            mmproj_placement,
            no_mmproj_offload,
            p3_enabled: false,
            p3_buffers: 0,
            use_libargus_auto: false,
            embeddings_only: false,
            default_pooling: None,
            load_mode: Some("mmap".into()),
            no_host: false,
            vram_reserve_mib: round1(reserve),
            kv_cache_mib: round1(kv_mib),
            recurrent_state_mib: round1(rec_mib),
            base_vram_mib: round1(idle),
            estimated_idle_vram_mib: round1(idle),
            estimated_peak_prefill_vram_mib: round1(idle),
            remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
            remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
            host_weights_mib: round1(host_mib),
            reason: format!(
                "full_gpu,ngl={}/{},mmproj={:?}",
                n_layers + 1,
                n_layers,
                mmproj_placement
            ),
        };
    }

    // 2. Partial GPU offload (`-ngl k`): pack highest-ROI fixed state + lm_head + last `k` layers.
    let rs_on_gpu = has_rec && (runtime_mib + rec_mib + lm_head_gpu_mib <= budget_for_model);
    let rs_vram = if rs_on_gpu { rec_mib } else { 0.0 };

    // Decide KV placement: GPU if it leaves meaningful room for layers, else tiered host mirror (-nkvo) when libargus available.
    let use_kv_offload = match req.kv_offload {
        Some(ex) => ex,
        None if !has_attn => true,
        None => {
            let fixed_with_gpu_kv = runtime_mib + lm_head_gpu_mib + rs_vram + kv_mib;
            let avg_layer_mib = if n_layers > 0 {
                all_layers_mib / (n_layers as f64)
            } else {
                128.0
            };
            // Keep KV on GPU if at least 2 transformer layers still fit alongside it, OR if KV is small (<256 MiB).
            kv_mib < 256.0 || (fixed_with_gpu_kv + 2.0 * avg_layer_mib <= budget_for_model)
        }
    };
    let kv_vram = if has_attn && use_kv_offload {
        kv_mib
    } else {
        0.0
    };

    // Account for per-layer KV share if partial layers + GPU KV: llama.cpp puts KV for all attn layers on GPU when kv_offload=true.
    let fixed_vram = runtime_mib + lm_head_gpu_mib + rs_vram + kv_vram;
    let layer_budget = (budget_for_model - fixed_vram).max(0.0);

    // llama.cpp `-ngl k` offloads the LAST `k` layers `[n_layers - k .. n_layers)`.
    let mut k_layers = 0usize;
    let mut layers_vram_mib = 0.0;
    if let Some(ex_k) = explicit_ngl.filter(|&v| v > 0) {
        let clamped = (ex_k as usize).min(n_layers);
        for il in (n_layers - clamped)..n_layers {
            layers_vram_mib += caps
                .layers
                .get(il)
                .map(|l| l.total_mib())
                .unwrap_or(all_layers_mib / (n_layers.max(1) as f64));
        }
        k_layers = clamped;
    } else if n_layers > 0 && layer_budget > 0.0 {
        for il in (0..n_layers).rev() {
            let l_mib = caps
                .layers
                .get(il)
                .map(|l| l.total_mib())
                .unwrap_or(all_layers_mib / (n_layers as f64));
            if layers_vram_mib + l_mib <= layer_budget {
                layers_vram_mib += l_mib;
                k_layers += 1;
            } else {
                break;
            }
        }
    }

    if k_layers == 0 && explicit_ngl.is_none() {
        return plan_cpu_only(Some(layout), req);
    }

    let host_layers_mib = (all_layers_mib - layers_vram_mib).max(0.0)
        + if caps.structure.has_output_weight {
            caps.embd_mib
        } else {
            0.0
        };
    let used_before_mmproj = fixed_vram + layers_vram_mib;
    let surplus_for_mmproj = (budget_for_model - used_before_mmproj).max(0.0);
    // Vision protection gate: mmproj goes on GPU ONLY if it fits in remaining headroom without reducing `-ngl k`!
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, surplus_for_mmproj, false);

    let (load_mode, no_host, lm_reason) =
        resolve_dense_load_mode(Some(layout), host_layers_mib, req);
    let idle = used_before_mmproj + req.extra_vram_mib.max(0.0) + mmproj_used;
    let kv_placement = if !has_attn {
        KvPlacement::NotApplicable
    } else if use_kv_offload {
        KvPlacement::Gpu
    } else if req.has_libargus {
        KvPlacement::TieredHostMirror
    } else {
        KvPlacement::Cpu
    };
    let use_libargus_auto = req.has_libargus && kv_placement == KvPlacement::TieredHostMirror;

    PlacementPlan {
        mode: PlacementMode::PartialGpu,
        architecture_class: caps.architecture_class_label(),
        profile: req.profile.to_string(),
        n_gpu_layers: k_layers as i32,
        total_layers: n_layers,
        use_upstream_fit: false,
        fit_target_mib: None,
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: 0,
        tensor_overrides: Vec::new(),
        kv_placement,
        kv_offload: use_kv_offload,
        recurrent_state_placement: if !has_rec {
            RecurrentStatePlacement::NotApplicable
        } else if rs_on_gpu {
            RecurrentStatePlacement::Gpu
        } else {
            RecurrentStatePlacement::Cpu
        },
        rs_gpu_opt: has_rec.then_some(rs_on_gpu),
        mmproj_placement,
        no_mmproj_offload,
        p3_enabled: false,
        p3_buffers: 0,
        use_libargus_auto,
        embeddings_only: false,
        default_pooling: None,
        load_mode,
        no_host,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: round1(fixed_vram + req.extra_vram_mib.max(0.0) + mmproj_used),
        estimated_idle_vram_mib: round1(idle),
        estimated_peak_prefill_vram_mib: round1(idle),
        remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
        host_weights_mib: round1(host_layers_mib),
        reason: format!(
            "partial_gpu,ngl={k_layers}/{n_layers},{lm_reason},mmproj={:?}",
            mmproj_placement
        ),
    }
}

fn rank_moe_layers_for_gpu(
    moe_layers_mib: &[f64],
    layer_exec_weights: &[u64],
    is_looped: bool,
) -> Vec<usize> {
    if is_looped {
        let mut indices: Vec<usize> = moe_layers_mib
            .iter()
            .enumerate()
            .filter(|(_, &sz)| sz > 0.0)
            .map(|(il, _)| il)
            .collect();
        indices.sort_by(|&a, &b| {
            let wa = layer_exec_weights.get(a).copied().unwrap_or(1);
            let wb = layer_exec_weights.get(b).copied().unwrap_or(1);
            let roi_a = -(wa as f64 / moe_layers_mib[a]);
            let roi_b = -(wb as f64 / moe_layers_mib[b]);
            roi_a
                .total_cmp(&roi_b)
                .then_with(|| wb.cmp(&wa))
                .then_with(|| a.cmp(&b))
        });
        indices
    } else {
        (0..moe_layers_mib.len())
            .rev()
            .filter(|&il| moe_layers_mib[il] > 0.0)
            .collect()
    }
}

fn fit_gpu_moe_layers(
    moe_layers_mib: &[f64],
    layer_exec_weights: &[u64],
    budget_mib: f64,
    is_looped: bool,
) -> (Option<usize>, Vec<String>, Vec<usize>, f64) {
    if moe_layers_mib.is_empty() {
        return (None, Vec::new(), Vec::new(), 0.0);
    }
    if budget_mib <= 0.0 {
        return (Some(moe_layers_mib.len()), Vec::new(), Vec::new(), 0.0);
    }
    let ranked = rank_moe_layers_for_gpu(moe_layers_mib, layer_exec_weights, is_looped);
    let mut gpu_layers = Vec::new();
    let mut spent = 0.0;
    for il in ranked {
        let extra = moe_layers_mib[il]
            + if gpu_layers.is_empty() {
                GPU_MOE_COMPUTE_OVERHEAD_MIB
            } else {
                0.0
            };
        if spent + extra <= budget_mib {
            spent += extra;
            gpu_layers.push(il);
        } else if !is_looped {
            break;
        }
    }
    if gpu_layers.is_empty() {
        return (Some(moe_layers_mib.len()), Vec::new(), Vec::new(), 0.0);
    }
    if !is_looped {
        return (
            Some(moe_layers_mib.len() - gpu_layers.len()),
            Vec::new(),
            gpu_layers,
            spent,
        );
    }
    let gpu_set: BTreeSet<usize> = gpu_layers.iter().copied().collect();
    let cpu_layers: Vec<usize> = moe_layers_mib
        .iter()
        .enumerate()
        .filter(|(il, &sz)| sz > 0.0 && !gpu_set.contains(il))
        .map(|(il, _)| il)
        .collect();
    if cpu_layers.is_empty() {
        return (Some(0), Vec::new(), gpu_layers, spent);
    }
    let pat = cpu_layers
        .iter()
        .map(|il| il.to_string())
        .collect::<Vec<_>>()
        .join("|");
    (
        Some(0),
        vec![format!("blk\\.({pat}){LLM_FFN_EXPS_REGEX}=CPU")],
        gpu_layers,
        spent,
    )
}

/// Heterogeneous MoE placement preserving all v2.2.1 gains while fixing the `mmproj` cascade bug.
pub fn plan_hetero_moe(layout: &GgufLayout, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = &layout.capabilities;
    let reserve = resolve_reserve_mib(req);
    let is_looped = layout.loop_count > 1 || caps.requires_conservative_ubatch();
    let p3_arena = layout.p3_arena_mib;
    let p3_enabled = req.prefer_p3_prefill && !is_looped && p3_arena > 0.0;
    let p3_slot_mib = if p3_enabled { p3_arena } else { 0.0 };
    let moe_layers = layout.moe_layers_mib.as_slice();
    let default_weights = vec![1u64; moe_layers.len()];
    let weights = if layout.layer_exec_weights.is_empty() {
        default_weights.as_slice()
    } else {
        layout.layer_exec_weights.as_slice()
    };

    let bpe = kv_bytes_per_elem(req.kv_cache_type);
    let kv_elems = (f64::from(req.num_ctx) * (layout.kv_elems_per_token as f64))
        + (layout.swa_kv_elems_fixed as f64);
    let kv_mib = (kv_elems * bpe) / 1_048_576.0;
    let rec_mib = caps.recurrent_state_mib(req.n_seq_max);
    let has_rec = caps.has_recurrent();

    let s2_and_cuda_mib = 250.0;
    let compute_mib = 275.0 + (req.num_ctx.saturating_sub(32_768) as f64) * (40.0 / 32_768.0);
    // Plan core MoE LLM FIRST (excluding mmproj) so mmproj can NEVER knock p3_buffers 2->1 or CPU_REPACK->mmap!
    let base_gpu_kv = layout.gpu_non_moe_mib
        + s2_and_cuda_mib
        + compute_mib
        + rec_mib
        + kv_mib
        + p3_slot_mib
        + req.extra_vram_mib.max(0.0);
    let base_host_kv = layout.gpu_non_moe_mib
        + s2_and_cuda_mib
        + compute_mib
        + rec_mib
        + if p3_enabled {
            kv_mib.max(p3_slot_mib)
        } else {
            kv_mib
        }
        + req.extra_vram_mib.max(0.0);

    let use_kv_offload = if let Some(explicit) = req.kv_offload {
        explicit
    } else if is_looped || !p3_enabled {
        true
    } else {
        let shared_savings = base_gpu_kv - base_host_kv;
        if shared_savings >= 64.0 {
            false
        } else {
            let kv_target = reserve
                + if matches!(req.profile, "balanced" | "prefill") {
                    p3_slot_mib
                } else {
                    0.0
                };
            (base_gpu_kv + kv_target) <= req.free_vram_mib
        }
    };

    let base_vram_no_mmproj = if use_kv_offload {
        base_gpu_kv
    } else {
        base_host_kv
    };
    let headroom = (req.free_vram_mib - base_vram_no_mmproj - reserve).max(0.0);

    let mut n_cpu_moe: Option<usize> = Some(moe_layers.len());
    let mut overrides = Vec::new();
    let mut gpu_moe_list = Vec::new();
    let mut gpu_moe_spent = 0.0;
    let mut p3_buffers: u8 = 1;
    let mut reason_parts = vec![format!("profile={}", req.profile)];

    if req.profile == "coexist" {
        p3_buffers = req.explicit_p3_buffers.unwrap_or(1);
        if p3_buffers == 2 && (!p3_enabled || p3_slot_mib > headroom) {
            p3_buffers = 1;
        }
        reason_parts.push("coexist-cpu-moe".into());
    } else if req.profile == "decode" || (req.profile == "balanced" && is_looped) {
        let (nc, ov, gl, sp) = fit_gpu_moe_layers(moe_layers, weights, headroom, is_looped);
        n_cpu_moe = nc;
        overrides = ov;
        gpu_moe_list = gl;
        gpu_moe_spent = sp;
        let rem_after_moe = (headroom - gpu_moe_spent).max(0.0);
        if req.explicit_p3_buffers == Some(1) || !p3_enabled {
            p3_buffers = 1;
        } else if req.explicit_p3_buffers == Some(2) || rem_after_moe >= p3_slot_mib {
            p3_buffers = if p3_enabled && rem_after_moe >= p3_slot_mib {
                2
            } else {
                1
            };
        }
        reason_parts.push(format!("gpu_moe={},p3buf={p3_buffers}", gpu_moe_list.len()));
    } else {
        let want_p3_2 = p3_enabled && req.explicit_p3_buffers != Some(1) && headroom >= p3_slot_mib;
        p3_buffers = if want_p3_2 { 2 } else { 1 };
        let rem_for_moe = (headroom - if p3_buffers == 2 { p3_slot_mib } else { 0.0 }).max(0.0);
        let (nc, ov, gl, sp) = fit_gpu_moe_layers(moe_layers, weights, rem_for_moe, is_looped);
        n_cpu_moe = nc;
        overrides = ov;
        gpu_moe_list = gl;
        gpu_moe_spent = sp;
        reason_parts.push(format!("p3buf={p3_buffers},gpu_moe={}", gpu_moe_list.len()));
    }

    // VRAM protection gate for mmproj: only place on GPU if it fits in SURPLUS headroom AFTER p3_buffers & GPU MoE layers!
    let surplus_after_llm =
        (headroom - gpu_moe_spent - if p3_buffers == 2 { p3_slot_mib } else { 0.0 }).max(0.0);
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, surplus_after_llm, false);
    if mmproj_placement == MmprojPlacement::CpuFallback {
        reason_parts.push("mmproj_cpu_protected".into());
    }

    let avail_ram = resolve_avail_ram(req);
    let (simd_ok, is_neon_only) = resolve_simd(req);
    let moe_repack_ok = layout.moe_repack_supported(is_neon_only);
    let can_repack = moe_repack_ok
        && simd_ok
        && !moe_layers.is_empty()
        && req.profile != "coexist"
        && avail_ram
            .map(|r| (r - layout.moe_total_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB)
            .unwrap_or(false)
        && (p3_buffers == 2 || req.profile == "decode" || !p3_enabled);

    let (load_mode, no_host) = match req.explicit_load_mode {
        Some(m) if m != "auto" => {
            let nh = req
                .explicit_no_host
                .unwrap_or(m == "none" && moe_repack_ok && simd_ok);
            (Some(m.to_string()), nh)
        }
        _ if can_repack => {
            reason_parts.push(if layout.moe_q4_0 {
                "cpu_repack_q4_0".into()
            } else {
                "cpu_repack_q4_k".into()
            });
            (Some("none".into()), req.explicit_no_host.unwrap_or(true))
        }
        _ => {
            reason_parts.push("mmap".into());
            (Some("mmap".into()), req.explicit_no_host.unwrap_or(false))
        }
    };

    let base_vram = base_vram_no_mmproj + mmproj_used;
    let idle_vram = base_vram + gpu_moe_spent;
    let peak_prefill_vram = idle_vram + if p3_buffers == 2 { p3_slot_mib } else { 0.0 };
    let host_moe_mib = (layout.moe_total_mib - gpu_moe_spent).max(0.0);

    PlacementPlan {
        mode: PlacementMode::HeteroMoe,
        architecture_class: caps.architecture_class_label(),
        profile: req.profile.to_string(),
        n_gpu_layers: req.explicit_n_gpu_layers.unwrap_or(99),
        total_layers: layout.block_count,
        use_upstream_fit: false,
        fit_target_mib: None,
        n_cpu_moe,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: gpu_moe_list.len(),
        total_moe_layers: moe_layers.len(),
        tensor_overrides: overrides,
        kv_placement: if use_kv_offload {
            KvPlacement::Gpu
        } else {
            KvPlacement::TieredHostMirror
        },
        kv_offload: use_kv_offload,
        recurrent_state_placement: if has_rec {
            RecurrentStatePlacement::Gpu
        } else {
            RecurrentStatePlacement::NotApplicable
        },
        rs_gpu_opt: has_rec.then_some(true),
        mmproj_placement,
        no_mmproj_offload,
        p3_enabled,
        p3_buffers,
        use_libargus_auto: req.has_libargus,
        embeddings_only: false,
        default_pooling: None,
        load_mode,
        no_host,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: round1(base_vram),
        estimated_idle_vram_mib: round1(idle_vram),
        estimated_peak_prefill_vram_mib: round1(peak_prefill_vram),
        remaining_idle_vram_mib: round1(req.free_vram_mib - idle_vram),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - peak_prefill_vram),
        host_weights_mib: round1(host_moe_mib),
        reason: reason_parts.join(","),
    }
}
