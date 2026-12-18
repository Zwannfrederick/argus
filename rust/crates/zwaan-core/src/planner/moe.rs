//! Universal Memory Manager (UMM) MoE placement across R1..R4:
//! - R3 High-VRAM Full-Fit (24-192 GB): FullGpu, n_cpu_moe=0, GPU KV ON, zero P3/host-spill overhead.
//! - R2 Mid/High Partial-Fit (10-24 GB): GPU KV ON when it fits + split-free layer-priority Adaptive
//!   Expert Residency + P3 only for remaining CPU MoE layers.
//! - R1 Constrained Discrete (4-8 GB): Preserves bit-exact v2.3.0 / v2.2.1 proven 4 GB CUDA wins.
//! - R4 Unified UMA (Intel Iris Xe / AMD APU): Disables P3 RAM->RAM copy and S1 host mirror.
//! - Qwen4 Day-0 support: PLE lazy-mode isolation, QSA indexer KV accounting, and VRAM-safe MTP placement.

use std::collections::BTreeSet;

use crate::gguf::GgufLayout;

use super::dense::decide_mmproj_gate;
use super::{
    kv_bytes_per_elem, resolve_avail_ram, resolve_lazy_mode, resolve_p3_chunk_mib,
    resolve_reserve_mib, resolve_simd, round1, BackendExecutionCaps, KvPlacement, MemoryRegime,
    MmprojPlacement, MtpPlacement, PlacementMode, PlacementPlan, RecurrentStatePlacement,
    UniversalPlanRequest, CPU_REPACK_MIN_FREE_RAM_MIB, GPU_MOE_COMPUTE_OVERHEAD_MIB,
    MID_VRAM_REGIME_THRESHOLD_MIB,
};

pub const LLM_FFN_EXPS_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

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

/// Heterogeneous & Full-GPU MoE placement across all VRAM regimes (R1..R4).
pub fn plan_hetero_moe(layout: &GgufLayout, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = &layout.capabilities;
    let exec_caps = BackendExecutionCaps::resolve(
        req.backend_kind,
        req.has_ref_extensions,
        req.is_unified_memory,
    );
    let reserve = resolve_reserve_mib(req);
    let is_looped = layout.loop_count > 1 || caps.requires_conservative_ubatch();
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

    // Sparse-indexer QSA hybrid architectures keep a slimmer non-P3 compute workspace footprint.
    // Driven purely by structural capability (`has_sparse_indexer`), never hardcoded model names.
    let is_qsa_indexed = caps.attention.has_sparse_indexer;
    let s2_and_cuda_mib = if is_qsa_indexed { 150.0 } else { 250.0 };
    let compute_mib = (if is_qsa_indexed { 200.0 } else { 275.0 })
        + (req.num_ctx.saturating_sub(32_768) as f64) * (40.0 / 32_768.0);
    let mtp_active = req.mtp_requested && layout.has_mtp;
    let mtp_non_moe_mib = if mtp_active {
        layout.mtp_non_moe_mib
    } else {
        0.0
    };
    let mtp_moe_mib = if mtp_active { layout.mtp_moe_mib } else { 0.0 };

    // === Regime R3: High-VRAM Full-Fit MoE (zero -nkvo, zero P3 overhead, zero CPU MoE) ===
    let full_fit_vram = layout.gpu_non_moe_mib
        + layout.moe_total_mib
        + GPU_MOE_COMPUTE_OVERHEAD_MIB
        + s2_and_cuda_mib
        + compute_mib
        + rec_mib
        + kv_mib
        + mtp_non_moe_mib
        + mtp_moe_mib
        + req.extra_vram_mib.max(0.0);

    if req.profile != "coexist"
        && req.kv_offload != Some(false)
        && (full_fit_vram + reserve) <= req.free_vram_mib
    {
        let surplus = (req.free_vram_mib - full_fit_vram - reserve).max(0.0);
        let (mmproj_placement, no_mmproj_offload, mmproj_used) =
            decide_mmproj_gate(req, surplus, false);
        let idle = full_fit_vram + mmproj_used;
        let host_mib = if caps.structure.has_output_weight {
            caps.embd_mib
        } else {
            0.0
        };
        let avail_ram = resolve_avail_ram(req);
        let lazy_mode =
            resolve_lazy_mode(Some(layout), avail_ram, host_mib, req.explicit_lazy_mode);
        let regime = if req.is_unified_memory {
            MemoryRegime::R4UnifiedUma
        } else {
            MemoryRegime::R3HighFullFit
        };
        return PlacementPlan {
            mode: PlacementMode::FullGpu,
            memory_regime: regime,
            architecture_class: caps.architecture_class_label(),
            profile: req.profile.to_string(),
            n_gpu_layers: req
                .explicit_n_gpu_layers
                .unwrap_or((layout.block_count as i32) + 1),
            total_layers: layout.block_count,
            use_upstream_fit: false,
            fit_target_mib: None,
            n_cpu_moe: Some(0),
            emit_cpu_moe_flag: false,
            gpu_moe_layers: moe_layers.len(),
            total_moe_layers: moe_layers.len(),
            tensor_overrides: Vec::new(),
            kv_placement: KvPlacement::Gpu,
            kv_offload: true,
            recurrent_state_placement: if has_rec {
                RecurrentStatePlacement::Gpu
            } else {
                RecurrentStatePlacement::NotApplicable
            },
            rs_gpu_opt: has_rec.then_some(true),
            mmproj_placement,
            no_mmproj_offload,
            mtp_placement: if mtp_active {
                MtpPlacement::FullGpu
            } else {
                MtpPlacement::Disabled
            },
            p3_enabled: false,
            p3_buffers: 0,
            p3_chunk_mib: None,
            use_libauto_policy: false,
            embeddings_only: false,
            default_pooling: None,
            load_mode: Some("mmap".into()),
            lazy_mode,
            no_host: false,
            vram_reserve_mib: round1(reserve),
            kv_cache_mib: round1(kv_mib),
            recurrent_state_mib: round1(rec_mib),
            base_vram_mib: round1(idle),
            persistent_vram_mib: round1(idle),
            transient_p3_vram_mib: 0.0,
            estimated_idle_vram_mib: round1(idle),
            estimated_peak_prefill_vram_mib: round1(idle),
            remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
            remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
            host_weights_mib: round1(host_mib),
            resource_budget: Default::default(),
            reason: format!(
                "profile={},full_gpu_moe,{},gpu_moe={}/{},mmproj={:?}",
                req.profile,
                regime.as_str(),
                moe_layers.len(),
                moe_layers.len(),
                mmproj_placement
            ),
        };
    }

    // === Partial-Fit Regimes: R1 (4-8 GB), R2 (10+ GB), R4 (UMA) ===
    let regime = if req.is_unified_memory {
        MemoryRegime::R4UnifiedUma
    } else if req.free_vram_mib >= MID_VRAM_REGIME_THRESHOLD_MIB {
        MemoryRegime::R2MidHighPartial
    } else {
        MemoryRegime::R1ConstrainedDiscrete
    };

    let p3_arena = layout.p3_arena_mib;
    // Capability-driven P3 auto-eligibility: wide PLE/QSA hybrid architectures remain opt-in at
    // runtime (`ARGUS_PREFILL=layers`) until auto-integration gates pass (zero hardcoded model names).
    let arch_supports_p3_auto =
        !caps.structure.has_per_layer_embd && !caps.attention.has_sparse_indexer;
    let severe_ram_psi = req.ram_psi_full_avg10.is_some_and(|v| v >= 20.0)
        || req.ram_psi_some_avg10.is_some_and(|v| v >= 45.0);
    let p3_enabled = req.prefer_p3_prefill
        && exec_caps.supports_p3_async_dma
        && arch_supports_p3_auto
        && !is_looped
        && !severe_ram_psi
        && p3_arena > 0.0;
    let p3_slot_mib = if p3_enabled { p3_arena } else { 0.0 };

    // Plan core MoE LLM FIRST (excluding mmproj and MTP MoE experts) so mmproj / MTP never knock
    // p3_buffers 2->1 or CPU_REPACK->mmap on constrained GPUs.
    let base_gpu_kv = layout.gpu_non_moe_mib
        + mtp_non_moe_mib
        + s2_and_cuda_mib
        + compute_mib
        + rec_mib
        + kv_mib
        + p3_slot_mib
        + req.extra_vram_mib.max(0.0);
    let base_host_kv = layout.gpu_non_moe_mib
        + mtp_non_moe_mib
        + s2_and_cuda_mib
        + compute_mib
        + rec_mib
        + if p3_enabled {
            kv_mib.max(p3_slot_mib)
        } else {
            0.0
        }
        + req.extra_vram_mib.max(0.0);

    let use_kv_offload = if let Some(explicit) = req.kv_offload {
        explicit
    } else if req.is_unified_memory || is_looped || !exec_caps.supports_s1_kv_tier {
        true
    } else if regime == MemoryRegime::R2MidHighPartial
        && (base_gpu_kv + reserve) <= req.free_vram_mib
    {
        // R2 Mid/High VRAM (e.g., 16 GB T4): keep KV on GPU whenever it fits alongside 1 P3 slot + reserve.
        // Physical T4 Qwen4-35B-A3B measurement: ncmoe=16 kv=GPU (13.73 tok/s, 13,447 MiB) beats
        // ncmoe=14 kv=host (12.31 tok/s, 14,271 MiB) by +11.5% decode while saving 824 MiB VRAM.
        true
    } else if !p3_enabled {
        // Non-P3 discrete MoE (e.g., Qwen4 on 4 GB R1): keep KV on GPU when it fits reserve,
        // else spill to S1 tiered host mirror (`-nkvo` + `ARGUS_AUTO=1`).
        (base_gpu_kv + reserve) <= req.free_vram_mib
    } else {
        // R1 Constrained Discrete (4-8 GB) with P3: preserve exact v2.3.0 shared-arena KV decision.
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
    let mut p3_buffers: u8 = if p3_enabled { 1 } else { 0 };
    let mut reason_parts = vec![format!("profile={}", req.profile), regime.as_str().into()];

    if req.profile == "coexist" {
        p3_buffers = if p3_enabled {
            req.explicit_p3_buffers.unwrap_or(1)
        } else {
            0
        };
        if p3_buffers == 2 && (!p3_enabled || p3_slot_mib > headroom) {
            p3_buffers = 1;
        }
        reason_parts.push("coexist-cpu-moe".into());
    } else if req.profile == "decode"
        || (req.profile == "balanced" && (is_looped || regime == MemoryRegime::R2MidHighPartial))
    {
        // R2 Mid/High VRAM calibration (L4 24 GB & T4 16 GB Qwen4-35B-A3B physical sweeps):
        // prioritize GPU-resident MoE layers first, then upgrade p3buf 1->2 only from leftover surplus.
        // R1 (4-8 GB CUDA) intentionally stays in the `else` branch to preserve v2.3.0 p3buf=2 wins.
        let (nc, ov, gl, sp) = fit_gpu_moe_layers(moe_layers, weights, headroom, is_looped);
        n_cpu_moe = nc;
        overrides = ov;
        gpu_moe_list = gl;
        gpu_moe_spent = sp;
        let rem_after_moe = (headroom - gpu_moe_spent).max(0.0);
        if !p3_enabled || n_cpu_moe == Some(0) {
            p3_buffers = 0;
        } else if req.explicit_p3_buffers == Some(1) {
            p3_buffers = 1;
        } else if req.explicit_p3_buffers == Some(2) || rem_after_moe >= p3_slot_mib {
            p3_buffers = if rem_after_moe >= p3_slot_mib { 2 } else { 1 };
        }
        reason_parts.push(format!("gpu_moe={},p3buf={p3_buffers}", gpu_moe_list.len()));
    } else {
        let want_p3_2 = p3_enabled && req.explicit_p3_buffers != Some(1) && headroom >= p3_slot_mib;
        p3_buffers = if !p3_enabled {
            0
        } else if want_p3_2 {
            2
        } else {
            1
        };
        let rem_for_moe = (headroom - if p3_buffers == 2 { p3_slot_mib } else { 0.0 }).max(0.0);
        let (nc, ov, gl, sp) = fit_gpu_moe_layers(moe_layers, weights, rem_for_moe, is_looped);
        n_cpu_moe = nc;
        overrides = ov;
        gpu_moe_list = gl;
        gpu_moe_spent = sp;
        if n_cpu_moe == Some(0) {
            p3_buffers = 0;
        }
        reason_parts.push(format!("p3buf={p3_buffers},gpu_moe={}", gpu_moe_list.len()));
    }

    if n_cpu_moe.unwrap_or(0) < 2 && p3_buffers == 2 {
        // Fewer than 2 host MoE layers cannot overlap layer L compute with layer L+1 DMA; avoid wasting slot1 VRAM.
        p3_buffers = if p3_enabled && n_cpu_moe.unwrap_or(0) >= 1 {
            1
        } else {
            0
        };
    }
    let p3_active = p3_enabled && p3_buffers > 0 && n_cpu_moe.unwrap_or(1) > 0;
    let p3_extra_vram = if p3_active && p3_buffers == 2 {
        p3_slot_mib
    } else {
        0.0
    };
    let transient_p3_vram = if !p3_active {
        0.0
    } else if use_kv_offload {
        p3_slot_mib * f64::from(p3_buffers)
    } else {
        // When host-KV mirrors share slot0 by phase, incremental transient VRAM is max(0, p3_slot - kv) + slot1.
        (p3_slot_mib - kv_mib).max(0.0) + p3_extra_vram
    };
    let mut surplus_after_llm = (headroom - gpu_moe_spent - p3_extra_vram).max(0.0);

    // MTP expert placement gate: keep MTP experts in VRAM only if they fit in surplus;
    // otherwise explicitly pin `blk.<n_layer>.ffn_*_exps=CPU` so MTP never causes VRAM OOM!
    let mut mtp_moe_vram = 0.0;
    let mtp_placement = if !mtp_active {
        MtpPlacement::Disabled
    } else if mtp_moe_mib <= 0.0 || mtp_moe_mib <= surplus_after_llm {
        mtp_moe_vram = mtp_moe_mib;
        surplus_after_llm = (surplus_after_llm - mtp_moe_vram).max(0.0);
        MtpPlacement::FullGpu
    } else {
        overrides.push(format!(
            "blk\\.{}{LLM_FFN_EXPS_REGEX}=CPU",
            layout.block_count
        ));
        reason_parts.push("mtp_exps_cpu".into());
        MtpPlacement::SplitExpertsCpu
    };

    // Vision protection gate: mmproj goes on GPU ONLY in remaining surplus!
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, surplus_after_llm, false);
    if mmproj_placement == MmprojPlacement::CpuFallback {
        reason_parts.push("mmproj_cpu_protected".into());
    }

    let host_moe_mib = (layout.moe_total_mib - gpu_moe_spent).max(0.0)
        + if mtp_placement == MtpPlacement::SplitExpertsCpu {
            mtp_moe_mib
        } else {
            0.0
        };
    let avail_ram = resolve_avail_ram(req);
    let (simd_ok, is_neon_only) = resolve_simd(req);
    let moe_repack_ok = layout.moe_repack_supported(is_neon_only);
    let can_repack = !req.is_unified_memory
        && moe_repack_ok
        && simd_ok
        && !moe_layers.is_empty()
        && host_moe_mib > 0.0
        && req.profile != "coexist"
        && avail_ram
            .map(|r| (r - host_moe_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB)
            .unwrap_or(false);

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

    let lazy_mode = resolve_lazy_mode(
        Some(layout),
        avail_ram,
        host_moe_mib,
        req.explicit_lazy_mode,
    );
    let base_vram = base_vram_no_mmproj + mmproj_used;
    let idle_vram = base_vram + gpu_moe_spent + mtp_moe_vram;
    let peak_prefill_vram = idle_vram + p3_extra_vram;
    let use_libauto_policy = exec_caps.supports_s1_kv_tier && (!use_kv_offload || p3_active);

    PlacementPlan {
        mode: PlacementMode::HeteroMoe,
        memory_regime: regime,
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
        } else if exec_caps.supports_s1_kv_tier {
            KvPlacement::TieredHostMirror
        } else {
            KvPlacement::Cpu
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
        mtp_placement,
        p3_enabled: p3_active,
        p3_buffers: if p3_active { p3_buffers } else { 0 },
        p3_chunk_mib: p3_active
            .then(|| resolve_p3_chunk_mib(req.pcie_max_bw_gbs))
            .flatten(),
        use_libauto_policy,
        embeddings_only: false,
        default_pooling: None,
        load_mode,
        lazy_mode,
        no_host,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: round1(base_vram),
        persistent_vram_mib: round1((peak_prefill_vram - transient_p3_vram).max(0.0)),
        transient_p3_vram_mib: round1(transient_p3_vram),
        estimated_idle_vram_mib: round1(idle_vram),
        estimated_peak_prefill_vram_mib: round1(peak_prefill_vram),
        remaining_idle_vram_mib: round1(req.free_vram_mib - idle_vram),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - peak_prefill_vram),
        host_weights_mib: round1(host_moe_mib),
        resource_budget: Default::default(),
        reason: reason_parts.join(","),
    }
}
