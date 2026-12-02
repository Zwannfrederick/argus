use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::VRAM_PROFILES;
use crate::error::{ArgusError, Result};
use crate::gguf::{inspect_gguf_layout, GgufLayout};
use crate::telemetry::{detect_cpu_features, read_available_ram_mib};

pub const GPU_MOE_COMPUTE_OVERHEAD_MIB: f64 = 240.0;
pub const DEFAULT_VRAM_RESERVE_MIB: f64 = 512.0;
pub const COEXIST_VRAM_RESERVE_MIB: f64 = 1024.0;
pub const CPU_REPACK_MIN_FREE_RAM_MIB: f64 = 6144.0;
pub const LLM_FFN_EXPS_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

pub fn kv_bytes_per_elem(kv_cache_type: &str) -> f64 {
    match kv_cache_type {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 1.0625,
        "q5_0" => 0.6875,
        "q5_1" => 0.75,
        "q4_0" | "iq4_nl" => 0.5625,
        "q4_1" => 0.625,
        _ => 1.0625,
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramBudgetPlan {
    pub profile: String,
    pub n_cpu_moe: Option<usize>,
    pub tensor_overrides: Vec<String>,
    pub gpu_moe_layers: usize,
    pub total_moe_layers: usize,
    pub kv_offload: bool,
    pub p3_buffers: u8,
    pub load_mode: Option<String>,
    pub no_host: bool,
    pub vram_reserve_mib: f64,
    pub base_vram_mib: f64,
    pub estimated_idle_vram_mib: f64,
    pub estimated_peak_prefill_vram_mib: f64,
    pub remaining_idle_vram_mib: f64,
    pub remaining_prefill_vram_mib: f64,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct VramPlanRequest<'a> {
    pub free_vram_mib: f64,
    pub free_ram_mib: Option<f64>,
    pub num_ctx: u32,
    pub kv_cache_type: &'a str,
    pub profile: &'a str,
    pub vram_reserve_mib: Option<f64>,
    pub kv_offload: Option<bool>,
    pub prefer_p3_prefill: bool,
    pub extra_vram_mib: f64,
    pub explicit_p3_buffers: Option<u8>,
    pub explicit_load_mode: Option<&'a str>,
    pub explicit_no_host: Option<bool>,
    /// Override runtime CPU SIMD check for deterministic unit/parity tests; None detects live host SIMD.
    pub cpu_supports_repack: Option<bool>,
}

impl<'a> Default for VramPlanRequest<'a> {
    fn default() -> Self {
        Self {
            free_vram_mib: 0.0,
            free_ram_mib: None,
            num_ctx: 32_768,
            kv_cache_type: "q4_0",
            profile: "balanced",
            vram_reserve_mib: None,
            kv_offload: None,
            prefer_p3_prefill: true,
            extra_vram_mib: 0.0,
            explicit_p3_buffers: None,
            explicit_load_mode: None,
            explicit_no_host: None,
            cpu_supports_repack: None,
        }
    }
}

pub fn base_vram_usage_mib(
    layout: Option<&GgufLayout>,
    num_ctx: u32,
    kv_cache_type: &str,
    vram_reserve_mib: f64,
    prefer_p3_prefill: bool,
    extra_vram_mib: f64,
    kv_offload: bool,
) -> f64 {
    let bpe = kv_bytes_per_elem(kv_cache_type);
    let kv_per_tok = layout.map(|l| l.kv_elems_per_token).unwrap_or(10_240);
    let swa_fixed = layout.map(|l| l.swa_kv_elems_fixed).unwrap_or(0);
    let kv_elems = (num_ctx as f64) * (kv_per_tok as f64) + (swa_fixed as f64);
    let kv_mib = (kv_elems * bpe) / 1_048_576.0;
    let s2_and_cuda_mib = 250.0;
    let compute_mib = 275.0 + (num_ctx.saturating_sub(32_768) as f64) * (40.0 / 32_768.0);
    let p3_mib = if prefer_p3_prefill {
        layout.map(|l| l.p3_arena_mib).unwrap_or(0.0)
    } else {
        0.0
    };
    let kv_and_p3_mib = if !kv_offload && prefer_p3_prefill {
        kv_mib.max(p3_mib)
    } else {
        kv_mib + p3_mib
    };
    let gpu_non_moe = layout.map(|l| l.gpu_non_moe_mib).unwrap_or(0.0);
    gpu_non_moe
        + s2_and_cuda_mib
        + compute_mib
        + kv_and_p3_mib
        + vram_reserve_mib
        + extra_vram_mib.max(0.0)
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
    let mut gpu_layers: Vec<usize> = Vec::new();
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

pub fn plan_vram_budget_for_layout(
    layout: Option<&GgufLayout>,
    req: &VramPlanRequest<'_>,
) -> Result<VramBudgetPlan> {
    if !VRAM_PROFILES.contains(&req.profile) {
        return Err(ArgusError::InvalidConfig(format!(
            "vram_profile must be one of {}; got {:?}",
            VRAM_PROFILES.join(", "),
            req.profile
        )));
    }
    if let Some(b) = req.explicit_p3_buffers {
        if b != 1 && b != 2 {
            return Err(ArgusError::InvalidConfig(format!(
                "explicit_p3_buffers must be 1 or 2; got {b}"
            )));
        }
    }

    let reserve = req.vram_reserve_mib.unwrap_or(if req.profile == "coexist" {
        COEXIST_VRAM_RESERVE_MIB
    } else {
        DEFAULT_VRAM_RESERVE_MIB
    });

    let is_next_gen = layout.map(|l| l.is_next_gen()).unwrap_or(false);
    let p3_arena = layout.map(|l| l.p3_arena_mib).unwrap_or(0.0);
    let p3_enabled = req.prefer_p3_prefill && !is_next_gen && p3_arena > 0.0;
    let moe_layers: &[f64] = layout.map(|l| l.moe_layers_mib.as_slice()).unwrap_or(&[]);
    let default_weights: Vec<u64> = vec![1; moe_layers.len()];
    let weights: &[u64] = layout
        .filter(|l| !l.layer_exec_weights.is_empty())
        .map(|l| l.layer_exec_weights.as_slice())
        .unwrap_or(&default_weights);
    let is_looped = layout.map(|l| l.loop_count > 1).unwrap_or(false);
    let p3_slot_mib = if p3_enabled { p3_arena } else { 0.0 };

    let base_gpu_kv = base_vram_usage_mib(
        layout,
        req.num_ctx,
        req.kv_cache_type,
        0.0,
        p3_enabled,
        req.extra_vram_mib,
        true,
    );
    let base_host_kv = base_vram_usage_mib(
        layout,
        req.num_ctx,
        req.kv_cache_type,
        0.0,
        p3_enabled,
        req.extra_vram_mib,
        false,
    );

    let use_kv_offload = if let Some(explicit) = req.kv_offload {
        explicit
    } else if is_next_gen || !p3_enabled {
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

    let base_vram = if use_kv_offload {
        base_gpu_kv
    } else {
        base_host_kv
    };
    let headroom = (req.free_vram_mib - base_vram - reserve).max(0.0);

    let mut n_cpu_moe: Option<usize> = if moe_layers.is_empty() {
        None
    } else {
        Some(moe_layers.len())
    };
    let mut overrides: Vec<String> = Vec::new();
    let mut gpu_moe_list: Vec<usize> = Vec::new();
    let mut gpu_moe_spent = 0.0;
    let mut p3_buffers: u8 = 1;
    let mut reason_parts: Vec<String> = vec![format!("profile={}", req.profile)];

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

    let avail_ram = req.free_ram_mib.or_else(read_available_ram_mib);
    let moe_total_mib = layout
        .map(|l| l.moe_total_mib)
        .unwrap_or_else(|| moe_layers.iter().sum());
    // Tensor-level quantization + runtime CPU SIMD verification (never infer from filename!).
    let cpu_feats = detect_cpu_features();
    let simd_ok = req
        .cpu_supports_repack
        .unwrap_or(cpu_feats.supports_repack_q4_0);
    let is_neon_only = cpu_feats.neon && !cpu_feats.avx2 && !cpu_feats.avx512f;
    let moe_q4_0 = layout.map(|l| l.moe_q4_0).unwrap_or(false);
    let moe_repack_ok = layout
        .map(|l| l.moe_repack_supported(is_neon_only))
        .unwrap_or(false);
    let can_repack = moe_repack_ok
        && simd_ok
        && !moe_layers.is_empty()
        && req.profile != "coexist"
        && avail_ram
            .map(|r| (r - moe_total_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB)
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
            reason_parts.push(if moe_q4_0 {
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

    let idle_vram = base_vram + gpu_moe_spent;
    let peak_prefill_vram = idle_vram + if p3_buffers == 2 { p3_slot_mib } else { 0.0 };

    Ok(VramBudgetPlan {
        profile: req.profile.to_string(),
        n_cpu_moe,
        tensor_overrides: overrides,
        gpu_moe_layers: gpu_moe_list.len(),
        total_moe_layers: moe_layers.len(),
        kv_offload: use_kv_offload,
        p3_buffers,
        load_mode,
        no_host,
        vram_reserve_mib: round1(reserve),
        base_vram_mib: round1(base_vram),
        estimated_idle_vram_mib: round1(idle_vram),
        estimated_peak_prefill_vram_mib: round1(peak_prefill_vram),
        remaining_idle_vram_mib: round1(req.free_vram_mib - idle_vram),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - peak_prefill_vram),
        reason: reason_parts.join(","),
    })
}

pub fn plan_vram_budget(model_path: &Path, req: &VramPlanRequest<'_>) -> Result<VramBudgetPlan> {
    let layout = if model_path.is_file() {
        inspect_gguf_layout(model_path, false).ok()
    } else {
        None
    };
    plan_vram_budget_for_layout(layout.as_ref(), req)
}

pub fn plan_mmproj_cpu_fallback(
    model_path: &Path,
    mmproj_path: &Path,
    free_vram_mib: f64,
    num_ctx: u32,
    kv_cache_type: &str,
    vram_reserve_mib: f64,
    prefer_p3_prefill: bool,
) -> bool {
    if !mmproj_path.is_file() || free_vram_mib <= 0.0 {
        return false;
    }
    let Ok(meta) = std::fs::metadata(mmproj_path) else {
        return false;
    };
    let mmproj_mib = (meta.len() as f64 / 1_048_576.0) + 128.0;
    let layout = if model_path.is_file() {
        inspect_gguf_layout(model_path, false).ok()
    } else {
        None
    };
    if layout.is_none() {
        return mmproj_mib > (free_vram_mib * 0.25);
    }
    let needed = base_vram_usage_mib(
        layout.as_ref(),
        num_ctx,
        kv_cache_type,
        vram_reserve_mib,
        prefer_p3_prefill,
        mmproj_mib,
        true,
    );
    needed > free_vram_mib
}

pub fn estimate_kv_offload_needed(
    layout: &GgufLayout,
    free_vram_mib: f64,
    num_ctx: u32,
    kv_cache_type: &str,
    vram_reserve_mib: f64,
    prefer_p3_prefill: bool,
    extra_vram_mib: f64,
) -> bool {
    if free_vram_mib <= 0.0 || layout.is_next_gen() {
        return false;
    }
    let bpe = kv_bytes_per_elem(kv_cache_type);
    let kv_elems =
        (num_ctx as f64) * (layout.kv_elems_per_token as f64) + (layout.swa_kv_elems_fixed as f64);
    let kv_mib = (kv_elems * bpe) / 1_048_576.0;
    if kv_mib < 64.0 {
        return false;
    }
    let needed = base_vram_usage_mib(
        Some(layout),
        num_ctx,
        kv_cache_type,
        vram_reserve_mib,
        prefer_p3_prefill,
        extra_vram_mib,
        true,
    );
    needed > free_vram_mib
}
