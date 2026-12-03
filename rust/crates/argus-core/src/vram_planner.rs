//! Backward-compatible VRAM/RAM planner facade delegating to the Universal Planner (`crate::planner`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::gguf::{inspect_gguf_layout, GgufLayout};
use crate::planner::{plan_universal_placement, PlacementPlan, UniversalPlanRequest};

pub use crate::planner::{
    kv_bytes_per_elem, COEXIST_VRAM_RESERVE_MIB, CPU_REPACK_MIN_FREE_RAM_MIB,
    DEFAULT_VRAM_RESERVE_MIB, GPU_MOE_COMPUTE_OVERHEAD_MIB,
};
pub use crate::planner::policies::LLM_FFN_EXPS_REGEX;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramBudgetPlan {
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<i32>,
    pub n_cpu_moe: Option<usize>,
    pub tensor_overrides: Vec<String>,
    pub gpu_moe_layers: usize,
    pub total_moe_layers: usize,
    pub kv_offload: bool,
    pub p3_buffers: u8,
    pub load_mode: Option<String>,
    pub no_host: bool,
    #[serde(default)]
    pub no_mmproj_offload: bool,
    #[serde(default)]
    pub recurrent_state_mib: f64,
    pub vram_reserve_mib: f64,
    pub base_vram_mib: f64,
    pub estimated_idle_vram_mib: f64,
    pub estimated_peak_prefill_vram_mib: f64,
    pub remaining_idle_vram_mib: f64,
    pub remaining_prefill_vram_mib: f64,
    pub reason: String,
}

impl From<&PlacementPlan> for VramBudgetPlan {
    fn from(p: &PlacementPlan) -> Self {
        Self {
            profile: p.profile.clone(),
            placement_mode: Some(p.mode.as_str().into()),
            architecture_class: Some(p.architecture_class.clone()),
            n_gpu_layers: Some(p.n_gpu_layers),
            n_cpu_moe: p.n_cpu_moe,
            tensor_overrides: p.tensor_overrides.clone(),
            gpu_moe_layers: p.gpu_moe_layers,
            total_moe_layers: p.total_moe_layers,
            kv_offload: p.kv_offload,
            p3_buffers: p.p3_buffers,
            load_mode: p.load_mode.clone(),
            no_host: p.no_host,
            no_mmproj_offload: p.no_mmproj_offload,
            recurrent_state_mib: p.recurrent_state_mib,
            vram_reserve_mib: p.vram_reserve_mib,
            base_vram_mib: p.base_vram_mib,
            estimated_idle_vram_mib: p.estimated_idle_vram_mib,
            estimated_peak_prefill_vram_mib: p.estimated_peak_prefill_vram_mib,
            remaining_idle_vram_mib: p.remaining_idle_vram_mib,
            remaining_prefill_vram_mib: p.remaining_prefill_vram_mib,
            reason: p.reason.clone(),
        }
    }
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
    let kv_mib = match layout {
        Some(l) if l.capabilities.n_layers > 0 => l.capabilities.kv_cache_mib(num_ctx, bpe),
        Some(l) => {
            let elems = (f64::from(num_ctx) * (l.kv_elems_per_token as f64))
                + (l.swa_kv_elems_fixed as f64);
            (elems * bpe) / 1_048_576.0
        }
        None => (f64::from(num_ctx) * 10_240.0 * bpe) / 1_048_576.0,
    };
    let rec_mib = layout
        .map(|l| l.capabilities.recurrent_state_mib(1))
        .unwrap_or(0.0);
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
        + rec_mib
        + kv_and_p3_mib
        + vram_reserve_mib
        + extra_vram_mib.max(0.0)
}

pub fn plan_vram_budget_for_layout(
    layout: Option<&GgufLayout>,
    req: &VramPlanRequest<'_>,
) -> Result<VramBudgetPlan> {
    let ureq = UniversalPlanRequest {
        free_vram_mib: req.free_vram_mib,
        gpu_usable: req.free_vram_mib > 0.0,
        device_mode: "auto",
        explicit_n_gpu_layers: None,
        free_ram_mib: req.free_ram_mib,
        num_ctx: req.num_ctx,
        n_seq_max: 1,
        kv_cache_type: req.kv_cache_type,
        profile: req.profile,
        vram_reserve_mib: req.vram_reserve_mib,
        kv_offload: req.kv_offload,
        has_libargus: req.prefer_p3_prefill,
        prefer_p3_prefill: req.prefer_p3_prefill,
        mmproj_size_mib: 0.0,
        vision_enabled: false,
        explicit_no_mmproj_offload: None,
        extra_vram_mib: req.extra_vram_mib,
        explicit_p3_buffers: req.explicit_p3_buffers,
        explicit_load_mode: req.explicit_load_mode,
        explicit_no_host: req.explicit_no_host,
        cpu_supports_repack: req.cpu_supports_repack,
        is_neon_only: None,
        allow_dense_repack_in_safe: false,
    };
    let plan = plan_universal_placement(layout, &ureq)?;
    Ok(VramBudgetPlan::from(&plan))
}

pub fn plan_vram_budget(model_path: &Path, req: &VramPlanRequest<'_>) -> Result<VramBudgetPlan> {
    let layout = if model_path.is_file() {
        inspect_gguf_layout(model_path, false).ok()
    } else {
        None
    };
    plan_vram_budget_for_layout(layout.as_ref(), req)
}

/// Returns true when loading `mmproj_path` on GPU would exceed VRAM or degrade `p3_buffers`/`-ngl`.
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
    let mmproj_mib = meta.len() as f64 / 1_048_576.0;
    let layout = if model_path.is_file() {
        inspect_gguf_layout(model_path, false).ok()
    } else {
        None
    };
    let ureq = UniversalPlanRequest {
        free_vram_mib,
        gpu_usable: true,
        num_ctx,
        kv_cache_type,
        vram_reserve_mib: Some(vram_reserve_mib),
        has_libargus: prefer_p3_prefill,
        prefer_p3_prefill,
        mmproj_size_mib: mmproj_mib,
        vision_enabled: true,
        ..Default::default()
    };
    plan_universal_placement(layout.as_ref(), &ureq)
        .map(|p| p.no_mmproj_offload)
        .unwrap_or(mmproj_mib + 96.0 > free_vram_mib * 0.25)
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
    if free_vram_mib <= 0.0
        || layout.is_next_gen()
        || !layout.capabilities.has_attention()
    {
        return false;
    }
    let bpe = kv_bytes_per_elem(kv_cache_type);
    let kv_mib = layout.capabilities.kv_cache_mib(num_ctx, bpe);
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
