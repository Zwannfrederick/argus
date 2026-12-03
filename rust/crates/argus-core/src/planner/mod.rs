//! Universal architecture-aware memory & placement planner for Dense, MoE, Hybrid-Recurrent,
//! Pure-SSM, Multimodal, Embedding, and Unknown upstream models.
//!
//! Design invariants:
//! - Never emit `-ngl 99` or `--cpu-moe` on a Dense model that exceeds free VRAM.
//! - Separate O(1) recurrent state memory from O(n_ctx) attention KV cache memory.
//! - `mmproj` vision encoder NEVER silently degrades optimal `-ngl`, `p3_buffers=2`, or `CPU_REPACK`.
//! - Unknown GGUF architectures NEVER fail: they cleanly fall back to upstream `--fit`.
//! - Dense `CPU_REPACK` stays measurement-gated (`allow_dense_repack_in_safe = false` by default).

pub mod policies;

use serde::{Deserialize, Serialize};

use crate::capabilities::{DetectionConfidence, ModelCapabilities, ModelKind};
use crate::config::VRAM_PROFILES;
use crate::error::{ArgusError, Result};
use crate::gguf::GgufLayout;
use crate::hw_discovery::detect_cpu_isa;
use crate::telemetry::read_available_ram_mib;

pub const DEFAULT_VRAM_RESERVE_MIB: f64 = 512.0;
pub const COEXIST_VRAM_RESERVE_MIB: f64 = 1024.0;
pub const CPU_REPACK_MIN_FREE_RAM_MIB: f64 = 6144.0;
pub const GPU_MOE_COMPUTE_OVERHEAD_MIB: f64 = 240.0;
pub const MMPROJ_RUNTIME_OVERHEAD_MIB: f64 = 96.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlacementMode {
    FullGpu,
    PartialGpu,
    CpuOnly,
    HeteroMoe,
    UnknownUpstreamFit,
}

impl PlacementMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlacementMode::FullGpu => "full_gpu",
            PlacementMode::PartialGpu => "partial_gpu",
            PlacementMode::CpuOnly => "cpu_only",
            PlacementMode::HeteroMoe => "hetero_moe",
            PlacementMode::UnknownUpstreamFit => "upstream_fit",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KvPlacement {
    Gpu,
    TieredHostMirror,
    Cpu,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentStatePlacement {
    Gpu,
    Cpu,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MmprojPlacement {
    Disabled,
    Gpu,
    CpuFallback,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlacementPlan {
    pub mode: PlacementMode,
    pub architecture_class: String,
    pub profile: String,
    pub n_gpu_layers: i32,
    pub total_layers: usize,
    pub use_upstream_fit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_target_mib: Option<u32>,
    pub n_cpu_moe: Option<usize>,
    pub emit_cpu_moe_flag: bool,
    pub gpu_moe_layers: usize,
    pub total_moe_layers: usize,
    pub tensor_overrides: Vec<String>,
    pub kv_placement: KvPlacement,
    pub kv_offload: bool,
    pub recurrent_state_placement: RecurrentStatePlacement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rs_gpu_opt: Option<bool>,
    pub mmproj_placement: MmprojPlacement,
    pub no_mmproj_offload: bool,
    pub p3_enabled: bool,
    pub p3_buffers: u8,
    pub use_libargus_auto: bool,
    pub embeddings_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pooling: Option<String>,
    pub load_mode: Option<String>,
    pub no_host: bool,
    pub vram_reserve_mib: f64,
    pub kv_cache_mib: f64,
    pub recurrent_state_mib: f64,
    pub base_vram_mib: f64,
    pub estimated_idle_vram_mib: f64,
    pub estimated_peak_prefill_vram_mib: f64,
    pub remaining_idle_vram_mib: f64,
    pub remaining_prefill_vram_mib: f64,
    pub host_weights_mib: f64,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct UniversalPlanRequest<'a> {
    pub free_vram_mib: f64,
    pub gpu_usable: bool,
    /// `"auto"`, `"gpu"`, or `"cpu"`.
    pub device_mode: &'a str,
    pub explicit_n_gpu_layers: Option<i32>,
    pub free_ram_mib: Option<f64>,
    pub num_ctx: u32,
    pub n_seq_max: u32,
    pub kv_cache_type: &'a str,
    pub profile: &'a str,
    pub vram_reserve_mib: Option<f64>,
    pub kv_offload: Option<bool>,
    pub has_libargus: bool,
    pub prefer_p3_prefill: bool,
    pub mmproj_size_mib: f64,
    pub vision_enabled: bool,
    pub explicit_no_mmproj_offload: Option<bool>,
    pub extra_vram_mib: f64,
    pub explicit_p3_buffers: Option<u8>,
    pub explicit_load_mode: Option<&'a str>,
    pub explicit_no_host: Option<bool>,
    pub cpu_supports_repack: Option<bool>,
    pub is_neon_only: Option<bool>,
    /// Measurement-gated flag: Dense `CPU_REPACK` stays OFF in Safe mode until A/B/A GO.
    pub allow_dense_repack_in_safe: bool,
}

impl<'a> Default for UniversalPlanRequest<'a> {
    fn default() -> Self {
        Self {
            free_vram_mib: 0.0,
            gpu_usable: false,
            device_mode: "auto",
            explicit_n_gpu_layers: None,
            free_ram_mib: None,
            num_ctx: 32_768,
            n_seq_max: 1,
            kv_cache_type: "q4_0",
            profile: "balanced",
            vram_reserve_mib: None,
            kv_offload: None,
            has_libargus: false,
            prefer_p3_prefill: true,
            mmproj_size_mib: 0.0,
            vision_enabled: true,
            explicit_no_mmproj_offload: None,
            extra_vram_mib: 0.0,
            explicit_p3_buffers: None,
            explicit_load_mode: None,
            explicit_no_host: None,
            cpu_supports_repack: None,
            is_neon_only: None,
            allow_dense_repack_in_safe: false,
        }
    }
}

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

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn cuda_runtime_and_compute_mib(num_ctx: u32, is_moe: bool, is_looped: bool) -> f64 {
    let base = if is_moe { 250.0 } else { 200.0 };
    let compute = if is_moe {
        275.0 + (num_ctx.saturating_sub(32_768) as f64) * (40.0 / 32_768.0)
    } else {
        160.0 + (num_ctx.saturating_sub(8_192) as f64) * (24.0 / 32_768.0)
    };
    let loop_extra = if is_looped { 350.0 } else { 0.0 };
    base + compute + loop_extra
}

pub(crate) fn resolve_reserve_mib(req: &UniversalPlanRequest<'_>) -> f64 {
    req.vram_reserve_mib.unwrap_or(if req.profile == "coexist" {
        COEXIST_VRAM_RESERVE_MIB
    } else {
        DEFAULT_VRAM_RESERVE_MIB
    })
}

pub(crate) fn resolve_simd(req: &UniversalPlanRequest<'_>) -> (bool, bool) {
    match (req.cpu_supports_repack, req.is_neon_only) {
        (Some(s), Some(n)) => (s, n),
        (s_opt, n_opt) => {
            let isa = detect_cpu_isa();
            (
                s_opt.unwrap_or_else(|| isa.supports_cpu_repack()),
                n_opt.unwrap_or_else(|| isa.is_neon_only()),
            )
        }
    }
}

pub(crate) fn resolve_avail_ram(req: &UniversalPlanRequest<'_>) -> Option<f64> {
    req.free_ram_mib.or_else(read_available_ram_mib)
}

/// Top-level architecture-aware placement entrypoint.
pub fn plan_universal_placement(
    layout: Option<&GgufLayout>,
    req: &UniversalPlanRequest<'_>,
) -> Result<PlacementPlan> {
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

    let force_cpu = req.device_mode.eq_ignore_ascii_case("cpu")
        || !req.gpu_usable
        || req.free_vram_mib <= 0.0
        || req.explicit_n_gpu_layers == Some(0);

    let Some(lay) = layout else {
        return if force_cpu {
            Ok(policies::plan_cpu_only(None, req))
        } else {
            Ok(policies::plan_unknown_upstream(None, req))
        };
    };

    let caps: &ModelCapabilities = &lay.capabilities;

    if caps.model_kind == ModelKind::Embedding {
        return Ok(policies::plan_embedding(lay, req, force_cpu));
    }

    if caps.detection_confidence == DetectionConfidence::UnknownUpstream
        || caps.model_kind == ModelKind::Unknown
    {
        return if force_cpu {
            Ok(policies::plan_cpu_only(Some(lay), req))
        } else {
            Ok(policies::plan_unknown_upstream(Some(lay), req))
        };
    }

    if force_cpu {
        return Ok(policies::plan_cpu_only(Some(lay), req));
    }

    if caps.has_routed_moe() || !lay.moe_layers_mib.is_empty() {
        return Ok(policies::plan_hetero_moe(lay, req));
    }

    Ok(policies::plan_dense_or_hybrid(lay, req))
}
