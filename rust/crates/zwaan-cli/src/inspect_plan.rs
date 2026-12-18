use std::path::{Path, PathBuf};

use serde_json::json;
use zwaan_core::command::plan_llama_server_launch;
use zwaan_core::config::{P3BuffersSetting, ZwaanConfig};
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::lora::verify_lora_compatibility;
use zwaan_core::npz::inspect_npz_metadata;
use zwaan_core::telemetry::{collect_host_telemetry, read_ram_metrics, GpuTelemetry};
use zwaan_core::vram_planner::{plan_vram_budget, VramPlanRequest};

pub fn run_inspect(path: &Path, shapes: bool, base_model: Option<&Path>, as_json: bool) -> i32 {
    let is_npz = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("npz"))
        .unwrap_or(false);
    if is_npz {
        match inspect_npz_metadata(path) {
            Ok(entries) => {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&entries).unwrap());
                } else {
                    for e in entries {
                        println!(
                            "{} (method={}, bytes={}, descr={:?}, shape={:?})",
                            e.name, e.compression_method, e.uncompressed_size, e.descr, e.shape
                        );
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("NPZ inceleme hatası: {e}");
                1
            }
        }
    } else {
        match inspect_gguf_layout(path, shapes) {
            Ok(layout) => {
                let lora_compat = base_model.map(|bp| verify_lora_compatibility(path, bp));
                if as_json {
                    let mut val = serde_json::to_value(&layout).unwrap();
                    if let Some(lc) = lora_compat {
                        val.as_object_mut().unwrap().insert(
                            "lora_compatibility".into(),
                            json!({ "compatible": lc.compatible, "reason": lc.reason }),
                        );
                    }
                    println!("{}", serde_json::to_string_pretty(&val).unwrap());
                } else {
                    let c = &layout.capabilities;
                    let rs_mib = c.recurrent.state_bytes_per_seq as f64 / 1_048_576.0;
                    println!("Model: {}", path.display());
                    println!(
                        "Class: {} | Arch: {} | Kind: {:?} | Confidence: {:?}",
                        c.architecture_class_label(),
                        layout.architecture,
                        c.model_kind,
                        c.detection_confidence
                    );
                    println!(
                        "Layers: {} (full_attn={}, swa={}, recurrent={}, moe={}) | TiedEmbd: {}",
                        layout.block_count,
                        c.attention.full_attn_layers,
                        c.attention.swa_layers,
                        c.recurrent.recurrent_layers,
                        c.experts.routed_moe_layers,
                        !layout.has_output_weight
                    );
                    println!(
                        "Weights: non-MoE={:.1} MiB | MoE={:.1} MiB | PLE={:.1} MiB | MTP={:.1}+{:.1} MiB | P3 arena={:.1} MiB | Recurrent state={:.2} MiB | Shards={}",
                        layout.gpu_non_moe_mib,
                        layout.moe_total_mib,
                        layout.ple_mib,
                        layout.mtp_non_moe_mib,
                        layout.mtp_moe_mib,
                        layout.p3_arena_mib,
                        rs_mib,
                        layout.shard_count.max(1)
                    );
                    println!(
                        "Quants: {} (dense_repack={:.2}, moe_repack={:.2}, embedding_only={}, projector={})",
                        c.quants.signature(),
                        c.quants.dense_repackable_ratio(false),
                        c.quants.moe_exps.repackable_ratio(false),
                        c.embedding.is_embedding_only,
                        c.vision.is_projector_file
                    );
                    if let Some(lc) = lora_compat {
                        println!("LoRA uyumluluk: {} ({})", lc.compatible, lc.reason);
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("GGUF inceleme hatası: {e}");
                1
            }
        }
    }
}

pub struct PlanArgs {
    pub model: Option<PathBuf>,
    pub vram_profile: Option<String>,
    pub vram_reserve_mib: Option<f64>,
    pub p3_buffers: Option<u8>,
    pub free_vram_mib: Option<f64>,
    pub free_ram_mib: Option<f64>,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub load_mode: Option<String>,
    pub lazy_mode: Option<String>,
    pub no_host: Option<bool>,
    pub device: Option<String>,
    pub gpu_device: Option<String>,
    pub adaptive_mtp: bool,
    pub ngl: Option<i32>,
    pub no_vision: bool,
    pub tuning_mode: Option<String>,
    pub quality_mode: Option<String>,
    pub as_json: bool,
}

pub fn run_plan(cfg_path: &Path, repo_root: Option<&Path>, args: PlanArgs) -> i32 {
    let mut cfg = match ZwaanConfig::load_or_default(cfg_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Config hatası: {e}");
            return 1;
        }
    };
    if let Err(e) = cfg.apply_env_overrides() {
        eprintln!("Env config hatası: {e}");
        return 1;
    }
    if let Some(m) = args.model {
        cfg.mmproj = zwaan_core::model_registry::match_mmproj_for_model(&m);
        cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
    }
    if let Some(p) = args.vram_profile {
        cfg.vram_profile = p;
    }
    if let Some(r) = args.vram_reserve_mib {
        cfg.vram_reserve_mib = Some(r);
    }
    if let Some(b) = args.p3_buffers {
        cfg.p3_buffers = P3BuffersSetting::Num(b);
    }
    if let Some(c) = args.num_ctx {
        cfg.num_ctx = c;
    }
    if let Some(kv) = args.kv_cache_type {
        cfg.kv_cache_type = kv;
    }
    if let Some(lm) = args.load_mode {
        cfg.load_mode = Some(lm);
    }
    if let Some(lz) = args.lazy_mode {
        cfg.lazy_mode = Some(lz);
    }
    if let Some(nh) = args.no_host {
        cfg.no_host = Some(nh);
    }
    if let Some(dev) = args.device {
        cfg.device_mode = dev;
    }
    if let Some(gd) = args.gpu_device {
        cfg.gpu_device = Some(gd);
    }
    if args.adaptive_mtp {
        cfg.adaptive_mtp = true;
    }
    if let Some(n) = args.ngl {
        cfg.n_gpu_layers = Some(n);
    }
    if args.no_vision {
        cfg.vision_enabled = false;
    }
    if let Some(tm) = args.tuning_mode {
        cfg.tuning_mode = tm;
    }
    if let Some(qm) = args.quality_mode {
        cfg.quality_mode = qm;
    }

    let Some(model_str) = cfg.llama_server_model.clone() else {
        eprintln!("Plan için --model veya config.json içinde llama_server_model gerekli.");
        return 1;
    };

    let gpu = if let Some(fv) = args.free_vram_mib {
        let sim_backend =
            zwaan_core::hw_discovery::GpuBackendKind::parse_device_mode(&cfg.device_mode)
                .unwrap_or(zwaan_core::hw_discovery::GpuBackendKind::Cuda);
        GpuTelemetry::simulated(fv, sim_backend, false)
    } else {
        let allow_wake = !cfg.device_mode.eq_ignore_ascii_case("cpu");
        collect_host_telemetry(allow_wake).gpu
    };
    let ram_mib = args
        .free_ram_mib
        .or_else(|| read_ram_metrics().map(|r| r.available_mib));

    let launch = plan_llama_server_launch(&cfg, &gpu, ram_mib, repo_root);
    let budget = if cfg.uses_auto_memory_config() {
        match &launch {
            Ok(lp) => lp.budget_plan.clone().ok_or_else(|| {
                zwaan_core::error::ZwaanError::Validation(
                    "auto plan did not produce a budget".into(),
                )
            }),
            Err(e) => {
                eprintln!("Plan hatası: {e}");
                return 1;
            }
        }
    } else {
        plan_vram_budget(
            Path::new(&model_str),
            &VramPlanRequest {
                free_vram_mib: gpu.free_mib,
                free_ram_mib: ram_mib,
                num_ctx: cfg.num_ctx,
                kv_cache_type: &cfg.kv_cache_type,
                profile: &cfg.vram_profile,
                vram_reserve_mib: cfg.vram_reserve_mib,
                kv_offload: cfg.kv_offload.resolve_explicit(),
                prefer_p3_prefill: true,
                extra_vram_mib: 0.0,
                explicit_p3_buffers: cfg.p3_buffers.explicit(),
                explicit_load_mode: cfg.load_mode.as_deref(),
                explicit_no_host: cfg.no_host,
                cpu_supports_repack: None,
            },
        )
    };
    match (budget, launch) {
        (Ok(bp), Ok(lp)) => {
            if args.as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "budget": bp,
                        "launch": lp,
                    }))
                    .unwrap()
                );
            } else {
                println!(
                    "Profil: {} | Calibrated: {} | Özet: {}",
                    bp.profile, lp.calibrated, lp.summary
                );
                if let Some(ref pl) = lp.placement {
                    println!(
                        "Mod: {:?} ({}|{}) | ngl={}/{} | VRAM idle={:.1} MiB, peak={:.1} MiB, kalan={:.1} MiB | RS={:.1} MiB",
                        pl.mode,
                        pl.architecture_class,
                        pl.memory_regime.as_str(),
                        pl.n_gpu_layers,
                        pl.total_layers,
                        pl.estimated_idle_vram_mib,
                        pl.estimated_peak_prefill_vram_mib,
                        pl.remaining_idle_vram_mib,
                        pl.recurrent_state_mib,
                    );
                    println!(
                        "Detay: ncmoe={:?}, kv_offload={}, p3_buf={}, load_mode={:?}, lazy_mode={:?}, mtp={:?}, no_host={}, no_mmproj_offload={}",
                        pl.n_cpu_moe,
                        pl.kv_offload,
                        pl.p3_buffers,
                        pl.load_mode,
                        pl.lazy_mode,
                        pl.mtp_placement,
                        pl.no_host,
                        pl.no_mmproj_offload,
                    );
                    if !pl.reason.is_empty() {
                        println!("  Gerekçe: {}", pl.reason);
                    }
                }
            }
            0
        }
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("Plan hatası: {e}");
            1
        }
    }
}
