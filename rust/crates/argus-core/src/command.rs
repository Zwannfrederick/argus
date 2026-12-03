use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{runtime_dir, ArgusConfig, LLAMA_KV_CACHE_TYPES};
use crate::error::{ArgusError, Result};
use crate::gguf::inspect_gguf_layout;
use crate::lora::{estimate_lora_vram_mib, plan_multi_lora_scales, MultiLoraPlanRequest};
use crate::p3_profiles::{
    build_p3_fingerprint, default_p3_profiles_path, format_min_tokens_by_k_env, P3ProfileStore,
};
use crate::telemetry::{detect_cpu_features, read_ram_metrics, GpuTelemetry, HostTelemetry};
use crate::vram_planner::{
    estimate_kv_offload_needed, plan_mmproj_cpu_fallback, plan_vram_budget, VramBudgetPlan,
    VramPlanRequest,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub protocol_version: u32,
    pub binary_path: String,
    pub libargus: bool,
    pub supports_lora_adapters: bool,
    pub supports_dynamic_k: bool,
    pub supports_native_voc: bool,
    pub supports_profile_reset: bool,
    pub vision: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchPlan {
    pub binary: String,
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub load_mode: Option<String>,
    pub summary: String,
    pub has_libargus: bool,
    pub budget_plan: Option<VramBudgetPlan>,
    pub planned_loras: Vec<(String, f64)>,
}

pub fn default_argus_llama_server(repo_root: Option<&Path>) -> Option<PathBuf> {
    if let Ok(env_bin) = std::env::var("ARGUS_LLAMA_SERVER") {
        if !env_bin.trim().is_empty() {
            return Some(PathBuf::from(env_bin));
        }
    }
    let rr = repo_root?;
    let p = rr.join("scratch/llama.cpp-next/build-cuda/bin/llama-server");
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

pub fn resolve_llama_server_binary(explicit: Option<&str>, repo_root: Option<&Path>) -> String {
    if let Some(ex) = explicit {
        if !ex.trim().is_empty() {
            return ex.to_string();
        }
    }
    if let Some(local) = default_argus_llama_server(repo_root) {
        if is_executable_file(&local) {
            return local.to_string_lossy().into_owned();
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join("llama-server");
            if is_executable_file(&cand) {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    "llama-server".into()
}

pub fn binary_has_libargus(binary_path: &Path, expected_argus_bin: Option<&Path>) -> bool {
    let mut candidates = Vec::new();
    if binary_path.is_file() {
        candidates.push(binary_path.to_path_buf());
        if let Some(parent) = binary_path.parent() {
            if let Ok(entries) = fs::read_dir(parent) {
                let mut libs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|s| s.starts_with("libllama.so"))
                            .unwrap_or(false)
                    })
                    .collect();
                libs.sort();
                if let Some(real) = libs.iter().find(|p| p.is_file() && !p.is_symlink()) {
                    candidates.push(real.clone());
                } else if let Some(first) = libs.first() {
                    candidates.push(first.clone());
                }
            }
        }
    }

    for cand in candidates {
        let Ok(meta) = fs::metadata(&cand) else {
            continue;
        };
        if meta.len() < 4096 {
            return expected_argus_bin
                .map(|e| fs::canonicalize(e).ok() == fs::canonicalize(binary_path).ok())
                .unwrap_or(false);
        }
        let Ok(mut file) = File::open(&cand) else {
            continue;
        };
        let mut buf = vec![0u8; 1024 * 1024];
        let mut overlap = Vec::<u8>::new();
        while let Ok(n) = file.read(&mut buf) {
            if n == 0 {
                break;
            }
            let mut window = Vec::with_capacity(overlap.len() + n);
            window.extend_from_slice(&overlap);
            window.extend_from_slice(&buf[..n]);
            if window.windows(10).any(|w| w == b"ARGUS_AUTO") {
                return true;
            }
            overlap.clear();
            let keep = n.min(16);
            overlap.extend_from_slice(&buf[n - keep..n]);
        }
    }
    false
}

pub fn sanitize_spec_type(spec_type: Option<&str>, model_path: Option<&Path>) -> Option<String> {
    let spec = spec_type?;
    if !spec.contains("draft-mtp") {
        return Some(spec.to_string());
    }
    let Some(mp) = model_path.filter(|p| p.is_file()) else {
        return Some(spec.to_string());
    };
    let Ok(layout) = inspect_gguf_layout(mp, false) else {
        return Some(spec.to_string());
    };
    if layout.has_mtp {
        return Some(spec.to_string());
    }
    let kept: Vec<&str> = spec
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "draft-mtp")
        .collect();
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(","))
    }
}

pub fn default_cpu_threads() -> (usize, usize) {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let phys = (logical / 2).max(2);
    let batch = logical.min(phys.max(phys + ((logical.saturating_sub(phys)) / 2).max(1)));
    (phys, batch)
}

#[derive(Debug, Clone)]
pub struct ServerCommandParams<'a> {
    pub model_path: &'a str,
    pub port: u16,
    pub num_ctx: u32,
    pub kv_cache_type: &'a str,
    pub binary: &'a str,
    pub host: &'a str,
    pub spec_type: Option<&'a str>,
    pub spec_draft_n_max: u32,
    pub draft_model: Option<&'a str>,
    pub flash_attn: &'a str,
    pub load_mode: Option<&'a str>,
    pub spec_draft_p_min: Option<f64>,
    pub n_cpu_moe: Option<usize>,
    pub threads: Option<usize>,
    pub threads_batch: Option<usize>,
    pub webui: bool,
    pub cache_ram: Option<i64>,
    pub mmproj: Option<&'a str>,
    pub no_mmproj_offload: bool,
    pub lora_paths: &'a [String],
    pub lora_scales: &'a [(String, f64)],
    pub lora_init_without_apply: bool,
    pub embeddings: bool,
    pub pooling: Option<&'a str>,
    pub no_warmup: bool,
    pub batch_size: Option<u32>,
    pub tensor_overrides: &'a [String],
    pub ubatch_size: Option<u32>,
    pub no_op_offload: bool,
    pub no_host: bool,
    pub kv_offload: bool,
    pub slot_save_path: Option<&'a str>,
    pub sleep_idle_seconds: Option<u32>,
    pub metrics: bool,
}

fn format_scale_g(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Build validated `llama-server` argv vector matching Python `llama_server_command()`.
pub fn build_llama_server_command(p: &ServerCommandParams<'_>) -> Result<Vec<String>> {
    if !LLAMA_KV_CACHE_TYPES.contains(&p.kv_cache_type) {
        return Err(ArgusError::InvalidConfig(format!(
            "kv_cache_type must be one of {}; got {:?}",
            LLAMA_KV_CACHE_TYPES.join(", "),
            p.kv_cache_type
        )));
    }
    let effective_spec = sanitize_spec_type(p.spec_type, Some(Path::new(p.model_path)));

    let mut cmd = vec![
        p.binary.to_string(),
        "--model".into(),
        p.model_path.to_string(),
        "--port".into(),
        p.port.to_string(),
        "--host".into(),
        p.host.to_string(),
        "--jinja".into(),
    ];
    if !p.webui {
        cmd.push("--no-webui".into());
    }
    cmd.extend([
        "-c".into(),
        p.num_ctx.to_string(),
        "-ngl".into(),
        "99".into(),
    ]);

    for ov in p.tensor_overrides {
        cmd.extend(["-ot".into(), ov.clone()]);
    }
    if p.n_cpu_moe.is_none() && p.tensor_overrides.is_empty() {
        cmd.push("--cpu-moe".into());
    } else if let Some(n) = p.n_cpu_moe {
        if n > 0 {
            cmd.extend(["-ncmoe".into(), n.to_string()]);
        }
    }

    cmd.extend([
        "-ctk".into(),
        p.kv_cache_type.to_string(),
        "-ctv".into(),
        p.kv_cache_type.to_string(),
        "-fa".into(),
        p.flash_attn.to_string(),
        "-np".into(),
        "1".into(),
    ]);

    if let Some(t) = p.threads.filter(|&v| v > 0) {
        cmd.extend(["-t".into(), t.to_string()]);
    }
    if let Some(tb) = p.threads_batch.filter(|&v| v > 0) {
        cmd.extend(["-tb".into(), tb.to_string()]);
    }
    if let Some(b) = p.batch_size.filter(|&v| v > 0) {
        cmd.extend(["-b".into(), b.to_string()]);
    }
    if let Some(ub) = p.ubatch_size.filter(|&v| v > 0) {
        cmd.extend(["-ub".into(), ub.to_string()]);
    }

    if let Some(spec) = effective_spec.as_deref() {
        cmd.extend(["--spec-type".into(), spec.to_string()]);
        if p.spec_draft_n_max > 0 {
            cmd.extend(["--spec-draft-n-max".into(), p.spec_draft_n_max.to_string()]);
            if spec.contains("ngram-mod") {
                cmd.extend([
                    "--spec-ngram-mod-n-min".into(),
                    p.spec_draft_n_max.min(2).to_string(),
                    "--spec-ngram-mod-n-max".into(),
                    p.spec_draft_n_max.to_string(),
                ]);
            }
        }
        if let Some(pmin) = p.spec_draft_p_min {
            cmd.extend(["--spec-draft-p-min".into(), pmin.to_string()]);
        }
        if let Some(dm) = p.draft_model {
            cmd.extend(["--spec-draft-model".into(), dm.to_string()]);
        }
    }

    if let Some(lm) = p.load_mode.filter(|s| !s.is_empty()) {
        cmd.extend(["--load-mode".into(), lm.to_string()]);
    }
    if p.no_host {
        cmd.push("--no-host".into());
    }
    if let Some(cr) = p.cache_ram {
        cmd.extend(["--cache-ram".into(), cr.to_string()]);
    }

    let mut need_init_without_apply = p.lora_init_without_apply;
    if !p.lora_scales.is_empty() {
        for (lp, scale) in p.lora_scales {
            if lp.is_empty() {
                continue;
            }
            if lp.contains(':') || lp.contains(',') {
                cmd.extend(["--lora".into(), lp.clone()]);
                if *scale == 0.0 {
                    need_init_without_apply = true;
                }
            } else {
                cmd.extend([
                    "--lora-scaled".into(),
                    format!("{lp}:{}", format_scale_g(*scale)),
                ]);
            }
        }
    } else {
        for lp in p.lora_paths {
            if !lp.is_empty() {
                cmd.extend(["--lora".into(), lp.clone()]);
            }
        }
    }
    if need_init_without_apply && (!p.lora_scales.is_empty() || !p.lora_paths.is_empty()) {
        cmd.push("--lora-init-without-apply".into());
    }

    if let Some(mm) = p.mmproj.filter(|s| !s.is_empty()) {
        cmd.extend(["--mmproj".into(), mm.to_string()]);
        if p.no_mmproj_offload {
            cmd.push("--no-mmproj-offload".into());
        }
    }
    if p.embeddings {
        cmd.push("--embeddings".into());
        if let Some(pool) = p.pooling.filter(|s| !s.is_empty()) {
            cmd.extend(["--pooling".into(), pool.to_string()]);
        }
    }
    if p.no_warmup {
        cmd.push("--no-warmup".into());
    }
    if p.no_op_offload {
        cmd.push("--no-op-offload".into());
    }
    if !p.kv_offload {
        cmd.push("-nkvo".into());
    }
    if let Some(sp) = p.slot_save_path.filter(|s| !s.is_empty()) {
        cmd.extend(["--slot-save-path".into(), sp.to_string()]);
    }
    if let Some(idle) = p.sleep_idle_seconds.filter(|&v| v > 0) {
        cmd.extend(["--sleep-idle-seconds".into(), idle.to_string()]);
    }
    if p.metrics {
        cmd.push("--metrics".into());
    }
    Ok(cmd)
}

/// Produce the full launch plan (argv + env + P1 budget) for `llama-server` from `ArgusConfig`.
pub fn plan_llama_server_launch(
    cfg: &ArgusConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    repo_root: Option<&Path>,
) -> Result<LaunchPlan> {
    cfg.validate()?;
    let model_path = cfg.llama_server_model.as_deref().ok_or_else(|| {
        ArgusError::InvalidConfig("llama_server_model must be configured before launch".into())
    })?;
    let model_p = Path::new(model_path);

    let argus_default_bin = default_argus_llama_server(repo_root);
    let binary = resolve_llama_server_binary(cfg.llama_server_bin.as_deref(), repo_root);
    let bin_p = Path::new(&binary);
    let is_local_cuda_bin = argus_default_bin
        .as_deref()
        .map(|d| fs::canonicalize(d).ok() == fs::canonicalize(bin_p).ok() || d == bin_p)
        .unwrap_or(false)
        || binary_has_libargus(bin_p, argus_default_bin.as_deref());
    let has_libargus = binary_has_libargus(bin_p, argus_default_bin.as_deref());

    let layout = if model_p.is_file() {
        inspect_gguf_layout(model_p, false).ok()
    } else {
        None
    };
    let is_next_gen = layout.as_ref().map(|l| l.is_next_gen()).unwrap_or(false);

    let (phys_t, batch_t) = default_cpu_threads();
    let threads = cfg.threads.unwrap_or(phys_t);
    let threads_batch = cfg.threads_batch.unwrap_or(batch_t);

    let mmproj = cfg.mmproj.as_deref();
    let no_mmproj_offload = match cfg.no_mmproj_offload.resolve_explicit() {
        Some(v) => v,
        None => mmproj
            .map(|mm| {
                gpu.available
                    && plan_mmproj_cpu_fallback(
                        model_p,
                        Path::new(mm),
                        gpu.free_mib,
                        cfg.num_ctx,
                        &cfg.kv_cache_type,
                        320.0,
                        has_libargus && !is_next_gen,
                    )
            })
            .unwrap_or(false),
    };
    let mmproj_vram_mib = if !no_mmproj_offload {
        mmproj
            .and_then(|mm| fs::metadata(mm).ok())
            .map(|m| (m.len() as f64 / 1_048_576.0) + 96.0)
            .unwrap_or(0.0)
    } else {
        0.0
    };

    let (auto_ubatch_size, no_op_offload, kq_b_vram_mib) = if is_next_gen {
        let ub = if cfg.num_ctx <= 32_768 && mmproj.is_none() {
            128
        } else if cfg.num_ctx <= 65_536 {
            64
        } else {
            32
        };
        let kqb = (2.0 * 24.0 * f64::from(cfg.num_ctx) * f64::from(ub) * 4.0) / 1_048_576.0 + 350.0;
        (Some(ub), true, kqb)
    } else {
        (None, false, 0.0)
    };
    let ubatch_size = cfg.ubatch_size.or(auto_ubatch_size);

    let extra_lora_dirs: Vec<PathBuf> = cfg
        .lora_dirs
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(PathBuf::from)
        .collect();
    let planned_loras = if model_p.is_file()
        && (cfg.lora_scales.is_some() || cfg.lora_paths.is_some() || cfg.lora_auto_discover)
    {
        plan_multi_lora_scales(
            model_p,
            &MultiLoraPlanRequest {
                free_vram_mib: gpu.available.then_some(gpu.free_mib),
                num_ctx: cfg.num_ctx,
                kv_cache_type: &cfg.kv_cache_type,
                configured_lora_scales: cfg.lora_scales.as_deref(),
                configured_lora_paths: cfg.lora_paths.as_deref(),
                extra_dirs: &extra_lora_dirs,
                repo_root,
                max_adapters: cfg.lora_max_adapters,
                vram_reserve_mib: cfg.vram_reserve_mib.unwrap_or(512.0),
            },
        )
    } else {
        Vec::new()
    };
    let lora_paths_only: Vec<String> = planned_loras.iter().map(|(p, _)| p.clone()).collect();
    let lora_vram_mib = estimate_lora_vram_mib(&lora_paths_only);

    let extra_vram = mmproj_vram_mib + kq_b_vram_mib + lora_vram_mib;
    let explicit_p3_bufs = cfg.p3_buffers.explicit();
    let explicit_kv_offload = cfg.kv_offload.resolve_explicit();
    let raw_load_mode = cfg.load_mode.as_deref();

    let budget_plan = if gpu.available && model_p.is_file() {
        Some(plan_vram_budget(
            model_p,
            &VramPlanRequest {
                free_vram_mib: gpu.free_mib,
                free_ram_mib,
                num_ctx: cfg.num_ctx,
                kv_cache_type: &cfg.kv_cache_type,
                profile: &cfg.vram_profile,
                vram_reserve_mib: cfg.vram_reserve_mib,
                kv_offload: explicit_kv_offload,
                prefer_p3_prefill: has_libargus && !is_next_gen,
                extra_vram_mib: extra_vram,
                explicit_p3_buffers: explicit_p3_bufs,
                explicit_load_mode: if is_local_cuda_bin {
                    raw_load_mode
                } else {
                    None
                },
                explicit_no_host: cfg.no_host,
                cpu_supports_repack: None,
            },
        )?)
    } else {
        None
    };

    let mut n_cpu_moe = cfg.n_cpu_moe;
    let mut tensor_overrides = cfg.tensor_overrides.clone().unwrap_or_default();
    if n_cpu_moe.is_none() && tensor_overrides.is_empty() {
        if let Some(ref bp) = budget_plan {
            n_cpu_moe = bp.n_cpu_moe;
            tensor_overrides = bp.tensor_overrides.clone();
        }
    }

    let kv_offload = if let Some(ex) = explicit_kv_offload {
        ex
    } else if let Some(ref bp) = budget_plan {
        if has_libargus {
            bp.kv_offload
        } else {
            true
        }
    } else if has_libargus && gpu.available {
        if let Some(ref l) = layout {
            !estimate_kv_offload_needed(
                l,
                gpu.free_mib,
                cfg.num_ctx,
                &cfg.kv_cache_type,
                320.0,
                !is_next_gen,
                extra_vram,
            )
        } else {
            true
        }
    } else {
        true
    };

    let mut load_mode = match raw_load_mode {
        None | Some("auto") => {
            if is_local_cuda_bin {
                Some("mmap".to_string())
            } else {
                None
            }
        }
        Some(other) => Some(other.to_string()),
    };
    let mut effective_no_host = cfg.no_host.unwrap_or(false);
    let mut effective_p3_bufs = explicit_p3_bufs;

    if let Some(ref bp) = budget_plan {
        if is_local_cuda_bin {
            if matches!(raw_load_mode, None | Some("auto")) {
                load_mode = bp.load_mode.clone();
            }
            if cfg.no_host.is_none() {
                effective_no_host = bp.no_host;
            }
            if effective_p3_bufs.is_none() {
                effective_p3_bufs = Some(bp.p3_buffers);
            }
        }
    }

    let effective_cache_ram = cfg.cache_ram.or_else(|| is_local_cuda_bin.then_some(1536));
    let slot_dir = runtime_dir().join("slots");
    let slot_save_path = if cfg.slot_cache_enabled && is_local_cuda_bin {
        Some(
            cfg.slot_save_path
                .clone()
                .unwrap_or_else(|| slot_dir.to_string_lossy().into_owned()),
        )
    } else {
        None
    };

    let fallback_lora_paths = if planned_loras.is_empty() {
        cfg.lora_paths.clone().unwrap_or_default()
    } else {
        Vec::new()
    };

    let has_voc = cfg
        .voc_dir
        .as_deref()
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
        || std::env::var("ARGUS_VOC_DIR")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
    let enable_embeddings = cfg.embeddings || has_voc;

    let argv = build_llama_server_command(&ServerCommandParams {
        model_path,
        port: cfg.llama_server_port,
        num_ctx: cfg.num_ctx,
        kv_cache_type: &cfg.kv_cache_type,
        binary: &binary,
        host: "127.0.0.1",
        spec_type: cfg.spec_type.as_deref(),
        spec_draft_n_max: cfg.spec_draft_n_max,
        draft_model: cfg.draft_model.as_deref(),
        flash_attn: &cfg.flash_attn,
        load_mode: load_mode.as_deref(),
        spec_draft_p_min: cfg.spec_draft_p_min,
        n_cpu_moe,
        threads: Some(threads),
        threads_batch: Some(threads_batch),
        webui: cfg.webui && is_local_cuda_bin,
        cache_ram: effective_cache_ram,
        mmproj,
        no_mmproj_offload,
        lora_paths: &fallback_lora_paths,
        lora_scales: &planned_loras,
        lora_init_without_apply: cfg.lora_init_without_apply,
        embeddings: enable_embeddings,
        pooling: enable_embeddings.then_some(if cfg.pooling.trim().is_empty() {
            "last"
        } else {
            cfg.pooling.as_str()
        }),
        no_warmup: cfg.no_warmup && is_local_cuda_bin,
        batch_size: cfg.batch_size,
        tensor_overrides: &tensor_overrides,
        ubatch_size,
        no_op_offload,
        no_host: effective_no_host,
        kv_offload,
        slot_save_path: slot_save_path.as_deref(),
        sleep_idle_seconds: (is_local_cuda_bin && cfg.sleep_idle_seconds > 0)
            .then_some(cfg.sleep_idle_seconds),
        metrics: cfg.metrics && is_local_cuda_bin,
    })?;

    let mut env = BTreeMap::new();
    let mut p3_calibrated = false;
    if is_local_cuda_bin {
        if let Some(bin_dir) = Path::new(&binary).parent().and_then(|p| p.to_str()) {
            let cur_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            env.insert(
                "LD_LIBRARY_PATH".into(),
                format!("{bin_dir}:/opt/cuda/lib64:{cur_ld}"),
            );
        }
        if let Some(coalesce) = cfg.p3_coalesce {
            env.insert(
                "ARGUS_P3_COALESCE".into(),
                if coalesce { "1" } else { "0" }.into(),
            );
        }
    }
    if has_libargus {
        env.insert("ARGUS_AUTO".into(), "1".into());
        env.insert("ARGUS_KV_VRAM_MARGIN".into(), "268435456".into());
        env.insert("ARGUS_P3_LOG".into(), "1".into());
        if let Some(b) = effective_p3_bufs.filter(|&v| v == 1 || v == 2) {
            env.insert("ARGUS_P3_BUFFERS".into(), b.to_string());
        }
        let explicit_min_str = cfg.p3_min_tokens.as_ref().and_then(|v| v.as_env_string());
        let is_auto_min = explicit_min_str
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("auto"))
            .unwrap_or(true);
        if let Some(min_t) = explicit_min_str {
            env.insert("ARGUS_P3_MIN_TOKENS".into(), min_t);
        }
        if is_auto_min {
            if let (Some(ref l), Ok(meta)) = (&layout, fs::metadata(model_p)) {
                let host = HostTelemetry {
                    gpu: gpu.clone(),
                    ram: read_ram_metrics(),
                    cpu: detect_cpu_features(),
                };
                let fp = build_p3_fingerprint(
                    l,
                    meta.len(),
                    &host,
                    load_mode.as_deref(),
                    effective_no_host,
                );
                let prof_path = cfg
                    .p3_profiles_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(default_p3_profiles_path);
                let store = P3ProfileStore::load_optional(&prof_path);
                if let Some(matched) = store.lookup(&fp) {
                    if let Some(curve_env) = format_min_tokens_by_k_env(&matched.min_tokens_by_k) {
                        env.insert("ARGUS_P3_MIN_TOKENS_BY_K".into(), curve_env);
                        p3_calibrated = true;
                    }
                }
            }
        }
        env.insert(
            "ARGUS_MMAP_POLICY".into(),
            cfg.mmap_policy
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("normal")
                .to_string(),
        );
        env.insert("ARGUS_DYNAMIC_RAM".into(), "1".into());
        if let Some(ram_res) = cfg.ram_reserve {
            env.insert("ARGUS_RAM_RESERVE_MIB".into(), ram_res.to_string());
        }
        if let Some(ref vd) = cfg.voc_dir {
            if !vd.trim().is_empty() {
                env.insert("ARGUS_VOC_DIR".into(), vd.trim().to_string());
            }
        }
        if cfg.cuda_graph_ext {
            env.insert("ARGUS_CUDA_GRAPH_EXT".into(), "1".into());
        }
        if cfg.decode_profile > 0 {
            env.insert(
                "ARGUS_DECODE_PROFILE".into(),
                cfg.decode_profile.to_string(),
            );
        }
        if let Some(ut) = cfg.p3_unrepack_threads {
            env.insert("ARGUS_P3_UNREPACK_THREADS".into(), ut.to_string());
        }
        if cfg.ubatch_size.is_some() {
            env.insert("ARGUS_FORCE_UBATCH".into(), "1".into());
        }
    }

    let moe_desc = if !tensor_overrides.is_empty() {
        "loop-core-gpu".to_string()
    } else if let Some(n) = n_cpu_moe {
        format!("ncmoe={n}")
    } else {
        "cpu-moe".to_string()
    };
    let lm_desc = load_mode
        .as_deref()
        .map(|lm| {
            format!(
                ", load={lm}{}",
                if effective_no_host { "+repack" } else { "" }
            )
        })
        .unwrap_or_default();
    let p3_desc = if has_libargus {
        let mut s = effective_p3_bufs
            .map(|b| format!(", p3buf={b}"))
            .unwrap_or_default();
        if p3_calibrated {
            s.push_str(", p3=cal");
        }
        s
    } else {
        String::new()
    };
    let kv_tier_desc = if !kv_offload { " [tiered/-nkvo]" } else { "" };
    let engine_label = if has_libargus {
        "ARGUS CUDA+libargus"
    } else if is_local_cuda_bin {
        "ARGUS CUDA"
    } else {
        "stock"
    };
    let summary = format!(
        "{engine_label}, ctx {}, KV {}{kv_tier_desc}, {moe_desc}, t={threads}/{threads_batch}{lm_desc}{p3_desc}",
        cfg.num_ctx, cfg.kv_cache_type
    );

    Ok(LaunchPlan {
        binary,
        argv,
        env,
        load_mode,
        summary,
        has_libargus,
        budget_plan,
        planned_loras,
    })
}
