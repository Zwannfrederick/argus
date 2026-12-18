//! Validated `llama-server` command-line argument builder.

use std::path::Path;

use crate::config::LLAMA_KV_CACHE_TYPES;
use crate::error::{ArgusError, Result};
use crate::gguf::inspect_gguf_layout;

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
    (!kept.is_empty()).then(|| kept.join(","))
}

#[derive(Debug, Clone)]
pub struct ServerCommandParams<'a> {
    pub model_path: &'a str,
    pub port: u16,
    pub num_ctx: u32,
    pub kv_cache_type: &'a str,
    pub binary: &'a str,
    pub host: &'a str,
    pub device: Option<&'a str>,
    pub n_gpu_layers: i32,
    pub use_upstream_fit: bool,
    pub fit_target_mib: Option<u32>,
    pub emit_cpu_moe: bool,
    pub spec_type: Option<&'a str>,
    pub spec_draft_n_max: u32,
    pub draft_model: Option<&'a str>,
    pub flash_attn: &'a str,
    pub load_mode: Option<&'a str>,
    pub lazy_mode: Option<&'a str>,
    pub spec_draft_p_min: Option<f64>,
    pub n_cpu_moe: Option<usize>,
    pub threads: Option<usize>,
    pub threads_batch: Option<usize>,
    pub cpu_mask: Option<&'a str>,
    pub numa: Option<&'a str>,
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

impl<'a> Default for ServerCommandParams<'a> {
    fn default() -> Self {
        Self {
            model_path: "",
            port: 8080,
            num_ctx: 32_768,
            kv_cache_type: "q4_0",
            binary: "llama-server",
            host: "127.0.0.1",
            device: None,
            n_gpu_layers: 99,
            use_upstream_fit: false,
            fit_target_mib: None,
            emit_cpu_moe: false,
            spec_type: None,
            spec_draft_n_max: 4,
            draft_model: None,
            flash_attn: "on",
            load_mode: None,
            lazy_mode: None,
            spec_draft_p_min: None,
            n_cpu_moe: None,
            threads: None,
            threads_batch: None,
            cpu_mask: None,
            numa: None,
            webui: false,
            cache_ram: None,
            mmproj: None,
            no_mmproj_offload: false,
            lora_paths: &[],
            lora_scales: &[],
            lora_init_without_apply: false,
            embeddings: false,
            pooling: None,
            no_warmup: true,
            batch_size: None,
            tensor_overrides: &[],
            ubatch_size: None,
            no_op_offload: false,
            no_host: false,
            kv_offload: true,
            slot_save_path: None,
            sleep_idle_seconds: None,
            metrics: true,
        }
    }
}

fn format_scale_g(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Build validated `llama-server` argv vector for any supported model architecture & placement mode.
pub fn build_llama_server_command(p: &ServerCommandParams<'_>) -> Result<Vec<String>> {
    if !LLAMA_KV_CACHE_TYPES.contains(&p.kv_cache_type) {
        return Err(ArgusError::InvalidConfig(format!(
            "kv_cache_type must be one of {}; got {:?}",
            LLAMA_KV_CACHE_TYPES.join(", "),
            p.kv_cache_type
        )));
    }
    let effective_spec = if p.draft_model.is_some() {
        p.spec_type.map(str::to_string)
    } else {
        sanitize_spec_type(p.spec_type, Some(Path::new(p.model_path)))
    };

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
    cmd.extend(["-c".into(), p.num_ctx.to_string()]);

    if let Some(dev) = p.device.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.extend(["--device".into(), dev.to_string()]);
    }

    if p.use_upstream_fit {
        cmd.extend(["--fit".into(), "on".into()]);
        if let Some(target) = p.fit_target_mib {
            cmd.extend(["--fit-target".into(), target.to_string()]);
        }
    } else if p.n_gpu_layers >= 0 {
        cmd.extend(["-ngl".into(), p.n_gpu_layers.to_string()]);
    }

    for ov in p.tensor_overrides {
        cmd.extend(["-ot".into(), ov.clone()]);
    }
    if p.emit_cpu_moe && p.n_cpu_moe.is_none() && p.tensor_overrides.is_empty() {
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
    if let Some(mask) = p.cpu_mask.filter(|s| !s.trim().is_empty()) {
        cmd.extend(["--cpu-mask".into(), mask.trim().to_string()]);
    }
    if let Some(numa) = p.numa.filter(|s| !s.trim().is_empty()) {
        cmd.extend(["--numa".into(), numa.trim().to_string()]);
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
    if let Some(lz) = p.lazy_mode.filter(|s| !s.is_empty()) {
        cmd.extend(["--lazy-mode".into(), lz.to_string()]);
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
    if !p.kv_offload && p.n_gpu_layers != 0 {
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
