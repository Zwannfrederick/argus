use std::path::Path;

use argus_core::command::{
    binary_has_libargus, default_argus_llama_server, resolve_llama_server_binary,
};
use argus_core::config::ArgusConfig;
use argus_core::gguf::inspect_gguf_layout;
use argus_core::lora::verify_lora_compatibility;
use argus_core::telemetry::collect_host_telemetry;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: String, // "ok" | "warn" | "fail"
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: Vec<DoctorCheck>,
    pub telemetry: argus_core::telemetry::HostTelemetry,
}

pub fn run_doctor(
    cfg_path: &Path,
    explicit_model: Option<&Path>,
    repo_root: Option<&Path>,
    allow_wake: bool,
) -> DoctorReport {
    let mut checks = Vec::new();
    let mut all_ok = true;

    // 1. Config check
    let cfg = match ArgusConfig::load_or_default(cfg_path) {
        Ok(c) => {
            checks.push(DoctorCheck {
                name: "config".into(),
                status: "ok".into(),
                detail: format!(
                    "schema v{}, host={}:{}, profile={}, kv={}",
                    c.schema_version, c.host, c.port, c.vram_profile, c.kv_cache_type
                ),
            });
            Some(c)
        }
        Err(e) => {
            all_ok = false;
            checks.push(DoctorCheck {
                name: "config".into(),
                status: "fail".into(),
                detail: e.to_string(),
            });
            None
        }
    };

    // 2. Hardware telemetry (D3cold-safe by default!)
    let tel = collect_host_telemetry(allow_wake);
    checks.push(DoctorCheck {
        name: "cpu_simd".into(),
        status: if tel.cpu.supports_repack_q4_0 {
            "ok"
        } else {
            "warn"
        }
        .into(),
        detail: format!(
            "{} ({} logical / ~{} phys) avx2={} avx512f={} avx512vnni={} neon={}",
            tel.cpu.model_name,
            tel.cpu.logical_cores,
            tel.cpu.physical_cores_est,
            tel.cpu.avx2,
            tel.cpu.avx512f,
            tel.cpu.avx512vnni,
            tel.cpu.neon
        ),
    });

    if let Some(ref ram) = tel.ram {
        checks.push(DoctorCheck {
            name: "ram".into(),
            status: if ram.available_mib >= 4096.0 {
                "ok"
            } else {
                "warn"
            }
            .into(),
            detail: format!(
                "{:.1} GiB used / {:.1} GiB total ({:.0} MiB available)",
                ram.used_gib, ram.total_gib, ram.available_mib
            ),
        });
    } else {
        checks.push(DoctorCheck {
            name: "ram".into(),
            status: "warn".into(),
            detail: "could not read /proc/meminfo".into(),
        });
    }

    let gpu_status = if tel.gpu.available || tel.gpu.all_suspended {
        "ok"
    } else {
        "warn"
    };
    let gpu_detail = if tel.gpu.available {
        format!(
            "{} ({}) {:.0}/{:.0} MiB used ({:.0} MiB free)",
            tel.gpu.gpu_name, tel.gpu.source, tel.gpu.used_mib, tel.gpu.total_mib, tel.gpu.free_mib
        )
    } else if tel.gpu.all_suspended {
        format!(
            "{} NVIDIA GPU(s) in D3cold (preserved asleep via sysfs)",
            tel.gpu.gpus.len()
        )
    } else {
        format!("no active NVIDIA GPU ({})", tel.gpu.source)
    };
    checks.push(DoctorCheck {
        name: "gpu".into(),
        status: gpu_status.into(),
        detail: gpu_detail,
    });

    // 3. Backend binary & libargus check
    let explicit_bin = cfg.as_ref().and_then(|c| c.llama_server_bin.as_deref());
    let bin = resolve_llama_server_binary(explicit_bin, repo_root);
    let bin_path = Path::new(&bin);
    let expected_argus = default_argus_llama_server(repo_root);
    let has_bin = bin_path.is_file()
        || std::process::Command::new(&bin)
            .arg("--version")
            .output()
            .is_ok();
    let has_libargus = binary_has_libargus(bin_path, expected_argus.as_deref());
    if !has_bin {
        all_ok = false;
    }
    checks.push(DoctorCheck {
        name: "backend_binary".into(),
        status: if has_bin { "ok" } else { "fail" }.into(),
        detail: format!("{bin} (found={has_bin}, libargus={has_libargus})"),
    });

    // 4. Model & LoRA compatibility check
    let model_path = explicit_model.map(|p| p.to_path_buf()).or_else(|| {
        cfg.as_ref()
            .and_then(|c| c.llama_server_model.as_deref())
            .map(std::path::PathBuf::from)
    });
    if let Some(mp) = model_path {
        match inspect_gguf_layout(&mp, false) {
            Ok(layout) => {
                checks.push(DoctorCheck {
                    name: "model".into(),
                    status: "ok".into(),
                    detail: format!(
                        "{} (arch={}, layers={}, moe_layers={}, moe_q4_0={}, p3_arena={:.1} MiB)",
                        mp.display(),
                        layout.architecture,
                        layout.block_count,
                        layout.moe_layers_mib.len(),
                        layout.moe_q4_0,
                        layout.p3_arena_mib
                    ),
                });
                if let Some(ref c) = cfg {
                    if let Some(ref scales) = c.lora_scales {
                        for entry in scales {
                            let (lp, scale) = entry.as_pair();
                            let ver = verify_lora_compatibility(Path::new(lp), &mp);
                            if !ver.compatible {
                                all_ok = false;
                            }
                            checks.push(DoctorCheck {
                                name: format!("lora:{lp}"),
                                status: if ver.compatible { "ok" } else { "fail" }.into(),
                                detail: format!("scale={scale} ({})", ver.reason),
                            });
                        }
                    }
                }
            }
            Err(e) => {
                all_ok = false;
                checks.push(DoctorCheck {
                    name: "model".into(),
                    status: "fail".into(),
                    detail: format!("{}: {e}", mp.display()),
                });
            }
        }
    } else {
        checks.push(DoctorCheck {
            name: "model".into(),
            status: "warn".into(),
            detail: "no model configured yet (pass --model or configure config.json)".into(),
        });
    }

    DoctorReport {
        ok: all_ok,
        checks,
        telemetry: tel,
    }
}
