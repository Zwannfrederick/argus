//! Native Waybar custom module JSON producer (`argus status --waybar`).
//!
//! Design guarantees:
//! - Short HTTP timeout (500ms connect, 600ms total) so Waybar is never blocked.
//! - Zero Python, zero `jq`, zero external runtime dependencies.
//! - Never wakes a D3cold GPU when the daemon is offline (reads only `/proc/meminfo`).
//! - Never leaks API keys, bearer tokens, or internal key paths into output/tooltip.
//! - Always emits valid Waybar JSON (even when `argusd` is stopped) so the module never disappears.

use std::path::Path;
use std::time::Duration;

use argus_core::config::ArgusConfig;
use argus_core::telemetry::read_ram_metrics;
use serde::Serialize;
use serde_json::Value;

use crate::read_live_pid;

const HTTP_CONNECT_TIMEOUT_MS: u64 = 500;
const HTTP_REQUEST_TIMEOUT_MS: u64 = 600;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WaybarOutput {
    pub text: String,
    pub alt: String,
    pub tooltip: String,
    pub class: Vec<String>,
}

fn redact_secret(text: &str, secret: Option<&str>) -> String {
    let mut cleaned = text.to_string();
    if let Some(tok) = secret.map(str::trim).filter(|s| !s.is_empty()) {
        cleaned = cleaned.replace(tok, "[REDACTED]");
    }
    if cleaned.contains("backend.key") {
        cleaned = cleaned.replace("backend.key", "[REDACTED]");
    }
    cleaned
}

fn configured_model_stem(cfg: &ArgusConfig) -> Option<String> {
    cfg.llama_server_model
        .as_deref()
        .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}

fn format_vram_line(status: &Value) -> String {
    let Some(vram) = status.get("vram").and_then(|v| v.as_object()) else {
        return "VRAM: — (D3cold / uyku veya CPU-only)".into();
    };
    let used = vram.get("used_mib").and_then(|v| v.as_u64());
    let total = vram.get("total_mib").and_then(|v| v.as_u64());
    let gpu_name = vram
        .get("gpu_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    match (used, total) {
        (Some(u), Some(t)) if t > 0 => {
            let pct = ((u as f64 / t as f64) * 100.0).round() as u64;
            match gpu_name {
                Some(name) => format!("VRAM: {u} / {t} MiB ({pct}%) — {name}"),
                None => format!("VRAM: {u} / {t} MiB ({pct}%)"),
            }
        }
        _ => "VRAM: — (D3cold / uyku veya CPU-only)".into(),
    }
}

fn format_ram_line_from_status(status: &Value) -> Option<String> {
    let ram = status.get("ram")?.as_object()?;
    let used = ram.get("used_gib")?.as_f64()?;
    let total = ram.get("total_gib")?.as_f64()?;
    let avail_gib = ram
        .get("available_mib")
        .and_then(|v| v.as_f64())
        .map(|m| m / 1024.0);
    match avail_gib {
        Some(avail) => Some(format!(
            "RAM: {used:.1} / {total:.1} GiB ({avail:.1} GiB boş)"
        )),
        None => Some(format!("RAM: {used:.1} / {total:.1} GiB")),
    }
}

fn format_ram_line_local() -> String {
    match read_ram_metrics() {
        Some(r) => format!(
            "RAM: {:.1} / {:.1} GiB ({:.1} GiB boş)",
            r.used_gib,
            r.total_gib,
            r.available_mib / 1024.0
        ),
        None => "RAM: —".into(),
    }
}

/// Convert a live `/api/status` JSON payload into a 5-state Waybar output.
pub fn format_from_live_status(status: &Value, cfg: &ArgusConfig) -> WaybarOutput {
    let backend_ok = status
        .get("backend_ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let busy = status
        .get("busy")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let sup = status.get("supervisor");
    let sup_state = sup
        .and_then(|s| s.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or(if backend_ok { "READY" } else { "OFF" });
    let sup_pid = sup.and_then(|s| s.get("pid")).and_then(|v| v.as_u64());
    let launch_summary = sup
        .and_then(|s| s.get("launch_summary"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let last_error = sup
        .and_then(|s| s.get("last_error"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let active_model = status
        .get("model_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && *s != "Yüklü değil")
        .map(|s| s.to_string())
        .or_else(|| {
            status
                .get("configured_model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .or_else(|| configured_model_stem(cfg))
        .unwrap_or_else(|| "Model seçilmedi".into());

    let (text, alt, class, state_label) = if backend_ok && busy {
        (
            "󰚩 ARGUS · GEN".to_string(),
            "generating".to_string(),
            vec!["generating".to_string(), "ready".to_string()],
            "Üretiyor (Generating)",
        )
    } else if backend_ok {
        (
            "󰚩 ARGUS".to_string(),
            "ready".to_string(),
            vec!["ready".to_string()],
            "Hazır (Ready)",
        )
    } else if matches!(sup_state, "STARTING" | "RESTARTING") {
        (
            "󰚩 ARGUS · LOAD".to_string(),
            "loading".to_string(),
            vec!["loading".to_string(), "starting".to_string()],
            "Yükleniyor (Loading)",
        )
    } else if sup_state == "ERROR" {
        (
            "󰚩 ARGUS · ERR".to_string(),
            "error".to_string(),
            vec!["error".to_string()],
            "Hata (Error)",
        )
    } else {
        (
            "󰚩 ARGUS · OFF".to_string(),
            "stopped".to_string(),
            vec!["stopped".to_string(), "offline".to_string()],
            "Durduruldu (Stopped)",
        )
    };

    let backend_line = match (sup_state, sup_pid) {
        (s, Some(pid)) => format!("Backend: {s} (pid {pid})"),
        (s, None) => format!("Backend: {s}"),
    };

    let mut lines = vec![
        format!("ARGUS — {state_label}"),
        format!("Model: {active_model}"),
        format_vram_line(status),
        format_ram_line_from_status(status).unwrap_or_else(format_ram_line_local),
    ];
    if let Some(summary) = launch_summary {
        lines.push(format!("Placement: {summary}"));
    }
    lines.push(backend_line);
    if let Some(err) = last_error {
        let short_err: String = err.chars().take(120).collect();
        lines.push(format!("Hata: {short_err}"));
    }
    lines.push("Sol tık: WebUI | Sağ tık: Başlat/Durdur".into());

    let tooltip = redact_secret(&lines.join("\n"), cfg.api_token.as_deref());
    WaybarOutput {
        text,
        alt,
        tooltip,
        class,
    }
}

/// Produce Waybar JSON when `argusd` is unreachable or returned a non-success HTTP status.
/// Never touches NVML / PCIe GPU wake paths.
pub fn format_offline_or_http_error(
    cfg: &ArgusConfig,
    gw_pid: Option<i32>,
    http_status: Option<u16>,
    ram_line: String,
) -> WaybarOutput {
    let model = configured_model_stem(cfg).unwrap_or_else(|| "Model seçilmedi".into());
    if let Some(code) = http_status {
        let lines = [
            format!("ARGUS — Hata (HTTP {code})"),
            format!("Model: {model}"),
            "VRAM: — (sorgulanmadı)".into(),
            ram_line,
            format!("Backend: HTTP {code} (http://{}:{})", cfg.host, cfg.port),
            "Sol tık: WebUI | Sağ tık: Başlat/Durdur".into(),
        ];
        return WaybarOutput {
            text: "󰚩 ARGUS · ERR".into(),
            alt: "error".into(),
            tooltip: redact_secret(&lines.join("\n"), cfg.api_token.as_deref()),
            class: vec!["error".into()],
        };
    }

    if let Some(pid) = gw_pid {
        let lines = [
            "ARGUS — Yükleniyor (Loading)".into(),
            format!("Model: {model}"),
            "VRAM: — (uyandırılmadı)".into(),
            ram_line,
            format!("Backend: STARTING (argusd pid {pid})"),
            "Sol tık: WebUI | Sağ tık: Başlat/Durdur".into(),
        ];
        return WaybarOutput {
            text: "󰚩 ARGUS · LOAD".into(),
            alt: "loading".into(),
            tooltip: redact_secret(&lines.join("\n"), cfg.api_token.as_deref()),
            class: vec!["loading".into(), "starting".into()],
        };
    }

    let lines = [
        "ARGUS — Kapalı (Stopped)".into(),
        format!("Model: {model}"),
        "VRAM: uyku / sorgulanmadı (GPU uyandırılmadı)".into(),
        ram_line,
        "Backend: STOPPED (argusd.service kapalı)".into(),
        "Sol tık: WebUI | Sağ tık: Başlat/Durdur".into(),
    ];
    WaybarOutput {
        text: "󰚩 ARGUS · OFF".into(),
        alt: "stopped".into(),
        tooltip: redact_secret(&lines.join("\n"), cfg.api_token.as_deref()),
        class: vec!["stopped".into(), "offline".into()],
    }
}

pub async fn query_waybar_status(cfg: &ArgusConfig, rt_dir: &Path) -> WaybarOutput {
    let url = format!("http://{}:{}/api/status", cfg.host, cfg.port);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(HTTP_CONNECT_TIMEOUT_MS))
        .timeout(Duration::from_millis(HTTP_REQUEST_TIMEOUT_MS))
        .build();

    if let Ok(client) = client {
        let mut req = client.get(&url);
        if let Some(ref tok) = cfg.api_token {
            if !tok.trim().is_empty() {
                req = req.bearer_auth(tok);
            }
        }
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    return format_from_live_status(&val, cfg);
                }
            } else {
                return format_offline_or_http_error(
                    cfg,
                    read_live_pid(&rt_dir.join("gateway.pid")),
                    Some(resp.status().as_u16()),
                    format_ram_line_local(),
                );
            }
        }
    }

    let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
    format_offline_or_http_error(cfg, gw_pid, None, format_ram_line_local())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_cfg() -> ArgusConfig {
        ArgusConfig {
            llama_server_model: Some("/models/Qwen3.6-35B-A3B.gguf".into()),
            api_token: Some("top_secret_bearer_token_999".into()),
            ..Default::default()
        }
    }

    #[test]
    fn distinguishes_all_five_waybar_states_and_redacts_secrets() {
        let cfg = sample_cfg();

        // 1. Ready
        let ready = format_from_live_status(
            &json!({
                "backend_ok": true,
                "busy": false,
                "model_name": "Qwen3.6-35B-A3B",
                "vram": {"used_mib": 2116, "total_mib": 4096, "gpu_name": "RTX 3050 Ti"},
                "ram": {"used_gib": 21.4, "total_gib": 31.1, "available_mib": 9932.8},
                "supervisor": {
                    "state": "READY",
                    "pid": 4242,
                    "launch_summary": "balanced | CPU_REPACK | p3buf=2"
                }
            }),
            &cfg,
        );
        assert_eq!(ready.alt, "ready");
        assert_eq!(ready.class, vec!["ready"]);
        assert!(ready.tooltip.contains("Qwen3.6-35B-A3B"));
        assert!(ready.tooltip.contains("2116 / 4096 MiB"));
        assert!(ready.tooltip.contains("CPU_REPACK"));
        assert!(!ready.tooltip.contains("top_secret_bearer_token_999"));

        // 2. Generating
        let generating = format_from_live_status(
            &json!({
                "backend_ok": true,
                "busy": true,
                "model_name": "Qwen3.6-35B-A3B",
                "supervisor": {"state": "READY", "pid": 4242}
            }),
            &cfg,
        );
        assert_eq!(generating.alt, "generating");
        assert_eq!(generating.class, vec!["generating", "ready"]);
        assert!(generating.text.contains("GEN"));

        // 3. Loading
        let loading = format_from_live_status(
            &json!({
                "backend_ok": false,
                "busy": false,
                "model_name": "Yüklü değil",
                "configured_model": "Qwen3.6-35B-A3B",
                "supervisor": {
                    "state": "STARTING",
                    "pid": 4243,
                    "launch_summary": "balanced | mmap"
                }
            }),
            &cfg,
        );
        assert_eq!(loading.alt, "loading");
        assert_eq!(loading.class, vec!["loading", "starting"]);
        assert!(loading.tooltip.contains("Qwen3.6-35B-A3B"));

        // 4. Error (also verifies secret redaction in error string)
        let err = format_from_live_status(
            &json!({
                "backend_ok": false,
                "busy": false,
                "supervisor": {
                    "state": "ERROR",
                    "last_error": "auth failed for top_secret_bearer_token_999 and backend.key"
                }
            }),
            &cfg,
        );
        assert_eq!(err.alt, "error");
        assert_eq!(err.class, vec!["error"]);
        assert!(!err.tooltip.contains("top_secret_bearer_token_999"));
        assert!(!err.tooltip.contains("backend.key"));
        assert!(err.tooltip.contains("[REDACTED]"));

        // 5. Stopped (daemon unreachable & no live PID)
        let stopped = format_offline_or_http_error(&cfg, None, None, "RAM: 4.0 / 31.1 GiB".into());
        assert_eq!(stopped.alt, "stopped");
        assert_eq!(stopped.class, vec!["stopped", "offline"]);
        assert!(stopped.tooltip.contains("GPU uyandırılmadı"));
        assert!(!stopped.tooltip.contains("top_secret_bearer_token_999"));
    }

    #[test]
    fn offline_with_live_gateway_pid_reports_loading_not_stopped() {
        let cfg = sample_cfg();
        let boot =
            format_offline_or_http_error(&cfg, Some(9999), None, "RAM: 6.0 / 31.1 GiB".into());
        assert_eq!(boot.alt, "loading");
        assert_eq!(boot.class, vec!["loading", "starting"]);
        assert!(boot.tooltip.contains("9999"));
    }
}
