//! Native `argus profile` command: fetches Level-1/Level-2 decode roofline counters,
//! expert routing telemetry, and GPU/RAM metrics from `argusd` (or direct `llama-server`).

use std::time::Duration;

use argus_core::telemetry::collect_host_telemetry;
use reqwest::Client;
use serde_json::{json, Value};

pub struct ProfileOptions {
    pub url: String,
    pub api_token: Option<String>,
    pub reset: bool,
    pub reset_expert_stats: bool,
    pub as_json: bool,
}

fn with_auth(req: reqwest::RequestBuilder, api_token: Option<&str>) -> reqwest::RequestBuilder {
    match api_token.filter(|t| !t.trim().is_empty()) {
        Some(tok) => req.bearer_auth(tok),
        None => req,
    }
}

/// Reset profiler/expert counters against either `argusd` (`/api/profile/reset`)
/// or direct `llama-server` (`/argus/reset`).
pub async fn reset_remote_profile(
    client: &Client,
    base_url: &str,
    api_token: Option<&str>,
    reset_profile: bool,
    reset_expert_stats: bool,
) -> Result<Value, String> {
    let base = base_url.trim_end_matches('/');
    let body = json!({
        "profile": reset_profile,
        "expert_stats": reset_expert_stats,
    });
    let r = with_auth(client.post(format!("{base}/api/profile/reset")), api_token)
        .json(&body)
        .timeout(Duration::from_secs(5))
        .send()
        .await;
    if let Ok(resp) = r {
        if resp.status().is_success() {
            return resp
                .json::<Value>()
                .await
                .map_err(|e| format!("reset JSON decode hatası: {e}"));
        }
        if resp.status().as_u16() != 404 {
            return Err(format!("/api/profile/reset HTTP {}", resp.status()));
        }
    }
    let resp = with_auth(client.post(format!("{base}/argus/reset")), api_token)
        .json(&body)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("/argus/reset erişilemedi: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("/argus/reset HTTP {}", resp.status()));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| format!("/argus/reset JSON hatası: {e}"))
}

/// Fetch profiler + expert stats + host telemetry snapshot from `argusd` or direct `llama-server`.
pub async fn fetch_remote_profile(
    client: &Client,
    base_url: &str,
    api_token: Option<&str>,
) -> Result<Value, String> {
    let base = base_url.trim_end_matches('/');
    let r = with_auth(client.get(format!("{base}/api/profile")), api_token)
        .timeout(Duration::from_secs(5))
        .send()
        .await;
    if let Ok(resp) = r {
        if resp.status().is_success() {
            return resp
                .json::<Value>()
                .await
                .map_err(|e| format!("/api/profile JSON hatası: {e}"));
        }
        if resp.status().as_u16() != 404 {
            return Err(format!("/api/profile HTTP {}", resp.status()));
        }
    }

    // Fallback: direct llama-server `/props` + `/argus/expert-stats`
    let props_resp = with_auth(client.get(format!("{base}/props")), api_token)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("{base}/props erişilemedi: {e}"))?;
    if !props_resp.status().is_success() {
        return Err(format!("/props HTTP {}", props_resp.status()));
    }
    let props = props_resp
        .json::<Value>()
        .await
        .map_err(|e| format!("/props JSON hatası: {e}"))?;
    let expert_stats = match with_auth(client.get(format!("{base}/argus/expert-stats")), api_token)
        .timeout(Duration::from_secs(5))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
        _ => None,
    };
    let tel = collect_host_telemetry(true);
    Ok(json!({
        "model_path": props.get("model_path").cloned().unwrap_or(Value::Null),
        "argus": props.get("argus").cloned().unwrap_or(Value::Null),
        "expert_stats": expert_stats,
        "gpu": tel.gpu,
        "ram": tel.ram,
    }))
}

fn fval(obj: &Value, key: &str) -> Option<f64> {
    obj.get(key).and_then(|v| v.as_f64())
}

fn uval(obj: &Value, key: &str) -> Option<u64> {
    obj.get(key).and_then(|v| v.as_u64())
}

pub async fn run_profile(opts: ProfileOptions) -> i32 {
    let client = Client::new();
    let mut reset_result: Option<Value> = None;
    if opts.reset || opts.reset_expert_stats {
        match reset_remote_profile(
            &client,
            &opts.url,
            opts.api_token.as_deref(),
            opts.reset,
            opts.reset_expert_stats,
        )
        .await
        {
            Ok(v) => reset_result = Some(v),
            Err(e) => {
                eprintln!("Profiler sıfırlama hatası: {e}");
                return 1;
            }
        }
    }

    let snap = match fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref()).await {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Profiler okunamadı: {e}");
            return 1;
        }
    };

    if opts.as_json {
        let out = if let Some(rr) = reset_result {
            json!({ "reset": rr, "snapshot": snap })
        } else {
            snap
        };
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return 0;
    }

    let model = snap
        .get("model_path")
        .and_then(|v| v.as_str())
        .unwrap_or("—");
    println!("ARGUS Profile | url={} | model={}", opts.url, model);
    if let Some(gpu) = snap.get("gpu") {
        let gname = gpu
            .get("gpu_name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let used = fval(gpu, "used_mib").unwrap_or(0.0);
        let total = fval(gpu, "total_mib").unwrap_or(0.0);
        println!("GPU: {gname} | VRAM: {used:.0}/{total:.0} MiB");
    }
    if let Some(ram) = snap.get("ram").filter(|v| v.is_object()) {
        let avail = fval(ram, "available_mib").unwrap_or(0.0);
        let total = fval(ram, "total_mib").unwrap_or(0.0);
        println!(
            "RAM: {:.1} GiB available / {:.1} GiB total",
            avail / 1024.0,
            total / 1024.0
        );
    }

    if let Some(argus) = snap.get("argus").filter(|v| v.is_object()) {
        println!(
            "P3: calls={} tokens={} coalesce={} buffers={}",
            uval(argus, "p3_calls").unwrap_or(0),
            uval(argus, "p3_tokens").unwrap_or(0),
            argus
                .get("p3_coalesce")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            uval(argus, "p3_buffers_active").unwrap_or(0),
        );
        if let Some(prof) = argus.get("profile").filter(|v| v.is_object()) {
            let level = uval(prof, "level").unwrap_or(0);
            let toks = uval(prof, "decode_tokens").unwrap_or(0);
            println!(
                "Decode Profiler: level={level} decode_tokens={toks} event_ring_overflows={}",
                uval(prof, "event_ring_overflows").unwrap_or(0)
            );
            if level > 0 && toks > 0 {
                println!(
                    "  wall={:.3} ms | cpu_split={:.3} ms (mmid={:.3}, bar={:.3}, prep={:.3}) | d2h_sync={:.3} ms",
                    fval(prof, "decode_wall_ms").unwrap_or(0.0),
                    fval(prof, "cpu_split_ms").unwrap_or(0.0),
                    fval(prof, "cpu_mmid_compute_ms").unwrap_or(0.0),
                    fval(prof, "cpu_barrier_ms").unwrap_or(0.0),
                    fval(prof, "cpu_mmid_prep_ms").unwrap_or(0.0),
                    fval(prof, "d2h_sync_ms").unwrap_or(0.0),
                );
                println!(
                    "  final_sync={:.3} ms (last_gpu={:.3}, logits_d2h={:.3}) | sample={:.3} ms | gpu_active={:.3} / idle={:.3} ms",
                    fval(prof, "final_sync_ms").unwrap_or(0.0),
                    fval(prof, "last_gpu_split_hw_ms").unwrap_or(0.0),
                    fval(prof, "logits_d2h_hw_ms").unwrap_or(0.0),
                    fval(prof, "sample_ms").unwrap_or(0.0),
                    fval(prof, "gpu_active_hw_ms").unwrap_or(0.0),
                    fval(prof, "gpu_idle_ms").unwrap_or(0.0),
                );
            } else {
                println!("  (Profiler level=0 veya decode_tokens=0; başlatırken `--decode-profile 1|2` veya `ARGUS_DECODE_PROFILE=2` verin)");
            }
        }
    }

    if let Some(es) = snap.get("expert_stats").filter(|v| v.is_object()) {
        let enabled = es.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
        println!(
            "Expert Stats: enabled={enabled} decode_steps={} oob={} trace_drops={}",
            uval(es, "decode_steps").unwrap_or(0),
            uval(es, "oob_events").unwrap_or(0),
            uval(es, "trace_drops").unwrap_or(0),
        );
    }
    0
}
