//! Native `argus bench` command: reproducible throughput, TTFT, P3 prefill sweep,
//! VRAM/RAM peak, and Level-1/2 profiler benchmark runner (zero Python required).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use argus_core::gguf::inspect_gguf_layout;
use argus_core::p3_profiles::{
    build_p3_fingerprint, default_p3_profiles_path, P3CalibrationProfile, P3ProfileStore,
};
use argus_core::telemetry::collect_host_telemetry;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::profile::{fetch_remote_profile, reset_remote_profile};

pub struct BenchOptions {
    pub url: String,
    pub api_token: Option<String>,
    pub model_path: Option<PathBuf>,
    pub ks: Vec<u32>,
    pub repeats: usize,
    pub warmups: usize,
    pub prompt_tokens: usize,
    pub gen_tokens: u32,
    pub thinking: bool,
    pub cache_prompt: bool,
    pub p3_sweep: Vec<usize>,
    pub save_p3_profile: bool,
    pub load_mode: String,
    pub out_path: Option<PathBuf>,
    pub as_json: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsSummary {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub iqr: f64,
    pub iqr_pct: f64,
    pub stddev: f64,
    pub min: f64,
    pub max: f64,
    pub samples: Vec<f64>,
}

pub fn summarize_stats(samples: &[f64]) -> StatsSummary {
    if samples.is_empty() {
        return StatsSummary {
            n: 0,
            mean: 0.0,
            median: 0.0,
            p95: 0.0,
            iqr: 0.0,
            iqr_pct: 0.0,
            stddev: 0.0,
            min: 0.0,
            max: 0.0,
            samples: Vec::new(),
        };
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mean = s.iter().sum::<f64>() / n as f64;
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let q1 = s[((n.saturating_sub(1)) as f64 * 0.25) as usize];
    let q3 = s[((n.saturating_sub(1)) as f64 * 0.75) as usize];
    let iqr = q3 - q1;
    let p95_idx = ((0.95 * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = s[p95_idx];
    let stddev = if n > 1 {
        let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0;
    StatsSummary {
        n,
        mean: r4(mean),
        median: r4(median),
        p95: r4(p95),
        iqr: r4(iqr),
        iqr_pct: if median.abs() > 1e-9 {
            ((iqr / median) * 100.0 * 1000.0).round() / 1000.0
        } else {
            0.0
        },
        stddev: r4(stddev),
        min: r4(s[0]),
        max: r4(s[n - 1]),
        samples: samples.iter().map(|&x| r4(x)).collect(),
    }
}

fn build_synthetic_prompt(target_tokens: usize, tag: &str) -> String {
    let base = "Adaptive MoE inference balances GPU attention and CPU routed experts across DDR4 bandwidth and PCIe latency. ";
    // Roughly ~20 tokens per sentence; scale deterministically to hit target token budget.
    let reps = (target_tokens / 19).max(1);
    let mut s = String::with_capacity(reps * base.len() + 128);
    for i in 0..reps {
        s.push_str(&format!("[{tag}:{i}] {base}"));
    }
    s.push_str("\nSummarize the key hardware bottleneck in two concise sentences.");
    s
}

#[derive(Debug, Clone)]
struct SingleCallMetrics {
    ttft_ms: f64,
    wall_ms: f64,
    prompt_n: u64,
    cache_n: u64,
    predicted_n: u64,
    prompt_ms: f64,
    prompt_tok_s: f64,
    decode_tok_s: f64,
}

struct StreamCallParams<'a> {
    base_url: &'a str,
    api_token: Option<&'a str>,
    prompt: &'a str,
    moe_top_k: u32,
    gen_tokens: u32,
    thinking: bool,
    cache_prompt: bool,
}

async fn run_streaming_call(
    client: &Client,
    params: StreamCallParams<'_>,
) -> Result<SingleCallMetrics, String> {
    let url = format!(
        "{}/v1/chat/completions",
        params.base_url.trim_end_matches('/')
    );
    let payload = json!({
        "messages": [{"role": "user", "content": params.prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": params.gen_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
        "cache_prompt": params.cache_prompt,
        "moe_top_k": params.moe_top_k,
        "chat_template_kwargs": { "enable_thinking": params.thinking },
    });

    let t0 = Instant::now();
    let mut req = client
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(300));
    if let Some(tok) = params.api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("POST {url} hatası: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code}: {txt}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ttft_ms: Option<f64> = None;
    let mut chunks_with_text: u64 = 0;
    let mut timings: Option<Value> = None;
    let mut usage: Option<Value> = None;

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("SSE akış hatası: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let raw = data.trim();
            if raw.is_empty() || raw == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                if let Some(t) = v.get("timings").filter(|t| t.is_object()) {
                    timings = Some(t.clone());
                }
                if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                    usage = Some(u.clone());
                }
                let has_delta = v
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .map(|d| {
                        d.get("content")
                            .and_then(|s| s.as_str())
                            .map(|s| !s.is_empty())
                            .unwrap_or(false)
                            || d.get("reasoning_content")
                                .and_then(|s| s.as_str())
                                .map(|s| !s.is_empty())
                                .unwrap_or(false)
                    })
                    .unwrap_or(false);
                if has_delta {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    chunks_with_text += 1;
                }
            }
        }
    }

    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(wall_ms);

    let (prompt_n, cache_n, predicted_n, prompt_ms, prompt_tok_s, _decode_ms, decode_tok_s) =
        if let Some(ref tim) = timings {
            let pn = tim.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0);
            let cn = tim.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
            let gn = tim
                .get("predicted_n")
                .and_then(|v| v.as_u64())
                .unwrap_or(chunks_with_text);
            let pms = tim
                .get("prompt_ms")
                .and_then(|v| v.as_f64())
                .unwrap_or(ttft);
            let ptps = tim
                .get("prompt_per_second")
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| {
                    if pms > 0.0 {
                        pn as f64 * 1000.0 / pms
                    } else {
                        0.0
                    }
                });
            let dms = tim
                .get("predicted_ms")
                .and_then(|v| v.as_f64())
                .unwrap_or((wall_ms - ttft).max(0.0));
            let dtps = tim
                .get("predicted_per_second")
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| {
                    if dms > 0.0 {
                        gn as f64 * 1000.0 / dms
                    } else {
                        0.0
                    }
                });
            (pn, cn, gn, pms, ptps, dms, dtps)
        } else {
            let pn = usage
                .as_ref()
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let gn = usage
                .as_ref()
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(chunks_with_text);
            let dms = (wall_ms - ttft).max(1e-3);
            let dtps = if gn > 1 {
                (gn - 1) as f64 * 1000.0 / dms
            } else {
                0.0
            };
            let ptps = if ttft > 0.0 {
                pn as f64 * 1000.0 / ttft
            } else {
                0.0
            };
            (pn, 0, gn, ttft, ptps, dms, dtps)
        };

    Ok(SingleCallMetrics {
        ttft_ms: ttft,
        wall_ms,
        prompt_n,
        cache_n,
        predicted_n,
        prompt_ms,
        prompt_tok_s,
        decode_tok_s,
    })
}

pub async fn run_bench(opts: BenchOptions) -> i32 {
    if opts.ks.is_empty() || opts.repeats == 0 {
        eprintln!("--ks boş olamaz ve --repeats >= 1 olmalıdır.");
        return 2;
    }
    let client = Client::new();
    let tel_start = collect_host_telemetry(true);
    let mut peak_vram_mib = tel_start.gpu.used_mib;
    let mut min_avail_ram_mib = tel_start
        .ram
        .as_ref()
        .map(|r| r.available_mib)
        .unwrap_or(0.0);

    let mut per_k = serde_json::Map::new();

    for &k in &opts.ks {
        for w in 0..opts.warmups {
            let wp = build_synthetic_prompt(opts.prompt_tokens.min(64), &format!("w{k}_{w}"));
            if let Err(e) = run_streaming_call(
                &client,
                StreamCallParams {
                    base_url: &opts.url,
                    api_token: opts.api_token.as_deref(),
                    prompt: &wp,
                    moe_top_k: k,
                    gen_tokens: 16,
                    thinking: opts.thinking,
                    cache_prompt: opts.cache_prompt,
                },
            )
            .await
            {
                eprintln!("Warmup hatası (K={k}): {e}");
                return 1;
            }
        }

        let _ =
            reset_remote_profile(&client, &opts.url, opts.api_token.as_deref(), true, false).await;

        let mut decode_tps = Vec::with_capacity(opts.repeats);
        let mut prompt_tps = Vec::with_capacity(opts.repeats);
        let mut ttfts = Vec::with_capacity(opts.repeats);
        let mut wall_ms_list = Vec::with_capacity(opts.repeats);
        let mut prompt_ns = Vec::with_capacity(opts.repeats);
        let mut cache_ns = Vec::with_capacity(opts.repeats);
        let mut pred_ns = Vec::with_capacity(opts.repeats);

        for r_idx in 0..opts.repeats {
            let prompt = build_synthetic_prompt(opts.prompt_tokens, &format!("k{k}_r{r_idx}"));
            match run_streaming_call(
                &client,
                StreamCallParams {
                    base_url: &opts.url,
                    api_token: opts.api_token.as_deref(),
                    prompt: &prompt,
                    moe_top_k: k,
                    gen_tokens: opts.gen_tokens,
                    thinking: opts.thinking,
                    cache_prompt: opts.cache_prompt,
                },
            )
            .await
            {
                Ok(m) => {
                    decode_tps.push(m.decode_tok_s);
                    prompt_tps.push(m.prompt_tok_s);
                    ttfts.push(m.ttft_ms);
                    wall_ms_list.push(m.wall_ms);
                    prompt_ns.push(m.prompt_n);
                    cache_ns.push(m.cache_n);
                    pred_ns.push(m.predicted_n);
                }
                Err(e) => {
                    eprintln!("Benchmark çağrısı başarısız (K={k}, iter={r_idx}): {e}");
                    return 1;
                }
            }
            let cur = collect_host_telemetry(true);
            peak_vram_mib = peak_vram_mib.max(cur.gpu.used_mib);
            if let Some(ram) = cur.ram {
                if min_avail_ram_mib == 0.0 || ram.available_mib < min_avail_ram_mib {
                    min_avail_ram_mib = ram.available_mib;
                }
            }
        }

        let prof_snap = fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
            .await
            .ok();
        let prof_argus = prof_snap
            .as_ref()
            .and_then(|v| v.get("argus"))
            .cloned()
            .unwrap_or(Value::Null);

        per_k.insert(
            format!("K{k}"),
            json!({
                "moe_top_k": k,
                "decode_tok_s": summarize_stats(&decode_tps),
                "prompt_tok_s": summarize_stats(&prompt_tps),
                "ttft_ms": summarize_stats(&ttfts),
                "wall_ms": summarize_stats(&wall_ms_list),
                "prompt_n_last": prompt_ns.last().copied().unwrap_or(0),
                "cache_n_last": cache_ns.last().copied().unwrap_or(0),
                "predicted_n_last": pred_ns.last().copied().unwrap_or(0),
                "argus_profile": prof_argus,
            }),
        );
    }

    // Optional P3 prefill length sweep across requested token sizes and K values
    let mut p3_sweep_results = Vec::new();
    let mut suggested_min_by_k: BTreeMap<u32, u32> = BTreeMap::new();
    if !opts.p3_sweep.is_empty() {
        for &k in &opts.ks {
            let mut best_k_thresh: Option<u32> = None;
            for &ptok in &opts.p3_sweep {
                let prompt = build_synthetic_prompt(ptok, &format!("p3_k{k}_{ptok}"));
                let before_p3 = fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
                    .await
                    .ok()
                    .and_then(|v| v.pointer("/argus/p3_calls").and_then(|c| c.as_u64()))
                    .unwrap_or(0);
                match run_streaming_call(
                    &client,
                    StreamCallParams {
                        base_url: &opts.url,
                        api_token: opts.api_token.as_deref(),
                        prompt: &prompt,
                        moe_top_k: k,
                        gen_tokens: 16,
                        thinking: false,
                        cache_prompt: false,
                    },
                )
                .await
                {
                    Ok(m) => {
                        let after_p3 =
                            fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
                                .await
                                .ok()
                                .and_then(|v| v.pointer("/argus/p3_calls").and_then(|c| c.as_u64()))
                                .unwrap_or(before_p3);
                        let p3_triggered = after_p3 > before_p3;
                        if p3_triggered && best_k_thresh.is_none() {
                            best_k_thresh = Some(m.prompt_n.min(u32::MAX as u64) as u32);
                        }
                        p3_sweep_results.push(json!({
                            "moe_top_k": k,
                            "target_prompt_tokens": ptok,
                            "actual_prompt_n": m.prompt_n,
                            "prompt_ms": (m.prompt_ms * 100.0).round() / 100.0,
                            "prompt_tok_s": (m.prompt_tok_s * 100.0).round() / 100.0,
                            "ttft_ms": (m.ttft_ms * 100.0).round() / 100.0,
                            "decode_tok_s": (m.decode_tok_s * 100.0).round() / 100.0,
                            "p3_calls_delta": after_p3.saturating_sub(before_p3),
                        }));
                    }
                    Err(e) => {
                        eprintln!("P3 sweep hatası (K={k}, ptok={ptok}): {e}");
                        return 1;
                    }
                }
            }
            if let Some(th) = best_k_thresh {
                suggested_min_by_k.insert(k, th);
            }
        }
    }

    let mut saved_profile_path: Option<String> = None;
    if opts.save_p3_profile {
        if let Some(ref mp) = opts.model_path {
            if let Ok(layout) = inspect_gguf_layout(mp, false) {
                let file_size = fs::metadata(mp).map(|m| m.len()).unwrap_or(0);
                let is_repack = opts.load_mode != "mmap";
                let lm_opt = if is_repack { "none" } else { "mmap" };
                let fp =
                    build_p3_fingerprint(&layout, file_size, &tel_start, Some(lm_opt), is_repack);
                let prof = P3CalibrationProfile {
                    fingerprint: fp,
                    min_tokens_by_k: suggested_min_by_k.clone(),
                    measured_at: Some(format!(
                        "unix:{}",
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                    )),
                    notes: Some("calibrated by argus bench".into()),
                };
                let store_path = default_p3_profiles_path();
                let mut store = P3ProfileStore::load_optional(&store_path);
                store.upsert(prof);
                if let Err(e) = store.save(&store_path) {
                    eprintln!("P3 profili kaydedilemedi: {e}");
                } else {
                    saved_profile_path = Some(store_path.to_string_lossy().into_owned());
                }
            }
        }
    }

    let tel_end = collect_host_telemetry(true);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let report = json!({
        "tool": "argus-bench",
        "version": argus_core::VERSION,
        "timestamp_unix_s": ts_unix,
        "config": {
            "url": opts.url,
            "model_path": opts.model_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "ks": opts.ks,
            "repeats": opts.repeats,
            "warmups": opts.warmups,
            "prompt_tokens": opts.prompt_tokens,
            "gen_tokens": opts.gen_tokens,
            "thinking": opts.thinking,
            "cache_prompt": opts.cache_prompt,
            "p3_sweep": opts.p3_sweep,
        },
        "hardware": {
            "gpu_name": tel_start.gpu.gpu_name,
            "gpu_total_mib": tel_start.gpu.total_mib,
            "gpu_vram_start_mib": tel_start.gpu.used_mib,
            "gpu_vram_peak_mib": peak_vram_mib,
            "gpu_vram_end_mib": tel_end.gpu.used_mib,
            "ram_total_mib": tel_start.ram.as_ref().map(|r| r.total_mib),
            "ram_min_available_mib": min_avail_ram_mib,
            "cpu": tel_start.cpu,
        },
        "results": per_k,
        "p3_sweep": p3_sweep_results,
        "saved_p3_profile": saved_profile_path,
    });

    if let Some(ref out_p) = opts.out_path {
        if let Some(parent) = out_p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(out_p, serde_json::to_string_pretty(&report).unwrap() + "\n") {
            eprintln!("Rapor yazılamadı ({}): {e}", Path::display(out_p));
            return 1;
        }
    }

    if opts.as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "ARGUS Bench ({}) | GPU={} | Peak VRAM={:.0} MiB",
            opts.url, tel_start.gpu.gpu_name, peak_vram_mib
        );
        for &k in &opts.ks {
            let key = format!("K{k}");
            if let Some(entry) = report.pointer(&format!("/results/{key}")) {
                let d_med = entry
                    .pointer("/decode_tok_s/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let d_p95 = entry
                    .pointer("/decode_tok_s/p95")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let d_iqr = entry
                    .pointer("/decode_tok_s/iqr")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let ttft_med = entry
                    .pointer("/ttft_ms/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let p_med = entry
                    .pointer("/prompt_tok_s/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                println!(
                    "  K={k:<2} | decode med={d_med:6.2} tok/s (p95={d_p95:6.2}, IQR={d_iqr:5.2}) | prefill={p_med:6.1} tok/s | TTFT={ttft_med:7.1} ms"
                );
            }
        }
        if !p3_sweep_results.is_empty() {
            println!("  P3 Sweep ({} points recorded)", p3_sweep_results.len());
        }
        if let Some(ref p) = saved_profile_path {
            println!("  P3 kalibrasyon profili kaydedildi: {p}");
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_stats_computes_median_p95_iqr() {
        let s = summarize_stats(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(s.n, 5);
        assert_eq!(s.median, 30.0);
        assert_eq!(s.mean, 30.0);
        assert_eq!(s.iqr, 20.0);
        assert_eq!(s.p95, 50.0);
        assert_eq!(s.min, 10.0);
        assert_eq!(s.max, 50.0);
    }
}
