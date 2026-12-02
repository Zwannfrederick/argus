use std::io::{self, BufRead, Write};
use std::time::Instant;

use futures_util::StreamExt;
use serde_json::{json, Value};

pub struct ChatOptions {
    pub daemon_url: String,
    pub api_token: Option<String>,
    pub prompt: Vec<String>,
    pub system: Option<String>,
    pub temperature: f64,
    pub routing: String,
    pub moe_top_k: u32,
    pub lora_id: Option<i64>,
    pub thinking: bool,
    pub max_tokens: u32,
}

fn routing_for_k(k: u32, thinking: bool, auto_voc: bool) -> &'static str {
    if auto_voc && k == 0 {
        return "auto";
    }
    match k {
        2 => "fast",
        4 => "balanced",
        8 => "deep",
        _ if thinking => "balanced",
        _ => "auto",
    }
}

fn apply_auth(req: reqwest::RequestBuilder, token: &Option<String>) -> reqwest::RequestBuilder {
    if let Some(t) = token.as_deref().filter(|s| !s.is_empty()) {
        req.bearer_auth(t)
    } else {
        req
    }
}

async fn print_status_line(client: &reqwest::Client, url: &str, token: &Option<String>) {
    let req = apply_auth(client.get(format!("{url}/api/status")), token);
    match req.send().await {
        Ok(r) if r.status().is_success() => {
            if let Ok(v) = r.json::<Value>().await {
                let ok = v
                    .get("backend_ok")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                let model = v.get("model_name").and_then(|x| x.as_str()).unwrap_or("—");
                let prof = v
                    .get("vram_profile")
                    .and_then(|x| x.as_str())
                    .unwrap_or("balanced");
                let vram_used = v.pointer("/vram/used_mib").and_then(|x| x.as_u64());
                let vram_tot = v.pointer("/vram/total_mib").and_then(|x| x.as_u64());
                let vram_s = match (vram_used, vram_tot) {
                    (Some(u), Some(t)) if t > 0 => format!("VRAM {u}/{t} MiB"),
                    _ => "VRAM uyku/CPU".into(),
                };
                println!(
                    "● Backend: {} | Model: {} | Profil: {} | {}",
                    if ok { "READY" } else { "OFF" },
                    model,
                    prof,
                    vram_s
                );
            }
        }
        Ok(r) => println!("! /api/status HTTP {}", r.status()),
        Err(e) => println!("! argusd erişilemiyor ({url}): {e}"),
    }
}

struct TurnParams<'a> {
    url: &'a str,
    token: &'a Option<String>,
    routing: &'a str,
    temperature: f64,
    max_tokens: u32,
    thinking: bool,
    lora_id: Option<i64>,
}

async fn stream_turn(
    client: &reqwest::Client,
    params: &TurnParams<'_>,
    messages: &mut Vec<Value>,
    user_text: &str,
) -> Result<(), String> {
    messages.push(json!({"role": "user", "content": user_text}));
    let mut body = serde_json::Map::new();
    body.insert("messages".into(), json!(messages));
    body.insert("routing".into(), json!(params.routing));
    body.insert("think_k".into(), json!(4));
    body.insert("temperature".into(), json!(params.temperature));
    body.insert("max_tokens".into(), json!(params.max_tokens));
    body.insert("enable_thinking".into(), json!(params.thinking));
    if let Some(lid) = params.lora_id {
        body.insert("lora_id".into(), json!(lid));
    }

    let req = apply_auth(
        client
            .post(format!("{}/api/chat", params.url))
            .json(&Value::Object(body)),
        params.token,
    );
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Bağlantı hatası: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code}: {text}"));
    }

    let t0 = Instant::now();
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ev_name = String::new();
    let mut reply = String::new();
    let mut stdout = io::stdout();

    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res.map_err(|e| format!("Akış hatası: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').to_string();
            buf.drain(..=nl);
            if let Some(ev) = line.strip_prefix("event:") {
                ev_name = ev.trim().to_string();
            } else if let Some(raw) = line.strip_prefix("data:") {
                let Ok(data) = serde_json::from_str::<Value>(raw.trim()) else {
                    continue;
                };
                match ev_name.as_str() {
                    "thinking" => {
                        if let Some(t) = data.get("text").and_then(|v| v.as_str()) {
                            let _ = write!(stdout, "\x1b[2m{t}\x1b[0m");
                            let _ = stdout.flush();
                        }
                    }
                    "token" => {
                        if let Some(t) = data.get("text").and_then(|v| v.as_str()) {
                            reply.push_str(t);
                            let _ = write!(stdout, "{t}");
                            let _ = stdout.flush();
                        }
                    }
                    "done" => {
                        let tps = data.get("tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let pps = data
                            .get("prompt_tok_s")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        let cache = data.get("cached_n").and_then(|v| v.as_u64()).unwrap_or(0);
                        if tps > 0.0 {
                            let _ = write!(
                                stdout,
                                "\n\x1b[36m[⚡ {tps:.1} tok/s | pp {pps:.1} | cache {cache}]\x1b[0m"
                            );
                        } else {
                            let _ = write!(
                                stdout,
                                "\n\x1b[36m[✓ {:.2}s]\x1b[0m",
                                t0.elapsed().as_secs_f64()
                            );
                        }
                        let _ = stdout.flush();
                    }
                    "error" => {
                        let msg = data
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("bilinmeyen hata");
                        return Err(msg.to_string());
                    }
                    _ => {}
                }
            }
        }
    }
    println!("\n");
    messages.push(json!({"role": "assistant", "content": reply}));
    Ok(())
}

pub async fn run_chat(opts: ChatOptions) -> i32 {
    let base = opts.daemon_url.trim_end_matches('/').to_string();
    let client = reqwest::Client::new();
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = opts.system {
        messages.push(json!({"role": "system", "content": sys}));
    }

    let mut fixed_k = opts.moe_top_k;
    let mut auto_voc = opts.routing == "auto" && fixed_k == 0;
    let mut thinking = opts.thinking;
    let mut lora_id = opts.lora_id;

    let one_shot = opts.prompt.join(" ").trim().to_string();
    if !one_shot.is_empty() {
        let routing = routing_for_k(fixed_k, thinking, auto_voc);
        let params = TurnParams {
            url: &base,
            token: &opts.api_token,
            routing,
            temperature: opts.temperature,
            max_tokens: opts.max_tokens,
            thinking,
            lora_id,
        };
        if let Err(e) = stream_turn(&client, &params, &mut messages, &one_shot).await {
            eprintln!("Hata: {e}");
            return 1;
        }
        return 0;
    }

    println!("⚡ ARGUS Chat ({base}) — /help komutları gösterir.\n");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let _ = write!(stdout, "\x1b[1;32msen>\x1b[0m ");
        let _ = stdout.flush();
        let Ok(raw_line) = line_res else {
            break;
        };
        let input = raw_line.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/quit" | "/exit" | "quit" | "exit") {
            return 0;
        }
        if input == "/help" {
            println!("Komutlar:");
            println!("  /k <0|2|4|8>    Sabit MoE top-K seç (0 = otomatik)");
            println!("  /lora <id|off>  İstek bazlı LoRA kaseti seç (-1/off = Base)");
            println!("  /voc            Auto VoC yönlendirmeyi aç/kapat");
            println!("  /think          Düşünme modunu aç/kapat");
            println!("  /status         Canlı daemon ve donanım durumunu göster");
            println!("  /clear          Sohbet bağlamını temizle");
            println!("  /quit           Çıkış\n");
            continue;
        }
        if input == "/clear" {
            messages.retain(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"));
            println!("Bağlam temizlendi.\n");
            continue;
        }
        if input == "/think" {
            thinking = !thinking;
            println!("Thinking: {}\n", if thinking { "AÇIK" } else { "KAPALI" });
            continue;
        }
        if input == "/voc" {
            auto_voc = !auto_voc;
            if auto_voc {
                fixed_k = 0;
            }
            println!(
                "VoC yönlendirme: {}\n",
                if auto_voc { "AÇIK" } else { "KAPALI" }
            );
            continue;
        }
        if input == "/status" {
            print_status_line(&client, &base, &opts.api_token).await;
            println!();
            continue;
        }
        if let Some(arg) = input.strip_prefix("/k").map(str::trim) {
            match arg.parse::<u32>() {
                Ok(v @ (0 | 2 | 4 | 8)) => {
                    fixed_k = v;
                    if v > 0 {
                        auto_voc = false;
                    }
                    println!("MoE K={fixed_k}\n");
                }
                _ => println!("Kullanım: /k <0|2|4|8>\n"),
            }
            continue;
        }
        if let Some(arg) = input.strip_prefix("/lora").map(str::trim) {
            if arg.eq_ignore_ascii_case("off") || arg.eq_ignore_ascii_case("base") {
                lora_id = Some(-1);
                println!("LoRA: Base (kapalı)\n");
            } else if arg.eq_ignore_ascii_case("global") || arg.is_empty() {
                lora_id = None;
                println!("LoRA: sunucu varsayılanı\n");
            } else if let Ok(id) = arg.parse::<i64>() {
                lora_id = Some(id);
                println!("LoRA kaset id={id}\n");
            } else {
                println!("Kullanım: /lora <id|off|global>\n");
            }
            continue;
        }

        let routing = routing_for_k(fixed_k, thinking, auto_voc);
        let params = TurnParams {
            url: &base,
            token: &opts.api_token,
            routing,
            temperature: opts.temperature,
            max_tokens: opts.max_tokens,
            thinking,
            lora_id,
        };
        if let Err(e) = stream_turn(&client, &params, &mut messages, input).await {
            eprintln!("\n❌ Hata: {e}\n");
        }
    }
    0
}
