mod chat;
mod doctor;
mod inspect_plan;
mod lifecycle;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use argus_core::config::{default_config_path, runtime_dir, ArgusConfig, P3BuffersSetting};
use argus_core::model_registry::{default_model_scan_dirs, list_local_models};
use argus_core::telemetry::collect_host_telemetry;
use clap::{Parser, Subcommand};
use serde_json::json;

#[derive(Debug, Parser)]
#[command(
    name = "argus",
    version = argus_core::VERSION,
    about = "ARGUS adaptive local inference runtime CLI"
)]
struct Cli {
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[arg(long, global = true)]
    runtime_dir: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start ARGUS daemon (`argusd`) and managed `llama-server`.
    Start {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        backend_port: Option<u16>,
        #[arg(long)]
        num_ctx: Option<u32>,
        #[arg(long)]
        kv_cache_type: Option<String>,
        #[arg(long)]
        vram_profile: Option<String>,
        #[arg(long)]
        vram_reserve_mib: Option<f64>,
        #[arg(long)]
        p3_buffers: Option<String>,
        #[arg(long)]
        load_mode: Option<String>,
        #[arg(long)]
        no_host: Option<bool>,
        #[arg(long)]
        ubatch_size: Option<u32>,
        #[arg(long)]
        voc_dir: Option<String>,
        #[arg(long)]
        cuda_graph_ext: Option<bool>,
        #[arg(long)]
        decode_profile: Option<u8>,
        #[arg(long)]
        p3_unrepack_threads: Option<u32>,
        #[arg(long)]
        p3_coalesce: Option<bool>,
        #[arg(long)]
        dynamic_k_policy: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_remote: bool,
        #[arg(long)]
        api_token: Option<String>,
        #[arg(long)]
        poll_secs: Option<u64>,
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(long, default_value_t = 180)]
        wait_timeout: u64,
        #[arg(long, default_value_t = false)]
        foreground: bool,
    },
    /// Stop running ARGUS daemon and backend cleanly.
    Stop,
    /// Restart ARGUS daemon and backend.
    Restart,
    /// Show live daemon, backend, and hardware status.
    Status {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Simulate P1 VRAM/RAM budget and llama-server launch plan without starting GPU processes.
    Plan {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        vram_profile: Option<String>,
        #[arg(long)]
        vram_reserve_mib: Option<f64>,
        #[arg(long)]
        p3_buffers: Option<u8>,
        #[arg(long)]
        free_vram_mib: Option<f64>,
        #[arg(long)]
        free_ram_mib: Option<f64>,
        #[arg(long)]
        num_ctx: Option<u32>,
        #[arg(long)]
        kv_cache_type: Option<String>,
        #[arg(long)]
        load_mode: Option<String>,
        #[arg(long)]
        no_host: Option<bool>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Interactive or one-shot terminal chat over `argusd`.
    Chat {
        prompt: Vec<String>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 0.6)]
        temp: f64,
        #[arg(long, default_value = "auto")]
        routing: String,
        #[arg(short = 'k', long, default_value_t = 0)]
        moe_top_k: u32,
        #[arg(long)]
        lora: Option<i64>,
        #[arg(long, default_value_t = false)]
        think: bool,
        #[arg(long, default_value_t = 2048)]
        max_tokens: u32,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, env = "ARGUS_API_TOKEN")]
        api_token: Option<String>,
    },
    /// Open the embedded bare WebUI in the default browser.
    Web {
        #[arg(long)]
        port: Option<u16>,
    },
    /// List discovered local GGUF models.
    #[command(visible_alias = "ls")]
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show running ARGUS processes and loaded model.
    Ps {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect GGUF layout/tensors or NPZ archive metadata safely.
    Inspect {
        path: PathBuf,
        #[arg(long, default_value_t = false)]
        shapes: bool,
        #[arg(long)]
        base_model: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show daemon and backend logs.
    Logs {
        #[arg(long, default_value = "all")]
        service: String,
        #[arg(short = 'n', long, default_value_t = 60)]
        lines: usize,
    },
    /// Diagnose hardware, SIMD, GPU/D3cold, backend binary, model, and config health.
    Doctor {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        allow_wake: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print ARGUS CLI and protocol version.
    Version {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn detect_repo_root() -> Option<PathBuf> {
    if let Ok(r) = std::env::var("ARGUS_REPO_ROOT") {
        let p = PathBuf::from(r);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cwd = std::env::current_dir().ok()?;
    for anc in cwd.ancestors() {
        if anc.join("argus_cache/csrc").is_dir() || anc.join("rust/Cargo.toml").is_dir() {
            return Some(anc.to_path_buf());
        }
    }
    None
}

fn resolve_argusd_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name("argusd");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("argusd")
}

pub(crate) fn read_live_pid(pid_file: &Path) -> Option<i32> {
    let raw = fs::read_to_string(pid_file).ok()?;
    let pid = raw.trim().parse::<i32>().ok()?;
    if pid > 1 && unsafe { libc::kill(pid, 0) == 0 } {
        Some(pid)
    } else {
        let _ = fs::remove_file(pid_file);
        None
    }
}

pub(crate) fn stop_pid_file(pid_file: &Path) -> bool {
    let Some(pid) = read_live_pid(pid_file) else {
        return false;
    };
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    for _ in 0..60 {
        std::thread::sleep(Duration::from_millis(100));
        if unsafe { libc::kill(pid, 0) != 0 } {
            let _ = fs::remove_file(pid_file);
            return true;
        }
    }
    unsafe {
        libc::kill(pid, libc::SIGKILL);
    }
    let _ = fs::remove_file(pid_file);
    true
}

pub(crate) fn tail_file(path: &Path, lines: usize) -> String {
    let Ok(content) = fs::read_to_string(path) else {
        return format!("(log dosyası bulunamadı: {})\n", path.display());
    };
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let rt_dir = cli.runtime_dir.unwrap_or_else(runtime_dir);
    let cfg_path = cli.config.unwrap_or_else(|| {
        if rt_dir != runtime_dir() {
            rt_dir.join("config.json")
        } else {
            default_config_path()
        }
    });
    let repo_root = detect_repo_root();

    let code = match cli.cmd {
        Commands::Version { json: as_json } => {
            if as_json {
                println!(
                    "{}",
                    json!({
                        "name": "argus",
                        "version": argus_core::VERSION,
                        "protocol_version": 1,
                        "arch": std::env::consts::ARCH,
                        "os": std::env::consts::OS,
                    })
                );
            } else {
                println!(
                    "argus {} (protocol v1, {}-{})",
                    argus_core::VERSION,
                    std::env::consts::OS,
                    std::env::consts::ARCH
                );
            }
            0
        }

        Commands::List { json: as_json } => {
            let cfg = ArgusConfig::load_or_default(&cfg_path).unwrap_or_default();
            let dirs = default_model_scan_dirs(repo_root.as_deref(), cfg.model_dirs.as_deref());
            let models = list_local_models(&dirs, cfg.llama_server_model.as_deref());
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "models": models })).unwrap()
                );
            } else if models.is_empty() {
                println!("Yerel GGUF modeli bulunamadı.");
            } else {
                for m in models {
                    let mark = if m.active { "*" } else { " " };
                    println!(
                        "{mark} {:<36} {:>6.2} GiB  {:<12} {}L{}",
                        m.name,
                        m.size_gib,
                        m.architecture,
                        m.n_layers,
                        if m.is_moe { " [MoE]" } else { "" }
                    );
                }
            }
            0
        }

        Commands::Inspect {
            path,
            shapes,
            base_model,
            json: as_json,
        } => inspect_plan::run_inspect(&path, shapes, base_model.as_deref(), as_json),

        Commands::Plan {
            model,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            free_vram_mib,
            free_ram_mib,
            num_ctx,
            kv_cache_type,
            load_mode,
            no_host,
            json: as_json,
        } => inspect_plan::run_plan(
            &cfg_path,
            repo_root.as_deref(),
            inspect_plan::PlanArgs {
                model,
                vram_profile,
                vram_reserve_mib,
                p3_buffers,
                free_vram_mib,
                free_ram_mib,
                num_ctx,
                kv_cache_type,
                load_mode,
                no_host,
                as_json,
            },
        ),

        Commands::Doctor {
            model,
            allow_wake,
            json: as_json,
        } => {
            let report = doctor::run_doctor(
                &cfg_path,
                model.as_deref(),
                repo_root.as_deref(),
                allow_wake,
            );
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                for c in &report.checks {
                    let badge = match c.status.as_str() {
                        "ok" => "[OK]  ",
                        "warn" => "[WARN]",
                        _ => "[FAIL]",
                    };
                    println!("{badge} {:<18} {}", c.name, c.detail);
                }
            }
            if report.ok {
                0
            } else {
                1
            }
        }

        Commands::Ps { json: as_json } => {
            let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
            let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
            let cfg = ArgusConfig::load_or_default(&cfg_path).unwrap_or_default();
            let client = reqwest::Client::new();
            let mut req = client
                .get(format!("http://{}:{}/api/status", cfg.host, cfg.port))
                .timeout(Duration::from_millis(1200));
            if let Some(ref tok) = cfg.api_token {
                req = req.bearer_auth(tok);
            }
            let live = req.send().await.ok().filter(|r| r.status().is_success());
            let status_json = match live {
                Some(r) => r.json::<serde_json::Value>().await.ok(),
                None => None,
            };
            let out = json!({
                "gateway_pid": gw_pid,
                "backend_pid": be_pid,
                "gateway_url": format!("http://{}:{}", cfg.host, cfg.port),
                "status": status_json,
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "argusd pid={:?} | llama-server pid={:?} | url=http://{}:{}",
                    gw_pid, be_pid, cfg.host, cfg.port
                );
                if let Some(st) = out.get("status").and_then(|v| v.as_object()) {
                    println!(
                        "Model: {} | Backend: {}",
                        st.get("model_name").and_then(|v| v.as_str()).unwrap_or("—"),
                        if st
                            .get("backend_ok")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                        {
                            "READY"
                        } else {
                            "OFF"
                        }
                    );
                }
            }
            0
        }

        Commands::Status { json: as_json } => {
            let cfg = ArgusConfig::load_or_default(&cfg_path).unwrap_or_default();
            let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
            let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
            let url = format!("http://{}:{}/api/status", cfg.host, cfg.port);
            let client = reqwest::Client::new();
            let mut req = client.get(&url).timeout(Duration::from_millis(1500));
            if let Some(ref tok) = cfg.api_token {
                req = req.bearer_auth(tok);
            }
            let resp = req.send().await;
            match resp {
                Ok(r) if r.status().is_success() => {
                    let v = r
                        .json::<serde_json::Value>()
                        .await
                        .unwrap_or_else(|_| json!({}));
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&v).unwrap());
                    } else {
                        let ok = v
                            .get("backend_ok")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(false);
                        println!(
                            "ARGUS {} | argusd={} | backend={} | model={} | profile={}",
                            if ok { "● READY" } else { "◐ STARTING" },
                            gw_pid
                                .map(|p| p.to_string())
                                .unwrap_or_else(|| "live".into()),
                            be_pid.map(|p| p.to_string()).unwrap_or_else(|| "-".into()),
                            v.get("model_name").and_then(|x| x.as_str()).unwrap_or("—"),
                            v.get("vram_profile")
                                .and_then(|x| x.as_str())
                                .unwrap_or("balanced"),
                        );
                    }
                    0
                }
                _ => {
                    let tel = collect_host_telemetry(false);
                    let fallback = json!({
                        "state": if gw_pid.is_some() { "STARTING" } else { "OFF" },
                        "gateway_pid": gw_pid,
                        "backend_pid": be_pid,
                        "backend_ok": false,
                        "gpu": tel.gpu,
                        "ram": tel.ram,
                    });
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&fallback).unwrap());
                    } else {
                        println!(
                            "ARGUS ● OFF (gateway={:?}, backend={:?}, gpu={})",
                            gw_pid, be_pid, tel.gpu.gpu_name
                        );
                    }
                    0
                }
            }
        }

        Commands::Logs { service, lines } => {
            match service.as_str() {
                "daemon" | "gateway" => {
                    println!("{}", tail_file(&rt_dir.join("gateway.log"), lines));
                }
                "backend" | "llm" => {
                    println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines));
                }
                _ => {
                    println!("=== argusd (gateway.log) ===");
                    println!("{}", tail_file(&rt_dir.join("gateway.log"), lines));
                    println!("\n=== llama-server (llama-server.log) ===");
                    println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines));
                }
            }
            0
        }

        Commands::Web { port } => {
            let cfg = ArgusConfig::load_or_default(&cfg_path).unwrap_or_default();
            let p = port.unwrap_or(cfg.port);
            let url = format!("http://{}:{p}", cfg.host);
            println!("ARGUS WebUI: {url}");
            let _ = Command::new("xdg-open")
                .arg(&url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            0
        }

        Commands::Chat {
            prompt,
            system,
            temp,
            routing,
            moe_top_k,
            lora,
            think,
            max_tokens,
            url,
            api_token,
        } => {
            let cfg = ArgusConfig::load_or_default(&cfg_path).unwrap_or_default();
            let daemon_url = url.unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
            chat::run_chat(chat::ChatOptions {
                daemon_url,
                api_token: api_token.or(cfg.api_token),
                prompt,
                system,
                temperature: temp,
                routing,
                moe_top_k,
                lora_id: lora,
                thinking: think,
                max_tokens,
            })
            .await
        }

        Commands::Stop => {
            let gw = stop_pid_file(&rt_dir.join("gateway.pid"));
            let be = stop_pid_file(&rt_dir.join("backend.pid"));
            println!(
                "ARGUS durduruldu (argusd={}, llama-server={}).",
                if gw { "stopped" } else { "not-running" },
                if be { "stopped" } else { "not-running" }
            );
            0
        }

        Commands::Restart => {
            let _ = stop_pid_file(&rt_dir.join("gateway.pid"));
            let _ = stop_pid_file(&rt_dir.join("backend.pid"));
            let daemon_bin = resolve_argusd_binary();
            match lifecycle::spawn_daemon_background(&daemon_bin, &cfg_path, &rt_dir) {
                Ok(child) => {
                    println!("ARGUS yeniden başlatıldı (argusd pid={}).", child.id());
                    0
                }
                Err(e) => {
                    eprintln!("Yeniden başlatma hatası: {e}");
                    1
                }
            }
        }

        Commands::Start {
            model,
            host,
            port,
            backend_port,
            num_ctx,
            kv_cache_type,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            load_mode,
            no_host,
            ubatch_size,
            voc_dir,
            cuda_graph_ext,
            decode_profile,
            p3_unrepack_threads,
            p3_coalesce,
            dynamic_k_policy,
            allow_remote,
            api_token,
            poll_secs,
            wait,
            wait_timeout,
            foreground,
        } => {
            if let Some(existing_pid) = read_live_pid(&rt_dir.join("gateway.pid")) {
                eprintln!(
                    "ARGUS zaten çalışıyor (argusd pid={existing_pid}). Önce `argus stop` veya `argus restart` kullanın."
                );
                std::process::exit(1);
            }
            let backup = lifecycle::ConfigBackup::capture(&cfg_path);
            let mut cfg = match ArgusConfig::load_or_default(&cfg_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Config hatası: {e}");
                    std::process::exit(1);
                }
            };
            if let Err(e) = cfg.apply_env_overrides() {
                eprintln!("Env config hatası: {e}");
                std::process::exit(1);
            }
            if let Some(m) = model {
                cfg.mmproj = argus_core::model_registry::match_mmproj_for_model(&m);
                cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
            }
            if let Some(h) = host {
                cfg.host = h;
            }
            if let Some(p) = port {
                cfg.port = p;
            }
            if let Some(bp) = backend_port {
                cfg.llama_server_port = bp;
            }
            if let Some(c) = num_ctx {
                cfg.num_ctx = c;
            }
            if let Some(kv) = kv_cache_type {
                cfg.kv_cache_type = kv;
            }
            if let Some(vp) = vram_profile {
                cfg.vram_profile = vp;
            }
            if let Some(vr) = vram_reserve_mib {
                cfg.vram_reserve_mib = Some(vr);
            }
            if let Some(pb) = p3_buffers {
                cfg.p3_buffers = P3BuffersSetting::Text(pb);
            }
            if let Some(lm) = load_mode {
                cfg.load_mode = Some(lm);
            }
            if let Some(nh) = no_host {
                cfg.no_host = Some(nh);
            }
            if let Some(ub) = ubatch_size {
                cfg.ubatch_size = Some(ub);
            }
            if let Some(vd) = voc_dir {
                cfg.voc_dir = Some(vd);
            }
            if let Some(cg) = cuda_graph_ext {
                cfg.cuda_graph_ext = cg;
            }
            if let Some(dp) = decode_profile {
                cfg.decode_profile = dp;
            }
            if let Some(ut) = p3_unrepack_threads {
                cfg.p3_unrepack_threads = Some(ut);
            }
            if let Some(pc) = p3_coalesce {
                cfg.p3_coalesce = Some(pc);
            }
            if let Some(dk) = dynamic_k_policy {
                cfg.dynamic_k_policy = Some(dk);
            }
            if allow_remote {
                cfg.allow_remote = true;
            }
            if let Some(tok) = api_token {
                cfg.api_token = Some(tok);
            }
            if let Some(ps) = poll_secs {
                cfg.telemetry_poll_secs = ps;
            }
            if let Err(e) = cfg.save_atomic(&cfg_path) {
                eprintln!("Config kaydedilemedi: {e}");
                std::process::exit(1);
            }

            let daemon_bin = resolve_argusd_binary();
            if foreground {
                let status = Command::new(&daemon_bin)
                    .arg("--manage-backend")
                    .arg("--config")
                    .arg(&cfg_path)
                    .arg("--runtime-dir")
                    .arg(&rt_dir)
                    .status();
                match status {
                    Ok(s) => s.code().unwrap_or(0),
                    Err(e) => {
                        backup.restore(&cfg_path);
                        eprintln!("argusd başlatılamadı ({}): {e}", daemon_bin.display());
                        1
                    }
                }
            } else {
                match lifecycle::spawn_daemon_background(&daemon_bin, &cfg_path, &rt_dir) {
                    Ok(mut child) => {
                        if wait {
                            lifecycle::wait_for_ready_or_rollback(lifecycle::WaitReadyArgs {
                                host: &cfg.host,
                                port: cfg.port,
                                api_token: cfg.api_token.as_deref(),
                                expect_backend: cfg.llama_server_model.is_some(),
                                daemon: &mut child,
                                rt_dir: &rt_dir,
                                cfg_path: &cfg_path,
                                backup: &backup,
                                timeout_secs: wait_timeout,
                            })
                            .await
                        } else {
                            println!(
                                "ARGUS başlatıldı (argusd pid={}, WebUI http://{}:{}).",
                                child.id(),
                                cfg.host,
                                cfg.port
                            );
                            0
                        }
                    }
                    Err(e) => {
                        backup.restore(&cfg_path);
                        eprintln!("Başlatma hatası: {e}");
                        1
                    }
                }
            }
        }
    };

    std::process::exit(code);
}
