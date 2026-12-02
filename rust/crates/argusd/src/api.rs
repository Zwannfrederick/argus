use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use argus_core::config::{ArgusConfig, LoraScaleEntry, VRAM_PROFILES};
use argus_core::gguf::inspect_gguf_layout;
use argus_core::lora::{plan_multi_lora_scales, MultiLoraPlanRequest};
use argus_core::model_registry::{
    default_model_scan_dirs, list_local_models, match_mmproj_for_model,
};
use argus_core::telemetry::{
    collect_host_telemetry, detect_cpu_features, GpuTelemetry, HostTelemetry,
};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{watch, Mutex, RwLock, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{error, info, warn};

use crate::supervisor::{
    ensure_valid_gguf_switch_path, probe_capabilities_from_props, ProcessSupervisor,
};
use crate::webui;

#[derive(Debug, Clone)]
pub struct DaemonOptions {
    pub config: ArgusConfig,
    pub config_path: PathBuf,
    pub runtime_dir: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub upstream_v1: String,
    pub manage_backend: bool,
    pub static_dir: Option<PathBuf>,
    pub disable_live_telemetry: bool,
    pub switch_ready_timeout: Duration,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<RwLock<ArgusConfig>>,
    pub config_path: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub upstream_v1: String,
    pub upstream_base: String,
    pub client: reqwest::Client,
    pub supervisor: Arc<ProcessSupervisor>,
    pub telemetry: Arc<RwLock<HostTelemetry>>,
    pub static_dir: Option<PathBuf>,
    pub queue_permits: Arc<Semaphore>,
    pub active_requests: Arc<AtomicUsize>,
    pub slot_lock: Arc<Mutex<()>>,
    pub switch_lock: Arc<Mutex<()>>,
    pub cancel_tx: Arc<watch::Sender<u64>>,
    pub last_lora_sig: Arc<Mutex<Option<String>>>,
    pub backend_healthy: Arc<AtomicBool>,
    pub switch_ready_timeout: Duration,
}

impl AppState {
    pub fn new(opts: DaemonOptions) -> Self {
        let up_v1 = opts.upstream_v1.trim_end_matches('/').to_string();
        let up_base = up_v1.strip_suffix("/v1").unwrap_or(&up_v1).to_string();
        let max_q = opts.config.max_queue_depth.max(1);
        let (cancel_tx, _) = watch::channel(0u64);
        let initial_tel = HostTelemetry {
            gpu: GpuTelemetry::cpu_only(),
            ram: argus_core::telemetry::read_ram_metrics(),
            cpu: detect_cpu_features(),
        };
        let supervisor = ProcessSupervisor::new(
            opts.manage_backend,
            opts.runtime_dir,
            opts.repo_root.clone(),
        );
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client build");

        Self {
            config: Arc::new(RwLock::new(opts.config)),
            config_path: opts.config_path,
            repo_root: opts.repo_root,
            upstream_v1: up_v1,
            upstream_base: up_base,
            client,
            supervisor,
            telemetry: Arc::new(RwLock::new(initial_tel)),
            static_dir: opts.static_dir,
            queue_permits: Arc::new(Semaphore::new(max_q)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            slot_lock: Arc::new(Mutex::new(())),
            switch_lock: Arc::new(Mutex::new(())),
            cancel_tx: Arc::new(cancel_tx),
            last_lora_sig: Arc::new(Mutex::new(None)),
            backend_healthy: Arc::new(AtomicBool::new(false)),
            switch_ready_timeout: opts.switch_ready_timeout,
        }
    }

    pub fn trigger_cancel(&self) -> bool {
        let next = self.cancel_tx.borrow().wrapping_add(1);
        let _ = self.cancel_tx.send(next);
        self.active_requests.load(Ordering::SeqCst) > 0
    }

    /// Background hardware telemetry loop completely isolated from HTTP request latency.
    pub fn spawn_telemetry_poller(&self, mut shutdown_rx: watch::Receiver<bool>) {
        let state = self.clone();
        tokio::spawn(async move {
            loop {
                let poll_secs = state.config.read().await.telemetry_poll_secs.max(1);
                let allow_wake = state.backend_healthy.load(Ordering::Relaxed);
                match tokio::task::spawn_blocking(move || collect_host_telemetry(allow_wake)).await
                {
                    Ok(snapshot) => {
                        *state.telemetry.write().await = snapshot;
                    }
                    Err(err) => {
                        warn!(error = %err, "background telemetry probe failed (non-fatal)");
                    }
                }
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_secs(poll_secs)) => {}
                }
            }
        });
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn api_auth_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let required = state.config.read().await.api_token.clone();
    if let Some(expected) = required.filter(|t| !t.trim().is_empty()) {
        let auth = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "));
        match auth {
            Some(got) if constant_time_eq(got.as_bytes(), expected.as_bytes()) => {}
            _ => {
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(json!({"error": "unauthorized", "message": "Missing or invalid Bearer token"})),
                )
                    .into_response();
            }
        }
    }
    next.run(req).await
}

pub fn build_router(state: AppState) -> Router {
    let api_routes = Router::new()
        .route("/api/status", get(api_status))
        .route("/api/capabilities", get(api_capabilities))
        .route("/api/models", get(api_models))
        .route("/api/models/switch", post(api_switch_model))
        .route("/api/loras", get(api_get_loras).post(api_set_loras))
        .route("/api/chat", post(api_chat))
        .route("/api/chat/stop", post(api_chat_stop))
        .route("/api/profile/reset", post(api_profile_reset))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            api_auth_middleware,
        ));

    Router::new()
        .route("/health", get(health))
        .route("/", get(webui::index_page))
        .route("/static/{file}", get(webui::static_asset))
        .merge(api_routes)
        .with_state(state)
}

fn enrich_loras(raw: &Value) -> Vec<Value> {
    let Some(arr) = raw.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let mut obj = item.as_object()?.clone();
            let path_s = obj.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let name = if !path_s.is_empty() {
                Path::new(path_s)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("lora")
                    .to_string()
            } else {
                let id = obj.get("id").and_then(|v| v.as_i64()).unwrap_or(idx as i64);
                format!("lora-{id}")
            };
            obj.insert("name".into(), Value::String(name));
            Some(Value::Object(obj))
        })
        .collect()
}

fn build_layer_k_profile(n_layers: usize, edge_k: u32, mid_k: u32) -> Vec<u32> {
    if n_layers == 0 {
        return Vec::new();
    }
    let edge = (n_layers / 4).max(1);
    (0..n_layers)
        .map(|il| {
            if il < edge || il >= n_layers.saturating_sub(edge) {
                edge_k
            } else {
                mid_k
            }
        })
        .collect()
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let busy = state.active_requests.load(Ordering::Relaxed) > 0;
    Json(json!({
        "status": "ok",
        "service": "argusd",
        "version": argus_core::VERSION,
        "upstream": state.upstream_v1,
        "busy": busy,
    }))
}

async fn api_capabilities(State(state): State<AppState>) -> Json<Value> {
    let sup = state.supervisor.status().await;
    if let Some(caps) = sup.capabilities {
        return Json(json!({ "ok": true, "capabilities": caps }));
    }
    let props = state
        .client
        .get(format!("{}/props", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .ok()
        .filter(|r| r.status().is_success());
    let has_loras = state
        .client
        .get(format!("{}/lora-adapters", state.upstream_base))
        .timeout(Duration::from_secs(1))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    if let Some(resp) = props {
        if let Ok(pval) = resp.json::<Value>().await {
            let bin = state
                .config
                .read()
                .await
                .llama_server_bin
                .clone()
                .unwrap_or_else(|| "llama-server".into());
            let caps = probe_capabilities_from_props(bin, &pval, has_loras);
            state.supervisor.set_capabilities(caps.clone()).await;
            return Json(json!({ "ok": true, "capabilities": caps }));
        }
    }
    Json(json!({ "ok": false, "capabilities": null }))
}

async fn api_status(State(state): State<AppState>) -> Json<Value> {
    let mut backend_ok = false;
    let mut model_name = "Yüklü değil".to_string();
    let mut model_path = String::new();
    let mut n_ctx: Option<Value> = None;
    let mut n_layers: usize = 0;
    let mut vision_enabled = false;
    let mut argus_tel: Option<Value> = None;
    let mut loras: Vec<Value> = Vec::new();

    if let Ok(hr) = state
        .client
        .get(format!("{}/health", state.upstream_base))
        .timeout(Duration::from_millis(1500))
        .send()
        .await
    {
        backend_ok = hr.status().is_success();
    }
    state.backend_healthy.store(backend_ok, Ordering::Relaxed);

    if backend_ok {
        if let Ok(pr) = state
            .client
            .get(format!("{}/props", state.upstream_base))
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if pr.status().is_success() {
                if let Ok(pdata) = pr.json::<Value>().await {
                    model_path = pdata
                        .get("model_path")
                        .or_else(|| pdata.get("model_alias"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    model_name = if !model_path.is_empty() {
                        Path::new(&model_path)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("llama-server")
                            .to_string()
                    } else {
                        "llama-server".into()
                    };
                    n_ctx = pdata
                        .get("default_generation_settings")
                        .and_then(|g| g.get("n_ctx"))
                        .cloned();
                    vision_enabled = pdata
                        .get("modalities")
                        .and_then(|m| m.get("vision"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if let Some(a) = pdata.get("argus").filter(|v| v.is_object()) {
                        argus_tel = Some(a.clone());
                    }
                    if !model_path.is_empty() && Path::new(&model_path).is_file() {
                        if let Ok(layout) = inspect_gguf_layout(Path::new(&model_path), false) {
                            n_layers = layout.block_count;
                        }
                    }
                    let has_loras = if let Ok(lr) = state
                        .client
                        .get(format!("{}/lora-adapters", state.upstream_base))
                        .timeout(Duration::from_millis(1500))
                        .send()
                        .await
                    {
                        if lr.status().is_success() {
                            if let Ok(lv) = lr.json::<Value>().await {
                                loras = enrich_loras(&lv);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let bin = state
                        .config
                        .read()
                        .await
                        .llama_server_bin
                        .clone()
                        .unwrap_or_else(|| "llama-server".into());
                    let caps = probe_capabilities_from_props(bin, &pdata, has_loras);
                    state.supervisor.set_capabilities(caps).await;
                }
            }
        }
    }

    let tel = state.telemetry.read().await.clone();
    let cfg = state.config.read().await.clone();
    let sup = state.supervisor.status().await;
    let vram_json = if tel.gpu.available {
        json!({
            "used_mib": tel.gpu.used_mib.round() as u64,
            "total_mib": tel.gpu.total_mib.round() as u64,
            "free_mib": tel.gpu.free_mib.round() as u64,
            "gpu_name": tel.gpu.gpu_name,
            "source": tel.gpu.source,
            "gpus": tel.gpu.gpus,
        })
    } else {
        json!({})
    };
    let ram_json = tel
        .ram
        .as_ref()
        .map(|r| {
            json!({
                "total_gib": r.total_gib,
                "used_gib": r.used_gib,
                "available_mib": r.available_mib,
            })
        })
        .unwrap_or_else(|| json!({}));

    Json(json!({
        "backend_ok": backend_ok,
        "model_name": model_name,
        "model_path": model_path,
        "context_length": n_ctx,
        "n_layers": n_layers,
        "vision_enabled": vision_enabled,
        "vram_profile": cfg.vram_profile,
        "argus": argus_tel,
        "loras": loras,
        "voc": sup.capabilities.as_ref().and_then(|c| c.supports_native_voc.then_some(json!({"native": true}))),
        "vram": vram_json,
        "ram": ram_json,
        "cpu": tel.cpu,
        "supervisor": sup,
        "busy": state.active_requests.load(Ordering::Relaxed) > 0,
    }))
}

async fn api_models(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.config.read().await.clone();
    let repo_root = state.repo_root.clone();
    let models = tokio::task::spawn_blocking(move || {
        let dirs = default_model_scan_dirs(repo_root.as_deref(), cfg.model_dirs.as_deref());
        list_local_models(&dirs, cfg.llama_server_model.as_deref())
    })
    .await
    .unwrap_or_default();
    Json(json!({ "models": models }))
}

#[derive(Debug, Deserialize)]
pub struct ModelSwitchReq {
    pub model_path: String,
    #[serde(default = "default_true")]
    pub enable_vision: bool,
    pub num_ctx: Option<u32>,
    pub vram_profile: Option<String>,
}

fn default_true() -> bool {
    true
}

async fn api_switch_model(
    State(state): State<AppState>,
    Json(req): Json<ModelSwitchReq>,
) -> Response {
    let canon = match ensure_valid_gguf_switch_path(&req.model_path) {
        Ok(p) => p,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };
    if let Some(ref prof) = req.vram_profile {
        if !VRAM_PROFILES.contains(&prof.as_str()) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "detail": format!(
                        "Geçersiz vram_profile: {prof:?} (izin verilen: {})",
                        VRAM_PROFILES.join(", ")
                    )
                })),
            )
                .into_response();
        }
    }

    // Serialize model switches and cancel/drain active requests cleanly.
    let _switch_guard = state.switch_lock.lock().await;
    state.trigger_cancel();
    let _slot_guard = state.slot_lock.lock().await;

    let prev_cfg = state.config.read().await.clone();
    let mut next_cfg = prev_cfg.clone();
    next_cfg.llama_server_model = Some(canon.to_string_lossy().into_owned());
    let mmproj = if req.enable_vision {
        match_mmproj_for_model(&canon)
    } else {
        None
    };
    next_cfg.mmproj = mmproj.clone();
    if let Some(ctx) = req.num_ctx.filter(|&c| c >= 4096) {
        next_cfg.num_ctx = ctx;
    }
    if let Some(prof) = req.vram_profile {
        next_cfg.vram_profile = prof;
    }
    if next_cfg.load_mode.is_none() {
        next_cfg.load_mode = Some("auto".into());
    }
    next_cfg.spec_type = None;

    let tel = state.telemetry.read().await.clone();
    let extra_lora_dirs: Vec<PathBuf> = next_cfg
        .lora_dirs
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(PathBuf::from)
        .collect();
    let planned = plan_multi_lora_scales(
        &canon,
        &MultiLoraPlanRequest {
            free_vram_mib: tel.gpu.available.then_some(tel.gpu.free_mib),
            num_ctx: next_cfg.num_ctx,
            kv_cache_type: &next_cfg.kv_cache_type,
            configured_lora_scales: next_cfg.lora_scales.as_deref(),
            configured_lora_paths: next_cfg.lora_paths.as_deref(),
            extra_dirs: &extra_lora_dirs,
            repo_root: state.repo_root.as_deref(),
            max_adapters: next_cfg.lora_max_adapters,
            vram_reserve_mib: next_cfg.vram_reserve_mib.unwrap_or(512.0),
        },
    );
    if !planned.is_empty() {
        next_cfg.lora_scales = Some(
            planned
                .into_iter()
                .map(|(p, s)| LoraScaleEntry::Pair(p, s))
                .collect(),
        );
        next_cfg.lora_paths = None;
        next_cfg.embeddings = true;
        next_cfg.pooling = "last".into();
    } else {
        next_cfg.lora_scales = None;
        next_cfg.lora_paths = None;
    }

    if let Err(e) = next_cfg.save_atomic(&state.config_path) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": format!("Config kaydedilemedi: {e}") })),
        )
            .into_response();
    }
    *state.config.write().await = next_cfg.clone();
    *state.last_lora_sig.lock().await = None;

    if state.supervisor.is_managed() {
        let launch_res = state
            .supervisor
            .launch_from_config(
                &next_cfg,
                &tel.gpu,
                tel.ram.as_ref().map(|r| r.available_mib),
                &state.client,
                &state.upstream_base,
                state.switch_ready_timeout,
            )
            .await;

        if let Err(err) = launch_res {
            error!(error = %err, "model switch failed; rolling back to previous working config");
            let mut rolled_back = false;
            if prev_cfg.save_atomic(&state.config_path).is_ok() {
                *state.config.write().await = prev_cfg.clone();
                if prev_cfg.llama_server_model.is_some() {
                    rolled_back = state
                        .supervisor
                        .launch_from_config(
                            &prev_cfg,
                            &tel.gpu,
                            tel.ram.as_ref().map(|r| r.available_mib),
                            &state.client,
                            &state.upstream_base,
                            state.switch_ready_timeout,
                        )
                        .await
                        .is_ok();
                } else {
                    state.supervisor.stop_child().await;
                    rolled_back = true;
                }
            }
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok": false,
                    "rolled_back": rolled_back,
                    "detail": format!("Yeni model başlatılamadı ({err}); önceki konfigürasyona dönüldü."),
                })),
            )
                .into_response();
        }
    }

    let model_name = canon
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    info!(model = %model_name, profile = %next_cfg.vram_profile, "model switch complete");
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "model_name": model_name,
            "vram_profile": next_cfg.vram_profile,
            "mmproj": mmproj,
        })),
    )
        .into_response()
}

async fn api_get_loras(State(state): State<AppState>) -> Json<Value> {
    if let Ok(r) = state
        .client
        .get(format!("{}/lora-adapters", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if r.status().is_success() {
            if let Ok(v) = r.json::<Value>().await {
                return Json(json!({ "adapters": enrich_loras(&v) }));
            }
        }
    }
    Json(json!({ "adapters": [] }))
}

#[derive(Debug, Deserialize)]
pub struct LoraScaleReq {
    pub adapters: Vec<Value>,
}

async fn api_set_loras(State(state): State<AppState>, Json(req): Json<LoraScaleReq>) -> Response {
    state.trigger_cancel();
    let _slot = state.slot_lock.lock().await;
    let res = state
        .client
        .post(format!("{}/lora-adapters", state.upstream_base))
        .json(&req.adapters)
        .timeout(Duration::from_secs(5))
        .send()
        .await;

    match res {
        Ok(r) if r.status().is_success() => {
            // Invalidate slot KV signature so the next completion forces clean KV recompute.
            *state.last_lora_sig.lock().await = None;
            let adapters = match state
                .client
                .get(format!("{}/lora-adapters", state.upstream_base))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                Ok(lr) if lr.status().is_success() => lr
                    .json::<Value>()
                    .await
                    .map(|v| enrich_loras(&v))
                    .unwrap_or(req.adapters),
                _ => req.adapters,
            };
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "adapters": adapters })),
            )
                .into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("LoRA güncellenemedi: HTTP {}", r.status()) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("LoRA güncellenemedi: {e}") })),
        )
            .into_response(),
    }
}

async fn api_chat_stop(State(state): State<AppState>) -> Json<Value> {
    let stopped = state.trigger_cancel();
    Json(json!({ "ok": true, "stopped": stopped }))
}

async fn api_profile_reset(State(state): State<AppState>) -> Response {
    match state
        .client
        .get(format!("{}/props?reset_profile=1", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => {
            let argus = r
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v.get("argus").cloned());
            (StatusCode::OK, Json(json!({ "ok": true, "argus": argus }))).into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("Backend HTTP {}", r.status()) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("Profiler sıfırlanamadı: {e}") })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatReq {
    pub messages: Vec<Value>,
    #[serde(default = "default_routing")]
    pub routing: String,
    #[serde(default = "default_think_k")]
    pub think_k: u32,
    #[serde(default = "default_temp")]
    pub temperature: f64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    pub enable_thinking: Option<bool>,
    pub lora_id: Option<i64>,
}

fn default_routing() -> String {
    "auto".into()
}
fn default_think_k() -> u32 {
    4
}
fn default_temp() -> f64 {
    0.6
}
fn default_max_tokens() -> u32 {
    2048
}

fn sse_event(name: &str, data: Value) -> Result<Event, Infallible> {
    Ok(Event::default().event(name).data(data.to_string()))
}

struct ActiveRequestGuard(Arc<AtomicUsize>);
impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn api_chat(State(state): State<AppState>, Json(req): Json<ChatReq>) -> Response {
    let permit = match state.queue_permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": "queue_full",
                    "message": "ARGUS istek kuyruğu dolu; lütfen aktif isteğin bitmesini bekleyin."
                })),
            )
                .into_response();
        }
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_rx = state.cancel_tx.subscribe();
    let cancel_epoch = *cancel_rx.borrow();

    tokio::spawn(async move {
        let _permit = permit;
        let _slot = state.slot_lock.lock().await;
        state.active_requests.fetch_add(1, Ordering::SeqCst);
        let _active_guard = ActiveRequestGuard(state.active_requests.clone());

        let timeout_secs = state.config.read().await.request_timeout_secs.max(5);
        let run = run_chat_stream(&state, req, &tx, cancel_rx, cancel_epoch);
        if tokio::time::timeout(Duration::from_secs(timeout_secs), run)
            .await
            .is_err()
        {
            let _ = tx
                .send(sse_event(
                    "error",
                    json!({ "message": format!("İstek zaman aşımına uğradı ({timeout_secs}s)") }),
                ))
                .await;
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

async fn run_chat_stream(
    state: &AppState,
    req: ChatReq,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    mut cancel_rx: watch::Receiver<u64>,
    cancel_epoch: u64,
) {
    let mut active_lora_label = String::new();
    let mut per_req_lora: Option<Vec<Value>> = None;

    if let Ok(lr) = state
        .client
        .get(format!("{}/lora-adapters", state.upstream_base))
        .timeout(Duration::from_millis(1500))
        .send()
        .await
    {
        if lr.status().is_success() {
            if let Ok(lv) = lr.json::<Value>().await {
                let loaded = enrich_loras(&lv);
                if let Some(lid) = req.lora_id {
                    if lid < 0 {
                        per_req_lora = Some(
                            loaded
                                .iter()
                                .filter_map(|a| {
                                    let id = a.get("id")?.as_i64()?;
                                    Some(json!({"id": id, "scale": 0.0}))
                                })
                                .collect(),
                        );
                        active_lora_label = "Base".into();
                    } else {
                        per_req_lora = Some(
                            loaded
                                .iter()
                                .filter_map(|a| {
                                    let id = a.get("id")?.as_i64()?;
                                    Some(json!({"id": id, "scale": if id == lid { 1.0 } else { 0.0 }}))
                                })
                                .collect(),
                        );
                        active_lora_label = loaded
                            .iter()
                            .find(|a| a.get("id").and_then(|v| v.as_i64()) == Some(lid))
                            .and_then(|a| a.get("name").and_then(|v| v.as_str()))
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| format!("lora-{lid}"));
                    }
                } else if !loaded.is_empty() {
                    let active_names: Vec<String> = loaded
                        .iter()
                        .filter(|a| a.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0)
                        .filter_map(|a| {
                            a.get("name")
                                .and_then(|v| v.as_str())
                                .map(ToOwned::to_owned)
                        })
                        .collect();
                    active_lora_label = if active_names.is_empty() {
                        "Base".into()
                    } else {
                        active_names.join("+")
                    };
                }
            }
        }
    }

    // Track LoRA signature across consecutive requests and invalidate KV prompt cache on switch!
    let cur_sig = per_req_lora
        .as_ref()
        .map(|v| serde_json::to_string(v).unwrap_or_default())
        .unwrap_or_else(|| format!("global:{active_lora_label}"));
    let lora_changed = {
        let mut last = state.last_lora_sig.lock().await;
        let changed = match last.as_deref() {
            Some(prev) => prev != cur_sig,
            None => !active_lora_label.is_empty(),
        };
        *last = Some(cur_sig);
        changed
    };

    let mut chosen_k: u32 = 0;
    let mut layer_profile: Option<Vec<u32>> = None;
    let mut enable_thinking = req.enable_thinking.unwrap_or(false);
    let mut meta = serde_json::Map::new();
    meta.insert("routing".into(), json!(req.routing));
    if !active_lora_label.is_empty() {
        meta.insert("lora".into(), json!(active_lora_label));
    }
    if lora_changed {
        meta.insert("kv_invalidated".into(), json!(true));
    }

    let native_voc = state
        .supervisor
        .status()
        .await
        .capabilities
        .as_ref()
        .map(|c| c.supports_native_voc)
        .unwrap_or(false);

    let mut forward_native_voc = false;
    match req.routing.as_str() {
        "fast" => {
            chosen_k = 2;
            enable_thinking = false;
            meta.insert("moe_top_k".into(), json!(2));
            meta.insert("enable_thinking".into(), json!(false));
        }
        "balanced" => {
            chosen_k = 4;
            enable_thinking = req.enable_thinking.unwrap_or(true);
            meta.insert("moe_top_k".into(), json!(4));
            meta.insert("enable_thinking".into(), json!(enable_thinking));
        }
        "deep" => {
            chosen_k = 8;
            enable_thinking = req.enable_thinking.unwrap_or(true);
            meta.insert("moe_top_k".into(), json!(8));
            meta.insert("enable_thinking".into(), json!(enable_thinking));
        }
        "hourglass" => {
            let mut n_layers = 30usize;
            if let Ok(pr) = state
                .client
                .get(format!("{}/props", state.upstream_base))
                .timeout(Duration::from_millis(1500))
                .send()
                .await
            {
                if let Ok(pv) = pr.json::<Value>().await {
                    if let Some(mp) = pv.get("model_path").and_then(|v| v.as_str()) {
                        if let Ok(l) = inspect_gguf_layout(Path::new(mp), false) {
                            if l.block_count > 0 {
                                n_layers = l.block_count;
                            }
                        }
                    }
                }
            }
            layer_profile = Some(build_layer_k_profile(n_layers, 4, 8));
            enable_thinking = req.enable_thinking.unwrap_or(true);
            meta.insert("moe_top_k".into(), json!(0));
            meta.insert("moe_top_k_layers".into(), json!(format!("4/8/{n_layers}L")));
            meta.insert("enable_thinking".into(), json!(enable_thinking));
        }
        "auto" => {
            if native_voc {
                forward_native_voc = true;
                meta.insert("native_voc".into(), json!(true));
                meta.insert(
                    "think_k".into(),
                    json!(if req.think_k == 4 { 4 } else { 8 }),
                );
            } else {
                meta.insert("moe_top_k".into(), json!(0));
                meta.insert("enable_thinking".into(), json!(enable_thinking));
                meta.insert("voc_fallback".into(), json!(true));
            }
        }
        _ => {
            meta.insert("moe_top_k".into(), json!(0));
            meta.insert("enable_thinking".into(), json!(enable_thinking));
        }
    }

    if tx
        .send(sse_event("meta", Value::Object(meta)))
        .await
        .is_err()
    {
        return;
    }

    let mut payload = serde_json::Map::new();
    payload.insert("messages".into(), json!(req.messages));
    payload.insert("stream".into(), json!(true));
    payload.insert("temperature".into(), json!(req.temperature));
    payload.insert("max_tokens".into(), json!(req.max_tokens));
    payload.insert(
        "chat_template_kwargs".into(),
        json!({ "enable_thinking": enable_thinking }),
    );
    payload.insert("timings_per_token".into(), json!(false));
    if lora_changed {
        payload.insert("cache_prompt".into(), json!(false));
    }
    if chosen_k > 0 {
        payload.insert("moe_top_k".into(), json!(chosen_k));
    }
    if let Some(lp) = layer_profile {
        payload.insert("moe_top_k_layers".into(), json!(lp));
    }
    if forward_native_voc {
        payload.insert("voc".into(), json!(true));
        payload.insert(
            "think_k".into(),
            json!(if req.think_k == 4 { 4 } else { 8 }),
        );
    }
    if let Some(lora_vec) = per_req_lora {
        payload.insert("lora".into(), Value::Array(lora_vec));
    }

    let resp = match state
        .client
        .post(format!("{}/chat/completions", state.upstream_v1))
        .json(&Value::Object(payload))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let _ = tx
                .send(sse_event(
                    "error",
                    json!({ "message": format!("Backend bağlantı hatası: {e}") }),
                ))
                .await;
            return;
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        let snippet: String = body.chars().take(400).collect();
        let _ = tx
            .send(sse_event(
                "error",
                json!({ "message": format!("Backend HTTP {code}: {snippet}") }),
            ))
            .await;
        return;
    }

    let mut stream = resp.bytes_stream();
    let mut line_buf = String::new();
    let mut timings = Value::Null;
    let mut cancelled = false;

    loop {
        if *cancel_rx.borrow() != cancel_epoch || tx.is_closed() {
            cancelled = true;
            break;
        }
        let next_chunk = tokio::select! {
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() != cancel_epoch {
                    cancelled = true;
                    break;
                }
                continue;
            }
            _ = tx.closed() => {
                cancelled = true;
                break;
            }
            item = stream.next() => item,
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let bytes = match chunk_res {
            Ok(b) => b,
            Err(e) => {
                let _ = tx
                    .send(sse_event(
                        "error",
                        json!({ "message": format!("Akış okuma hatası: {e}") }),
                    ))
                    .await;
                return;
            }
        };
        line_buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim().to_string();
            line_buf.drain(..=nl);
            let Some(raw) = line.strip_prefix("data: ").map(str::trim) else {
                continue;
            };
            if raw == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(raw) else {
                continue;
            };
            if let Some(t) = chunk.get("timings").filter(|v| v.is_object()) {
                timings = t.clone();
            }
            let Some(delta) = chunk
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c0| c0.get("delta"))
            else {
                continue;
            };
            if let Some(r_tok) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                if !r_tok.is_empty()
                    && tx
                        .send(sse_event("thinking", json!({ "text": r_tok })))
                        .await
                        .is_err()
                {
                    return;
                }
            }
            if let Some(c_tok) = delta.get("content").and_then(|v| v.as_str()) {
                if !c_tok.is_empty()
                    && tx
                        .send(sse_event("token", json!({ "text": c_tok })))
                        .await
                        .is_err()
                {
                    return;
                }
            }
        }
    }

    if cancelled {
        let _ = tx
            .send(sse_event("done", json!({ "cancelled": true })))
            .await;
    } else {
        let tok_s = (timings
            .get("predicted_per_second")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            * 10.0)
            .round()
            / 10.0;
        let prompt_tok_s = (timings
            .get("prompt_per_second")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            * 10.0)
            .round()
            / 10.0;
        let _ = tx
            .send(sse_event(
                "done",
                json!({
                    "tok_s": tok_s,
                    "prompt_tok_s": prompt_tok_s,
                    "prompt_n": timings.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0),
                    "cached_n": timings.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0),
                    "predicted_n": timings.get("predicted_n").and_then(|v| v.as_u64()).unwrap_or(0),
                }),
            ))
            .await;
    }
}
