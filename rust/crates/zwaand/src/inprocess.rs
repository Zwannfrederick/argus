//! In-process native inference runtime for `zwaand --engine inprocess`.
//!
//! Calls `libzwaan_engine` directly via `zwaan_core::engine` without spawning `llama-server`.
//! Safety note: in-process execution shares the `zwaand` process address space with CUDA/GGML;
//! `libzwaan_engine` enforces a C++ exception firewall, but cannot isolate native driver
//! segfaults (`--engine subprocess` remains the default until parity & soak gates complete).

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;
use tokio::sync::{mpsc, Mutex as AsyncMutex, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{info, warn};
use zwaan_core::command::{default_cpu_threads, plan_llama_server_launch};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX};
use zwaan_core::engine::ffi::ZWAAN_CAP_P3_LAYER_MAJOR;
use zwaan_core::engine::{
    CancelToken, ChatMessage, ContextParams, EngineCapabilities, EngineError, EngineImplementation,
    EngineParams, EngineStatus, EngineTelemetry, KvDtype, LazyMode, LoadMode, ModelInfo,
    ModelParams, NativeContext, NativeEngine, NativeModel, PrefillMode, SamplingParams,
    StreamTextFilter,
};
use zwaan_core::hw_discovery::GpuBackendKind;
use zwaan_core::planner::PlacementMode;
use zwaan_core::telemetry::GpuTelemetry;

/// Wraps a `ReceiverStream` so dropping it before natural completion (e.g. HTTP/SSE client
/// disconnect) immediately fires `CancelToken::cancel()` -> native `zwaan_context_cancel()`.
pub struct CancelOnDropStream<T> {
    inner: ReceiverStream<T>,
    cancel: Option<CancelToken>,
    finished: bool,
}

impl<T> CancelOnDropStream<T> {
    pub fn new(rx: mpsc::Receiver<T>, cancel: Option<CancelToken>) -> Self {
        Self {
            inner: ReceiverStream::new(rx),
            cancel,
            finished: false,
        }
    }
}

impl<T> Stream for CancelOnDropStream<T> {
    type Item = T;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Ready(None) => {
                this.finished = true;
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

impl<T> Drop for CancelOnDropStream<T> {
    fn drop(&mut self) {
        if !self.finished {
            if let Some(tok) = self.cancel.take() {
                tok.cancel();
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct InProcessStatus {
    pub ready: bool,
    pub state: String,
    pub model_path: String,
    pub model_name: String,
    pub n_ctx: u32,
    pub n_layers: i32,
    pub plan_summary: String,
    pub last_error: Option<String>,
    pub capabilities: Option<EngineCapabilities>,
    pub context_recreations: u64,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt: String,
    pub messages: Option<Vec<ChatMessage>>,
    pub sampling: SamplingParams,
    pub max_tokens: u32,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Delta(String),
    Done(GenerationStats),
    Cancelled(GenerationStats),
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub prompt_ms: f64,
    pub predicted_ms: f64,
    pub context_recreated: bool,
}

struct LoadedModelState {
    model_path: PathBuf,
    model_id: String,
    model_info: ModelInfo,
    model: NativeModel,
    ctx: NativeContext,
    ctx_params: ContextParams,
    plan_summary: String,
}

pub struct InProcessRuntime {
    implementation: EngineImplementation,
    engine: StdMutex<Option<NativeEngine>>,
    loaded: Arc<AsyncMutex<Option<LoadedModelState>>>,
    active_cancel: Arc<StdMutex<Option<CancelToken>>>,
    status: Arc<RwLock<InProcessStatus>>,
}

impl Default for InProcessRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl InProcessRuntime {
    pub fn new() -> Self {
        Self::with_implementation(EngineImplementation::Reference)
    }

    pub fn with_implementation(implementation: EngineImplementation) -> Self {
        Self {
            implementation,
            engine: StdMutex::new(None),
            loaded: Arc::new(AsyncMutex::new(None)),
            active_cancel: Arc::new(StdMutex::new(None)),
            status: Arc::new(RwLock::new(InProcessStatus {
                state: "IDLE".into(),
                ..InProcessStatus::default()
            })),
        }
    }

    fn ensure_engine(&self) -> Result<NativeEngine, String> {
        let mut guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref eng) = *guard {
            return Ok(eng.clone());
        }
        let eng = NativeEngine::open_with_implementation(
            self.implementation,
            &EngineParams {
                quiet_logs: true,
                enable_timing: false,
            },
        )
        .map_err(|e| e.to_string())?;
        *guard = Some(eng.clone());
        Ok(eng)
    }

    pub async fn status(&self) -> InProcessStatus {
        self.status.read().await.clone()
    }

    pub async fn telemetry_snapshot(&self) -> Option<EngineTelemetry> {
        let guard = self.loaded.lock().await;
        guard.as_ref().and_then(|st| st.ctx.telemetry().ok())
    }

    pub fn active_cancel_token(&self) -> Option<CancelToken> {
        self.active_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn cancel_active(&self) -> bool {
        let tok = self.active_cancel_token();
        if let Some(t) = tok {
            t.cancel();
            true
        } else {
            false
        }
    }

    pub async fn unload(&self) {
        self.cancel_active();
        let mut guard = self.loaded.lock().await;
        *guard = None;
        *self.active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let mut st = self.status.write().await;
        st.ready = false;
        st.state = "STOPPED".into();
    }

    pub async fn load_from_config(
        &self,
        cfg: &ZwaanConfig,
        gpu: &GpuTelemetry,
        free_ram_mib: Option<f64>,
        repo_root: Option<&Path>,
    ) -> Result<String, String> {
        let model_path_str = cfg
            .llama_server_model
            .clone()
            .ok_or_else(|| "no model configured (llama_server_model is empty)".to_string())?;
        let model_path = PathBuf::from(&model_path_str);
        if !model_path.is_file() {
            return Err(format!("model file not found: {}", model_path.display()));
        }

        {
            let mut st = self.status.write().await;
            st.ready = false;
            st.state = "STARTING".into();
            st.last_error = None;
        }

        let engine = self.ensure_engine()?;
        let caps = engine.capabilities().map_err(|e| e.to_string())?;
        let cfg_owned = cfg.clone();
        let gpu_owned = gpu.clone();
        let repo_owned = repo_root.map(Path::to_path_buf);

        let load_res = tokio::task::spawn_blocking(move || {
            let (model_params, ctx_params, summary) = resolve_inprocess_params(
                &cfg_owned,
                &gpu_owned,
                free_ram_mib,
                repo_owned.as_deref(),
                &model_path,
                &caps,
            )?;
            let model = engine
                .load_model(&model_path, &model_params)
                .map_err(|e| e.to_string())?;
            let model_info = model.info().map_err(|e| e.to_string())?;
            let ctx = model
                .create_context(&ctx_params)
                .map_err(|e| e.to_string())?;
            let model_id = model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("zwaan-local")
                .to_string();
            Ok::<_, String>((
                LoadedModelState {
                    model_path,
                    model_id,
                    model_info,
                    model,
                    ctx,
                    ctx_params,
                    plan_summary: summary,
                },
                caps,
            ))
        })
        .await
        .map_err(|e| format!("inprocess load task join failed: {e}"))?;

        match load_res {
            Ok((loaded, caps)) => {
                let summary = loaded.plan_summary.clone();
                let cancel = loaded.ctx.cancel_token();
                *self.active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel);
                {
                    let mut st = self.status.write().await;
                    st.ready = true;
                    st.state = "READY".into();
                    st.model_path = loaded.model_path.to_string_lossy().into_owned();
                    st.model_name = loaded.model_id.clone();
                    st.n_ctx = loaded.ctx_params.n_ctx;
                    st.n_layers = loaded.model_info.n_layers;
                    st.plan_summary = summary.clone();
                    st.last_error = None;
                    st.capabilities = Some(caps);
                }
                *self.loaded.lock().await = Some(loaded);
                info!(summary = %summary, "in-process libzwaan_engine ready (no llama-server spawned)");
                Ok(summary)
            }
            Err(err) => {
                let mut st = self.status.write().await;
                st.ready = false;
                st.state = "ERROR".into();
                st.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// Execute a single completion/chat generation directly against `NativeContext`,
    /// streaming deltas to `tx` and guaranteeing DMA drain + rollback / recreation on abort.
    pub async fn run_generation(&self, req: GenerationRequest, tx: mpsc::Sender<GenerationEvent>) {
        let mut guard = self.loaded.lock().await;
        let Some(mut state) = guard.take() else {
            let _ = tx
                .send(GenerationEvent::Error(
                    "In-process engine has no loaded model".into(),
                ))
                .await;
            return;
        };

        let cancel_tok = state.ctx.cancel_token();
        cancel_tok.reset();
        *self.active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel_tok.clone());

        let tx_bg = tx.clone();
        let (returned_state, recreated) = tokio::task::spawn_blocking(move || {
            let recreated = run_generation_blocking(&mut state, req, &tx_bg, &cancel_tok);
            (state, recreated)
        })
        .await
        .expect("inprocess generation blocking task panicked");

        let next_cancel = returned_state.ctx.cancel_token();
        *self.active_cancel.lock().unwrap_or_else(|e| e.into_inner()) = Some(next_cancel);
        *guard = Some(returned_state);

        if recreated {
            let mut st = self.status.write().await;
            st.context_recreations += 1;
        }
    }
}

fn run_generation_blocking(
    state: &mut LoadedModelState,
    req: GenerationRequest,
    tx: &mpsc::Sender<GenerationEvent>,
    cancel_tok: &CancelToken,
) -> bool {
    let mut context_recreated = false;

    if state.ctx.is_invalid() {
        match recreate_context(state) {
            Ok(()) => context_recreated = true,
            Err(e) => {
                let _ = tx.blocking_send(GenerationEvent::Error(e));
                return false;
            }
        }
    }

    if let Err(e) = state.ctx.reset() {
        if e.is_context_invalid() {
            match recreate_context(state) {
                Ok(()) => context_recreated = true,
                Err(re) => {
                    let _ = tx.blocking_send(GenerationEvent::Error(re));
                    return false;
                }
            }
        } else {
            let _ = tx.blocking_send(GenerationEvent::Error(e.to_string()));
            return context_recreated;
        }
    }

    let prompt_text = if let Some(ref msgs) = req.messages {
        match state.model.apply_chat_template(None, msgs, true) {
            Ok(rendered) => rendered,
            Err(_) => format_fallback_chat(msgs),
        }
    } else {
        req.prompt.clone()
    };

    let parse_special = req.messages.is_some();
    let tokens = match state.model.tokenize(&prompt_text, true, parse_special) {
        Ok(t) => t,
        Err(e) => {
            let _ = tx.blocking_send(GenerationEvent::Error(format!("tokenize failed: {e}")));
            return context_recreated;
        }
    };
    if tokens.is_empty() {
        let _ = tx.blocking_send(GenerationEvent::Done(GenerationStats {
            finish_reason: "stop".into(),
            context_recreated,
            ..GenerationStats::default()
        }));
        return context_recreated;
    }

    let max_ctx = state.ctx_params.n_ctx as usize;
    if tokens.len() >= max_ctx {
        let _ = tx.blocking_send(GenerationEvent::Error(format!(
            "prompt length ({}) exceeds context size ({max_ctx})",
            tokens.len()
        )));
        return context_recreated;
    }

    let t_prefill = Instant::now();
    if let Err(e) = state.ctx.eval_prefill(0, &tokens, 0, true) {
        let recreated = ensure_healthy_after_error(state, &e);
        context_recreated |= recreated;
        if e.is_cancelled() || cancel_tok.is_cancelled() {
            let _ = tx.blocking_send(GenerationEvent::Cancelled(GenerationStats {
                prompt_tokens: tokens.len(),
                finish_reason: "cancelled".into(),
                prompt_ms: t_prefill.elapsed().as_secs_f64() * 1000.0,
                context_recreated,
                ..GenerationStats::default()
            }));
        } else {
            let _ = tx.blocking_send(GenerationEvent::Error(e.to_string()));
        }
        return context_recreated;
    }
    let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let mut filter = StreamTextFilter::new(req.stop_sequences);
    let mut recent: Vec<i32> = Vec::with_capacity(req.max_tokens.min(512) as usize);
    let mut pos = tokens.len() as i32;
    let max_gen = req
        .max_tokens
        .min((max_ctx.saturating_sub(tokens.len())) as u32);
    let t_decode = Instant::now();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "length".to_string();

    for step in 0..max_gen {
        if cancel_tok.is_cancelled() || tx.is_closed() {
            cancel_tok.cancel();
            finish_reason = "cancelled".into();
            break;
        }
        let tok = match state.ctx.sample_next(-1, &req.sampling, &recent) {
            Ok(t) => t,
            Err(e) => {
                context_recreated |= ensure_healthy_after_error(state, &e);
                let _ = tx.blocking_send(GenerationEvent::Error(e.to_string()));
                return context_recreated;
            }
        };
        if state.model.is_eog(tok) {
            finish_reason = "stop".into();
            break;
        }
        completion_tokens += 1;
        recent.push(tok);

        match state.model.token_to_piece_bytes(tok, false) {
            Ok(piece) => {
                let delta = filter.push_bytes(&piece);
                if !delta.is_empty() && tx.blocking_send(GenerationEvent::Delta(delta)).is_err() {
                    cancel_tok.cancel();
                    finish_reason = "cancelled".into();
                    break;
                }
                if filter.is_stopped() {
                    finish_reason = "stop".into();
                    break;
                }
            }
            Err(e) => {
                let _ = tx.blocking_send(GenerationEvent::Error(e.to_string()));
                return context_recreated;
            }
        }

        if step + 1 < max_gen {
            if let Err(e) = state.ctx.eval_decode(0, tok, pos, true) {
                context_recreated |= ensure_healthy_after_error(state, &e);
                if e.is_cancelled() || cancel_tok.is_cancelled() {
                    finish_reason = "cancelled".into();
                    break;
                }
                let _ = tx.blocking_send(GenerationEvent::Error(e.to_string()));
                return context_recreated;
            }
            pos += 1;
        }
    }

    if finish_reason != "cancelled" {
        let tail = filter.finish();
        if !tail.is_empty() {
            let _ = tx.blocking_send(GenerationEvent::Delta(tail));
        }
    } else if state.ctx.is_invalid() {
        context_recreated |= recreate_context(state).is_ok();
    }

    let stats = GenerationStats {
        prompt_tokens: tokens.len(),
        completion_tokens,
        finish_reason: finish_reason.clone(),
        prompt_ms,
        predicted_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
        context_recreated,
    };
    let ev = if finish_reason == "cancelled" {
        GenerationEvent::Cancelled(stats)
    } else {
        GenerationEvent::Done(stats)
    };
    let _ = tx.blocking_send(ev);
    context_recreated
}

fn ensure_healthy_after_error(state: &mut LoadedModelState, err: &EngineError) -> bool {
    let invalid = err.is_context_invalid() || state.ctx.is_invalid();
    if invalid {
        warn!("in-process context invalidated after abort/error; recreating clean context");
        return recreate_context(state).is_ok();
    }
    if matches!(
        err,
        EngineError::Native {
            status: EngineStatus::Cancelled,
            ..
        }
    ) {
        let _ = state.ctx.reset();
    }
    false
}

fn recreate_context(state: &mut LoadedModelState) -> Result<(), String> {
    let fresh = state
        .model
        .create_context(&state.ctx_params)
        .map_err(|e| format!("failed to recreate clean native context: {e}"))?;
    state.ctx = fresh;
    Ok(())
}

fn format_fallback_chat(msgs: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in msgs {
        out.push_str(&m.role);
        out.push_str(": ");
        out.push_str(&m.content);
        out.push('\n');
    }
    out.push_str("assistant: ");
    out
}

fn resolve_inprocess_params(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    repo_root: Option<&Path>,
    _model_path: &Path,
    caps: &EngineCapabilities,
) -> Result<(ModelParams, ContextParams, String), String> {
    let (def_threads, def_threads_batch) = default_cpu_threads();
    let explicit_backend = GpuBackendKind::parse_device_mode(&cfg.device_mode);
    let selected_gpu = if explicit_backend == Some(GpuBackendKind::CpuOnly) {
        None
    } else {
        gpu.select_gpu(cfg.gpu_device.as_deref(), explicit_backend)
    };
    let pci_bus_id = selected_gpu
        .map(|g| g.bus_id.clone())
        .filter(|s| !s.is_empty());

    let lp =
        plan_llama_server_launch(cfg, gpu, free_ram_mib, repo_root).map_err(|e| e.to_string())?;
    let eff_ctx = lp
        .effective_memory_config
        .as_ref()
        .map(|e| e.num_ctx)
        .unwrap_or(if cfg.num_ctx == AUTO_NUM_CTX {
            8192
        } else {
            cfg.num_ctx
        });
    let eff_kv = lp
        .effective_memory_config
        .as_ref()
        .map(|e| e.kv_cache_type.clone())
        .unwrap_or_else(|| cfg.kv_cache_type.clone());
    let summary = lp.summary;
    let placement = lp.placement;

    let mut mp = ModelParams {
        n_gpu_layers: cfg.n_gpu_layers.unwrap_or(99),
        n_cpu_moe: cfg.n_cpu_moe.map(|v| v as i32).unwrap_or(-1),
        load_mode: match cfg.load_mode.as_deref() {
            Some("none") | Some("repack") => LoadMode::None,
            Some("mmap") => LoadMode::Mmap,
            _ => LoadMode::Auto,
        },
        lazy_mode: match cfg.lazy_mode.as_deref() {
            Some("on") => LazyMode::On,
            Some("off") => LazyMode::Off,
            _ => LazyMode::Auto,
        },
        no_host: cfg.no_host.unwrap_or(false),
        use_mlock: false,
        pci_bus_id: pci_bus_id.clone(),
        tensor_overrides: cfg.tensor_overrides.clone().unwrap_or_default(),
    };

    let kv_dt = KvDtype::parse(&eff_kv);
    let mut cp = ContextParams {
        n_ctx: eff_ctx.max(512),
        n_batch: cfg.batch_size.unwrap_or(eff_ctx.clamp(512, 8192)),
        n_ubatch: cfg.ubatch_size.unwrap_or(512),
        n_seq_max: 1,
        n_threads: cfg.threads.unwrap_or(def_threads) as i32,
        n_threads_batch: cfg.threads_batch.unwrap_or(def_threads_batch) as i32,
        kv_offload: cfg.kv_offload.resolve_explicit().unwrap_or(true),
        flash_attn: cfg.flash_attn != "off",
        kv_type_k: kv_dt,
        kv_type_v: kv_dt,
        prefill_mode: PrefillMode::Auto,
        p3_buffers: cfg.p3_buffers.explicit().map(u32::from).unwrap_or(0),
        p3_chunk_mib: cfg.p3_chunk_mib.unwrap_or(0),
        vram_margin_bytes: cfg
            .vram_reserve_mib
            .filter(|&m| m > 0.0)
            .map(|m| (m * 1_048_576.0) as u64)
            .unwrap_or(0),
        ram_reserve_bytes: cfg
            .ram_reserve
            .map(|g| u64::from(g) * 1_073_741_824)
            .unwrap_or(0),
        auto_policy: true,
        adaptive_mtp: cfg.adaptive_mtp,
        pci_bus_id,
        ..ContextParams::default()
    };

    if let Some(pl) = placement {
        mp.n_gpu_layers = pl.n_gpu_layers;
        if let Some(ncm) = pl.n_cpu_moe {
            mp.n_cpu_moe = ncm as i32;
        }
        mp.no_host = pl.no_host;
        mp.load_mode = match pl.load_mode.as_deref() {
            Some("none") => LoadMode::None,
            Some("mmap") => LoadMode::Mmap,
            _ => LoadMode::Auto,
        };
        if !pl.tensor_overrides.is_empty() && mp.tensor_overrides.is_empty() {
            mp.tensor_overrides = pl.tensor_overrides;
        }
        cp.kv_offload = pl.kv_offload;
        cp.prefill_mode =
            if pl.p3_enabled && (caps.capability_flags & ZWAAN_CAP_P3_LAYER_MAJOR) != 0 {
                PrefillMode::LayerMajorP3
            } else if pl.mode == PlacementMode::HeteroMoe && !pl.p3_enabled {
                PrefillMode::BatchMajor
            } else {
                PrefillMode::Auto
            };
        if cp.p3_buffers == 0 {
            cp.p3_buffers = u32::from(pl.p3_buffers);
        }
    }

    // Reconcile against loaded native engine capabilities: a CPU-only library
    // (such as the default Linux x86_64 CPU wheel) cannot accept a GPU PCI bus ID
    // or GPU layer/KV offload even when the host has an NVIDIA/Vulkan GPU installed.
    if caps.backend_name.eq_ignore_ascii_case("cpu") {
        mp.n_gpu_layers = 0;
        mp.pci_bus_id = None;
        cp.kv_offload = false;
        cp.pci_bus_id = None;
        cp.p3_buffers = 0;
        cp.prefill_mode = PrefillMode::Auto;
    }

    Ok((mp, cp, summary))
}
