//! HTTP / OpenAI SSE & JSON handlers backed directly by `InProcessRuntime` (`libargus_engine`).

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use argus_core::engine::{ChatMessage, SamplingParams};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};
use tokio::sync::{mpsc, OwnedSemaphorePermit};

use crate::api::AppState;
use crate::chat_proxy::{ActiveRequestGuard, ChatReq};
use crate::inprocess::{
    CancelOnDropStream, GenerationEvent, GenerationRequest, InProcessRuntime,
};
use crate::openai_validate::openai_error;

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_sampling(obj: &Map<String, Value>) -> SamplingParams {
    let mut sp = SamplingParams::default();
    if let Some(t) = obj.get("temperature").and_then(|v| v.as_f64()) {
        sp.temperature = t as f32;
    }
    if let Some(k) = obj.get("top_k").and_then(|v| v.as_i64()) {
        sp.top_k = k as i32;
    }
    if let Some(p) = obj.get("top_p").and_then(|v| v.as_f64()) {
        sp.top_p = p as f32;
    }
    if let Some(m) = obj.get("min_p").and_then(|v| v.as_f64()) {
        sp.min_p = m as f32;
    }
    if let Some(rp) = obj.get("repeat_penalty").and_then(|v| v.as_f64()) {
        sp.repeat_penalty = rp as f32;
    }
    if let Some(seed) = obj.get("seed").and_then(|v| v.as_u64()) {
        sp.seed = seed as u32;
    }
    sp
}

fn extract_chat_messages(raw: &[Value]) -> Vec<ChatMessage> {
    raw.iter()
        .map(|m| {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let content = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            ChatMessage { role, content }
        })
        .collect()
}

pub async fn handle_openai_inprocess(
    state: AppState,
    rt: Arc<InProcessRuntime>,
    obj: Map<String, Value>,
    is_chat: bool,
    stream_mode: bool,
    include_usage: bool,
    permit: OwnedSemaphorePermit,
) -> Response {
    let st = rt.status().await;
    if !st.ready {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_not_ready",
            None,
            "In-process engine is not ready yet.",
        );
    }
    let model_id = st.model_name;
    let max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(512);
    let sampling = parse_sampling(&obj);
    let stop_sequences = parse_stop_sequences(obj.get("stop"));

    let gen_req = if is_chat {
        let msgs = obj
            .get("messages")
            .and_then(|v| v.as_array())
            .map(|arr| extract_chat_messages(arr))
            .unwrap_or_default();
        GenerationRequest {
            prompt: String::new(),
            messages: Some(msgs),
            sampling,
            max_tokens,
            stop_sequences,
        }
    } else {
        let prompt = match obj.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        GenerationRequest {
            prompt,
            messages: None,
            sampling,
            max_tokens,
            stop_sequences,
        }
    };

    let req_id = format!(
        "{}-argus-{}",
        if is_chat { "chatcmpl" } else { "cmpl" },
        now_unix_secs()
    );
    let created = now_unix_secs();

    if !stream_mode {
        let _permit = permit;
        let _slot = state.slot_lock.lock().await;
        state.active_requests.fetch_add(1, Ordering::SeqCst);
        let _guard = ActiveRequestGuard(state.active_requests.clone());

        let (tx, mut rx) = mpsc::channel::<GenerationEvent>(64);
        let run_rt = rt.clone();
        let runner = tokio::spawn(async move {
            run_rt.run_generation(gen_req, tx).await;
        });

        let mut text = String::new();
        let mut final_stats = None;
        let mut cancelled = false;
        let mut err_msg = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta(d) => text.push_str(&d),
                GenerationEvent::Done(s) => final_stats = Some(s),
                GenerationEvent::Cancelled(s) => {
                    cancelled = true;
                    final_stats = Some(s);
                }
                GenerationEvent::Error(e) => err_msg = Some(e),
            }
        }
        let _ = runner.await;

        if let Some(e) = err_msg {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inprocess_engine_error",
                None,
                e,
            );
        }
        if cancelled {
            return openai_error(
                StatusCode::from_u16(499).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
                "server_error",
                "request_cancelled",
                None,
                "Request cancelled before completion.",
            );
        }
        let s = final_stats.unwrap_or_default();
        let usage = json!({
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "total_tokens": s.prompt_tokens + s.completion_tokens,
        });
        let timings = json!({
            "prompt_n": s.prompt_tokens,
            "prompt_ms": s.prompt_ms,
            "predicted_n": s.completion_tokens,
            "predicted_ms": s.predicted_ms,
        });
        let body = if is_chat {
            json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": s.finish_reason,
                }],
                "usage": usage,
                "timings": timings,
            })
        } else {
            json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": s.finish_reason,
                }],
                "usage": usage,
                "timings": timings,
            })
        };
        return (StatusCode::OK, Json(body)).into_response();
    }

    // Streaming SSE mode: attach CancelOnDropStream so TCP/SSE disconnect aborts native eval!
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_on_drop = rt.active_cancel_token();
    let run_rt = rt.clone();
    tokio::spawn(async move {
        let _permit = permit;
        let _slot = state.slot_lock.lock().await;
        state.active_requests.fetch_add(1, Ordering::SeqCst);
        let _guard = ActiveRequestGuard(state.active_requests.clone());

        let (gen_tx, mut gen_rx) = mpsc::channel::<GenerationEvent>(64);
        let gen_rt = run_rt.clone();
        let worker = tokio::spawn(async move {
            gen_rt.run_generation(gen_req, gen_tx).await;
        });

        while let Some(ev) = gen_rx.recv().await {
            match ev {
                GenerationEvent::Delta(delta) => {
                    let chunk = if is_chat {
                        json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": delta },
                                "finish_reason": Value::Null,
                            }],
                        })
                    } else {
                        json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": delta,
                                "finish_reason": Value::Null,
                            }],
                        })
                    };
                    if sse_tx
                        .send(Ok(Event::default().data(chunk.to_string())))
                        .await
                        .is_err()
                    {
                        run_rt.cancel_active();
                        break;
                    }
                }
                GenerationEvent::Done(s) => {
                    let finish_chunk = if is_chat {
                        json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": s.finish_reason,
                            }],
                            "timings": {
                                "prompt_n": s.prompt_tokens,
                                "prompt_ms": s.prompt_ms,
                                "predicted_n": s.completion_tokens,
                                "predicted_ms": s.predicted_ms,
                            }
                        })
                    } else {
                        json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": "",
                                "finish_reason": s.finish_reason,
                            }],
                        })
                    };
                    let _ = sse_tx
                        .send(Ok(Event::default().data(finish_chunk.to_string())))
                        .await;
                    if include_usage {
                        let usage_chunk = json!({
                            "id": req_id,
                            "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": s.prompt_tokens,
                                "completion_tokens": s.completion_tokens,
                                "total_tokens": s.prompt_tokens + s.completion_tokens,
                            }
                        });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(usage_chunk.to_string())))
                            .await;
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                GenerationEvent::Cancelled(_) => {
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
                GenerationEvent::Error(e) => {
                    let err_json = json!({
                        "error": { "message": e, "type": "server_error", "code": "inprocess_engine_error" }
                    });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err_json.to_string())))
                        .await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                }
            }
        }
        let _ = worker.await;
    });

    let stream = CancelOnDropStream::new(sse_rx, cancel_on_drop);
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

pub async fn handle_api_chat_inprocess(
    state: AppState,
    rt: Arc<InProcessRuntime>,
    req: ChatReq,
    permit: OwnedSemaphorePermit,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_on_drop = rt.active_cancel_token();
    let run_rt = rt.clone();

    tokio::spawn(async move {
        let _permit = permit;
        let _slot = state.slot_lock.lock().await;
        state.active_requests.fetch_add(1, Ordering::SeqCst);
        let _guard = ActiveRequestGuard(state.active_requests.clone());

        let _ = sse_tx
            .send(Ok(Event::default().event("meta").data(
                json!({ "routing": req.routing, "engine": "inprocess" }).to_string(),
            )))
            .await;

        let gen_req = GenerationRequest {
            prompt: String::new(),
            messages: Some(extract_chat_messages(&req.messages)),
            sampling: SamplingParams {
                temperature: req.temperature as f32,
                ..SamplingParams::default()
            },
            max_tokens: req.max_tokens,
            stop_sequences: Vec::new(),
        };
        let (gen_tx, mut gen_rx) = mpsc::channel::<GenerationEvent>(64);
        let gen_rt = run_rt.clone();
        let worker = tokio::spawn(async move {
            gen_rt.run_generation(gen_req, gen_tx).await;
        });

        while let Some(ev) = gen_rx.recv().await {
            match ev {
                GenerationEvent::Delta(d) => {
                    if sse_tx
                        .send(Ok(Event::default()
                            .event("token")
                            .data(json!({ "content": d }).to_string())))
                        .await
                        .is_err()
                    {
                        run_rt.cancel_active();
                        break;
                    }
                }
                GenerationEvent::Done(s) => {
                    let tps = if s.predicted_ms > 0.0 {
                        s.completion_tokens as f64 / (s.predicted_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let _ = sse_tx
                        .send(Ok(Event::default().event("done").data(
                            json!({
                                "prompt_tokens": s.prompt_tokens,
                                "completion_tokens": s.completion_tokens,
                                "tps": tps,
                                "finish_reason": s.finish_reason,
                            })
                            .to_string(),
                        )))
                        .await;
                }
                GenerationEvent::Cancelled(_) => {
                    let _ = sse_tx
                        .send(Ok(Event::default()
                            .event("done")
                            .data(json!({ "stopped": true }).to_string())))
                        .await;
                }
                GenerationEvent::Error(e) => {
                    let _ = sse_tx
                        .send(Ok(Event::default()
                            .event("error")
                            .data(json!({ "message": e }).to_string())))
                        .await;
                }
            }
        }
        let _ = worker.await;
    });

    let stream = CancelOnDropStream::new(sse_rx, cancel_on_drop);
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}
