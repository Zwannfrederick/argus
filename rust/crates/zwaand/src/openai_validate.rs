//! Strict OpenAI `/v1/*` request validation, error formatting, and usage normalization.
//!
//! Zero silent parameter drops: every unsupported or unknown key is explicitly rejected
//! with HTTP 400 and OpenAI's `invalid_request_error` / `unsupported_parameter` envelope.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

pub const CHAT_ALLOWED_KEYS: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "stop",
    "seed",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "reasoning_effort",
    "n",
    "user",
    // Documented Zwaan extensions ("argus_routing" retained as compatibility alias)
    "zwaan_routing",
    "argus_routing",
    "moe_top_k",
    "moe_top_k_layers",
    "think_k",
    "lora_id",
    "lora",
    "enable_thinking",
    "chat_template_kwargs",
    "cache_prompt",
    "voc",
];

pub const COMPLETIONS_ALLOWED_KEYS: &[&str] = &[
    "model",
    "prompt",
    "stream",
    "stream_options",
    "max_tokens",
    "temperature",
    "top_p",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "echo",
    "suffix",
    "n",
    "best_of",
    "user",
    // Documented Zwaan extensions ("argus_routing" retained as compatibility alias)
    "zwaan_routing",
    "argus_routing",
    "moe_top_k",
    "moe_top_k_layers",
    "lora_id",
    "lora",
    "cache_prompt",
];

pub const EMBEDDINGS_ALLOWED_KEYS: &[&str] = &[
    "model",
    "input",
    "encoding_format",
    "user",
    // Documented Zwaan extensions
    "preserve_kv",
    "moe_top_k",
    "moe_top_k_layers",
];

pub fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    param: Option<&str>,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": param,
                "code": code,
            }
        })),
    )
        .into_response()
}

pub fn reject_unknown_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    endpoint: &str,
) -> Result<(), Response> {
    for k in obj.keys() {
        if !allowed.contains(&k.as_str()) {
            let hint = match k.as_str() {
                "functions" | "function_call" => " (use 'tools' and 'tool_choice' instead)",
                "dimensions" => " (embedding dimensions are fixed by the loaded model)",
                "audio" | "modalities" => " (audio output modalities are not supported)",
                "store" | "service_tier" | "prediction" | "web_search_options" => {
                    " (cloud-only OpenAI feature not supported by local Zwaan runtime)"
                }
                _ => "",
            };
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(k),
                format!(
                    "Unsupported parameter '{k}' on {endpoint}{hint}; see docs/openai-compatibility.md"
                ),
            ));
        }
    }
    Ok(())
}

pub fn validate_stream_options(obj: &Map<String, Value>) -> Result<bool, Response> {
    let Some(so) = obj.get("stream_options").filter(|v| !v.is_null()) else {
        return Ok(false);
    };
    let Some(so_map) = so.as_object() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_type",
            Some("stream_options"),
            "'stream_options' must be an object",
        ));
    };
    for k in so_map.keys() {
        if k != "include_usage" {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some("stream_options"),
                format!(
                    "Unsupported stream_options field '{k}' (only 'include_usage' is supported)"
                ),
            ));
        }
    }
    Ok(so_map
        .get("include_usage")
        .and_then(|v| v.as_bool())
        .unwrap_or(false))
}

pub fn validate_single_slot_n(obj: &Map<String, Value>, endpoint: &str) -> Result<(), Response> {
    if let Some(n_val) = obj.get("n").filter(|v| !v.is_null()) {
        let Some(n) = n_val.as_u64() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_type",
                Some("n"),
                "'n' must be a positive integer",
            ));
        };
        if n != 1 {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some("n"),
                format!(
                    "'{endpoint}' only supports n=1 on single-slot (-np 1) Zwaan runtime (got n={n})"
                ),
            ));
        }
    }
    if let Some(bo_val) = obj.get("best_of").filter(|v| !v.is_null()) {
        if bo_val.as_u64() != Some(1) {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some("best_of"),
                "'best_of' > 1 is not supported on single-slot (-np 1) Zwaan runtime",
            ));
        }
    }
    Ok(())
}

pub fn validate_response_format(obj: &Map<String, Value>) -> Result<(), Response> {
    let Some(rf) = obj.get("response_format").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let Some(rf_obj) = rf.as_object() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_type",
            Some("response_format"),
            "'response_format' must be an object",
        ));
    };
    match rf_obj.get("type").and_then(|v| v.as_str()) {
        Some("text") | Some("json_object") | Some("json_schema") => Ok(()),
        other => Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_parameter",
            Some("response_format"),
            format!(
                "Unsupported response_format.type {other:?} (supported: text, json_object, json_schema)"
            ),
        )),
    }
}

pub fn validate_zwaan_routing_and_k(obj: &Map<String, Value>) -> Result<(), Response> {
    let routing_key = if obj.contains_key("zwaan_routing") {
        "zwaan_routing"
    } else {
        "argus_routing"
    };
    if let Some(r) = obj
        .get("zwaan_routing")
        .or_else(|| obj.get("argus_routing"))
        .filter(|v| !v.is_null())
    {
        let Some(rs) = r.as_str() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_type",
                Some(routing_key),
                format!("'{routing_key}' must be a string"),
            ));
        };
        if !matches!(rs, "fast" | "balanced" | "deep" | "hourglass" | "auto") {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(routing_key),
                format!(
                    "Unsupported {routing_key} '{rs}' (allowed: fast, balanced, deep, hourglass, auto)"
                ),
            ));
        }
    }
    if let Some(k) = obj.get("moe_top_k").filter(|v| !v.is_null()) {
        match k.as_u64() {
            Some(v) if v <= 64 => {}
            _ => {
                return Err(openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_value",
                    Some("moe_top_k"),
                    "'moe_top_k' must be an integer in 0..=64",
                ));
            }
        }
    }
    Ok(())
}

/// Enforce model-architecture capability gating: reject MoE-only parameters on non-MoE models
/// with explicit HTTP 400 (`unsupported_for_model_architecture`) rather than silently swallowing them.
pub fn validate_model_architecture_params(
    obj: &Map<String, Value>,
    has_routed_moe: bool,
    arch_class: &str,
) -> Result<(), Response> {
    if has_routed_moe {
        return Ok(());
    }
    if obj
        .get("moe_top_k")
        .and_then(|v| v.as_u64())
        .is_some_and(|k| k > 0)
    {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_for_model_architecture",
            Some("moe_top_k"),
            format!(
                "'moe_top_k' is only supported on sparse MoE models; active model architecture is '{arch_class}'"
            ),
        ));
    }
    if obj
        .get("moe_top_k_layers")
        .filter(|v| !v.is_null())
        .is_some()
    {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_for_model_architecture",
            Some("moe_top_k_layers"),
            format!(
                "'moe_top_k_layers' is only supported on sparse MoE models; active model architecture is '{arch_class}'"
            ),
        ));
    }
    let route_key = if obj.contains_key("zwaan_routing") {
        "zwaan_routing"
    } else {
        "argus_routing"
    };
    if let Some(route) = obj
        .get("zwaan_routing")
        .or_else(|| obj.get("argus_routing"))
        .and_then(|v| v.as_str())
    {
        if matches!(route, "fast" | "balanced" | "deep" | "hourglass") {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_for_model_architecture",
                Some(route_key),
                format!(
                    "'{route_key}={route}' selects MoE expert Top-K and is unsupported on '{arch_class}' models"
                ),
            ));
        }
    }
    Ok(())
}

pub fn ensure_usage_object(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    if obj.get("usage").and_then(|v| v.as_object()).is_some() {
        return;
    }
    if let Some(tim) = obj.get("timings").and_then(|v| v.as_object()) {
        let prompt_n = tim.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0)
            + tim.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
        let completion_n = tim.get("predicted_n").and_then(|v| v.as_u64()).unwrap_or(0);
        obj.insert(
            "usage".into(),
            json!({
                "prompt_tokens": prompt_n,
                "completion_tokens": completion_n,
                "total_tokens": prompt_n + completion_n,
            }),
        );
    }
}
