use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::api::AppState;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const STYLES_CSS: &str = include_str!("../assets/styles.css");
const MARKDOWN_JS: &str = include_str!("../assets/markdown.js");
const APP_JS: &str = include_str!("../assets/app.js");

fn fnv1a_hex(parts: &[&[u8]]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for part in parts {
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{:08x}", (h ^ (h >> 32)) as u32)
}

/// Deterministic build+content asset version tag (`<crate_version>-<hash>`) so browser
/// clients fetch updated static JS/CSS automatically without requiring a hard refresh.
pub fn embedded_asset_version() -> &'static str {
    static TAG: OnceLock<String> = OnceLock::new();
    TAG.get_or_init(|| {
        let hash = fnv1a_hex(&[
            STYLES_CSS.as_bytes(),
            MARKDOWN_JS.as_bytes(),
            APP_JS.as_bytes(),
        ]);
        format!("{}-{hash}", argus_core::VERSION)
    })
}

fn cache_bust_index_html(html: String, tag: &str) -> String {
    html.replace(
        "/static/styles.css\"",
        &format!("/static/styles.css?v={tag}\""),
    )
    .replace(
        "/static/markdown.js\"",
        &format!("/static/markdown.js?v={tag}\""),
    )
    .replace("/static/app.js\"", &format!("/static/app.js?v={tag}\""))
}

fn static_response(
    body: String,
    content_type: &'static str,
    cache_control: &'static str,
) -> Response {
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    resp
}

fn read_override(static_dir: &Option<PathBuf>, filename: &str) -> Option<String> {
    let dir = static_dir.as_ref()?;
    if filename.contains('/') || filename.contains('\\') || filename.contains("..") {
        return None;
    }
    fs::read_to_string(dir.join(filename)).ok()
}

pub async fn index_page(State(state): State<AppState>) -> Response {
    let raw =
        read_override(&state.static_dir, "index.html").unwrap_or_else(|| INDEX_HTML.to_string());
    let tag = if state.static_dir.is_some() {
        let css = read_override(&state.static_dir, "styles.css")
            .unwrap_or_else(|| STYLES_CSS.to_string());
        let md = read_override(&state.static_dir, "markdown.js")
            .unwrap_or_else(|| MARKDOWN_JS.to_string());
        let app = read_override(&state.static_dir, "app.js").unwrap_or_else(|| APP_JS.to_string());
        format!(
            "{}-{}",
            argus_core::VERSION,
            fnv1a_hex(&[css.as_bytes(), md.as_bytes(), app.as_bytes()])
        )
    } else {
        embedded_asset_version().to_string()
    };
    static_response(
        cache_bust_index_html(raw, &tag),
        "text/html; charset=utf-8",
        "no-store",
    )
}

pub async fn static_asset(State(state): State<AppState>, Path(file): Path<String>) -> Response {
    let (content_type, embedded) = match file.as_str() {
        "styles.css" => ("text/css; charset=utf-8", STYLES_CSS),
        "markdown.js" => ("application/javascript; charset=utf-8", MARKDOWN_JS),
        "app.js" => ("application/javascript; charset=utf-8", APP_JS),
        "index.html" => ("text/html; charset=utf-8", INDEX_HTML),
        _ => return (StatusCode::NOT_FOUND, "not found").into_response(),
    };
    let body = read_override(&state.static_dir, &file).unwrap_or_else(|| embedded.to_string());
    static_response(body, content_type, "no-cache")
}
