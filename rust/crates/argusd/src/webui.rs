use std::fs;
use std::path::PathBuf;

use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::api::AppState;

const INDEX_HTML: &str = include_str!("../../../../argus_cache/webui/static/index.html");
const STYLES_CSS: &str = include_str!("../../../../argus_cache/webui/static/styles.css");
const MARKDOWN_JS: &str = include_str!("../../../../argus_cache/webui/static/markdown.js");
const APP_JS: &str = include_str!("../../../../argus_cache/webui/static/app.js");

fn static_response(body: String, content_type: &'static str, no_store: bool) -> Response {
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if no_store {
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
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
    let html =
        read_override(&state.static_dir, "index.html").unwrap_or_else(|| INDEX_HTML.to_string());
    static_response(html, "text/html; charset=utf-8", true)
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
    static_response(body, content_type, false)
}
