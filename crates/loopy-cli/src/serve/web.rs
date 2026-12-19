//! Embedded single-binary web UI asset handlers.

use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};

use super::AppState;

const INDEX_HTML: &str = include_str!("../../web/index.html");
const STYLES_CSS: &str = include_str!("../../web/styles.css");
const MARKDOWN_JS: &str = include_str!("../../web/markdown.js");
const EXAMPLES_JS: &str = include_str!("../../web/examples.js");
const APP_JS: &str = include_str!("../../web/app.js");
const FAVICON_SVG: &str = include_str!("../../web/favicon.svg");

pub async fn serve_index(State(state): State<AppState>) -> Response {
    if state.no_ui {
        return (StatusCode::NOT_FOUND, "Web UI disabled via --no-ui").into_response();
    }
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        INDEX_HTML,
    )
        .into_response()
}

pub async fn serve_asset(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Response {
    if state.no_ui {
        return StatusCode::NOT_FOUND.into_response();
    }
    let (content_type, body): (&str, &str) = match name.as_str() {
        "styles.css" => ("text/css; charset=utf-8", STYLES_CSS),
        "markdown.js" => ("application/javascript; charset=utf-8", MARKDOWN_JS),
        "examples.js" => ("application/javascript; charset=utf-8", EXAMPLES_JS),
        "app.js" => ("application/javascript; charset=utf-8", APP_JS),
        "favicon.svg" => ("image/svg+xml; charset=utf-8", FAVICON_SVG),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}
