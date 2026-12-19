//! Embedded WASM frontend plus the generated favicon.
//! Port of the previous Go `embed.go`.

use axum::body::Body;
use axum::http::{header, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

#[derive(RustEmbed)]
#[folder = "../frontend/dist"]
struct FrontendAssets;

static FAVICON_PNG: &[u8] = include_bytes!("../../web/favicon.png");

/// Wraps a square PNG in a single-entry ICO container (PNG-compressed ICO is
/// supported by every modern browser and keeps the icon tiny).
pub fn ico_from_png(png: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(22 + png.len());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // type: icon
    out.extend_from_slice(&1u16.to_le_bytes()); // one image
    out.push(0); // width 256
    out.push(0); // height 256
    out.push(0); // palette size
    out.push(0); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // color planes
    out.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
    out.extend_from_slice(&(png.len() as u32).to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes()); // offset of the image data
    out.extend_from_slice(png);
    out
}

fn content_type(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if path.ends_with(".js") {
        "text/javascript; charset=utf-8"
    } else if path.ends_with(".wasm") {
        "application/wasm"
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if path.ends_with(".png") {
        "image/png"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else {
        "application/octet-stream"
    }
}

/// Serves the embedded UI; `/` maps to index.html.
pub async fn static_handler(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    match path {
        "favicon.ico" => {
            return (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, "image/x-icon"),
                    (header::CACHE_CONTROL, "public, max-age=3600"),
                ],
                Body::from(ico_from_png(FAVICON_PNG)),
            )
                .into_response()
        }
        "favicon.png" | "apple-touch-icon.png" => {
            return (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, "image/png"),
                    (header::CACHE_CONTROL, "public, max-age=3600"),
                ],
                Body::from(FAVICON_PNG.to_vec()),
            )
                .into_response()
        }
        _ => {}
    }
    let path = if path.is_empty() { "index.html" } else { path };
    match FrontendAssets::get(path) {
        Some(content) => {
            let mut headers = axum::http::HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, content_type(path).parse().unwrap());
            if path == "index.html" {
                headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
            }
            (
                StatusCode::OK,
                headers,
                Body::from(content.data.into_owned()),
            )
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}
