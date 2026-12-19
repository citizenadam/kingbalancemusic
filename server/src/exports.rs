//! Song exports (wav/flac/mp3, optional A/B range cut) and ranged file
//! serving. Port of the previous Go `exports.go`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use tokio::process::Command as TokioCommand;

use crate::media::read_wav_header;
use crate::{json_err, AppState};

pub struct ExportKind {
    pub name: &'static str,
    pub content_type: &'static str,
    pub ffmpeg_args: Option<&'static [&'static str]>,
}

pub fn export_kind(name: &str) -> Option<ExportKind> {
    match name {
        "wav" => Some(ExportKind {
            name: "wav",
            content_type: "audio/wav",
            ffmpeg_args: None,
        }),
        "flac" => Some(ExportKind {
            name: "flac",
            content_type: "audio/flac",
            ffmpeg_args: Some(&["-c:a", "flac", "-sample_fmt", "s32"]),
        }),
        "mp3" => Some(ExportKind {
            name: "mp3",
            content_type: "audio/mpeg",
            ffmpeg_args: Some(&["-c:a", "libmp3lame", "-b:a", "320k"]),
        }),
        _ => None,
    }
}

/// Accepts "start-end" in seconds (either side may be empty).
pub fn parse_range(raw: &str, duration: f64) -> (f64, f64, bool) {
    let raw = raw.trim();
    if raw.is_empty() {
        return (0.0, duration, false);
    }
    let Some((start_raw, end_raw)) = raw.split_once('-') else {
        return (0.0, duration, false);
    };
    let (mut start, mut end) = (0.0, duration);
    if !start_raw.is_empty() {
        match start_raw.parse::<f64>() {
            Ok(v) if v >= 0.0 => start = v,
            _ => return (0.0, duration, false),
        }
    }
    if !end_raw.is_empty() {
        match end_raw.parse::<f64>() {
            Ok(v) if v > start => end = v,
            _ => return (0.0, duration, false),
        }
    }
    if end > duration {
        end = duration;
    }
    if start >= end {
        return (0.0, duration, false);
    }
    (start, end, start > 0.0 || end < duration)
}

/// Streams frames in [start,end) seconds from src to dst unchanged.
pub fn write_wav_range(src: &Path, dst: &Path, start: f64, end: f64) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let info = read_wav_header(src).map_err(|e| e.to_string())?;
    let mut input = std::fs::File::open(src).map_err(|e| e.to_string())?;
    let frame_size = u64::from(info.bits / 8) * u64::from(info.channels);
    let duration = info.frames as f64 / f64::from(info.sample_rate);
    if start < 0.0 || end > duration + 1e-6 || start >= end {
        return Err("range outside audio".into());
    }
    let first = (start * f64::from(info.sample_rate)) as u64;
    let mut last = (end * f64::from(info.sample_rate)) as u64;
    if last > info.frames {
        last = info.frames;
    }
    if last <= first {
        return Err("empty range".into());
    }
    let count = last - first;
    input
        .seek(SeekFrom::Start(info.data_offset + first * frame_size))
        .map_err(|e| e.to_string())?;
    let mut out = std::fs::File::create(dst).map_err(|e| e.to_string())?;
    let data_size = count * frame_size;
    let mut head = [0u8; 44];
    head[0..4].copy_from_slice(b"RIFF");
    head[4..8].copy_from_slice(&((36 + data_size) as u32).to_le_bytes());
    head[8..12].copy_from_slice(b"WAVE");
    head[12..16].copy_from_slice(b"fmt ");
    head[16..20].copy_from_slice(&16u32.to_le_bytes());
    head[20..22].copy_from_slice(&1u16.to_le_bytes());
    head[22..24].copy_from_slice(&info.channels.to_le_bytes());
    head[24..28].copy_from_slice(&info.sample_rate.to_le_bytes());
    head[28..32]
        .copy_from_slice(&((u64::from(info.sample_rate) * frame_size) as u32).to_le_bytes());
    head[32..34].copy_from_slice(&(frame_size as u16).to_le_bytes());
    head[34..36].copy_from_slice(&info.bits.to_le_bytes());
    head[36..40].copy_from_slice(b"data");
    head[40..44].copy_from_slice(&(data_size as u32).to_le_bytes());
    out.write_all(&head).map_err(|e| e.to_string())?;
    let copied = std::io::copy(
        &mut std::io::Read::by_ref(&mut input).take(data_size),
        &mut out,
    )
    .map_err(|e| e.to_string())?;
    if copied != data_size {
        return Err("short read while cutting the WAV".into());
    }
    Ok(())
}

pub fn trim_secs(v: f64) -> String {
    format!("{v:.3}")
}

fn content_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        _ => "application/octet-stream",
    }
}

/// Serves a file, honouring a single `Range: bytes=start-end` request so the
/// browser can seek inside long songs.
pub fn serve_file_range(path: &Path, headers: &HeaderMap, content_type: Option<&str>) -> Response {
    let Ok(bytes) = std::fs::read(path) else {
        return json_err(StatusCode::NOT_FOUND, "file not found");
    };
    let len = bytes.len() as u64;
    let ctype = content_type.unwrap_or_else(|| content_type_for(path));
    let mut out = HeaderMap::new();
    out.insert(header::CONTENT_TYPE, ctype.parse().unwrap());
    out.insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
    out.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());

    let range = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    if let Some(range) = range.and_then(|r| parse_byte_range(r, len)) {
        let (start, end) = range;
        let slice = bytes[start as usize..=end as usize].to_vec();
        out.insert(
            header::CONTENT_RANGE,
            format!("bytes {start}-{end}/{len}").parse().unwrap(),
        );
        out.insert(
            header::CONTENT_LENGTH,
            format!("{}", end - start + 1).parse().unwrap(),
        );
        return (StatusCode::PARTIAL_CONTENT, out, Body::from(slice)).into_response();
    }
    if range.is_some() {
        out.insert(
            header::CONTENT_RANGE,
            format!("bytes */{len}").parse().unwrap(),
        );
        return (StatusCode::RANGE_NOT_SATISFIABLE, out, Body::empty()).into_response();
    }
    out.insert(header::CONTENT_LENGTH, len.to_string().parse().unwrap());
    (StatusCode::OK, out, Body::from(bytes)).into_response()
}

fn parse_byte_range(raw: &str, len: u64) -> Option<(u64, u64)> {
    let spec = raw.trim().strip_prefix("bytes=")?;
    let (start_raw, end_raw) = spec.split_once('-')?;
    if start_raw.is_empty() {
        // suffix range: last N bytes
        let n: u64 = end_raw.trim().parse().ok()?;
        if n == 0 || len == 0 {
            return None;
        }
        return Some((len.saturating_sub(n), len - 1));
    }
    let start: u64 = start_raw.trim().parse().ok()?;
    if start >= len {
        return None;
    }
    let end = if end_raw.trim().is_empty() {
        len - 1
    } else {
        end_raw.trim().parse::<u64>().ok()?.min(len - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

/// GET /api/jobs/{id}/export/{kind}: a song in wav/flac/mp3, cut to ?range=start-end.
pub async fn handle_export(
    State(state): State<Arc<AppState>>,
    AxumPath((id, kind_name)): AxumPath<(String, String)>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let Some(kind) = export_kind(&kind_name) else {
        return json_err(
            StatusCode::NOT_FOUND,
            &format!("unknown export format {kind_name}"),
        );
    };
    let Some(src) = state.mgr.song_path(&id) else {
        return json_err(StatusCode::NOT_FOUND, "audio not ready");
    };
    let Ok(info) = read_wav_header(&src) else {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, "cannot read audio");
    };
    let duration = info.frames as f64 / f64::from(info.sample_rate);
    let raw_range = query.get("range").cloned().unwrap_or_default();
    let (start, end, cut) = parse_range(&raw_range, duration);
    if !raw_range.is_empty() && !cut {
        return json_err(
            StatusCode::BAD_REQUEST,
            "invalid range; expected start-end in seconds",
        );
    }
    let base = src
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "song.wav".into());
    let stem = base.strip_suffix(".wav").unwrap_or(&base).to_string();
    let name = if cut {
        format!("{}_{}-{}", stem, trim_secs(start), trim_secs(end))
    } else {
        stem
    };

    if kind.ffmpeg_args.is_none() && !cut {
        return serve_file_range(&src, &HeaderMap::new(), Some(kind.content_type));
    }
    if kind.ffmpeg_args.is_none() {
        let tmp = std::env::temp_dir().join(format!("kbs-export-{}.wav", std::process::id()));
        if let Err(err) = write_wav_range(&src, &tmp, start, end) {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("range export failed: {err}"),
            );
        }
        let resp = serve_file_range(&tmp, &HeaderMap::new(), Some("audio/wav"));
        let _ = std::fs::remove_file(&tmp);
        return resp;
    }

    let ffmpeg = match which_ffmpeg() {
        Some(p) => p,
        None => {
            return json_err(
                StatusCode::NOT_IMPLEMENTED,
                "ffmpeg is not installed; only wav export is available",
            )
        }
    };
    let mut cmd = TokioCommand::new(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        &trim_secs(start),
        "-t",
        &trim_secs(end - start),
        "-i",
        &src.to_string_lossy(),
        "-vn",
    ]);
    if let Some(args) = kind.ffmpeg_args {
        cmd.args(args);
    }
    let format = if kind.name == "flac" { "flac" } else { "mp3" };
    cmd.args(["-f", format, "pipe:1"]);
    cmd.stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let out = cmd.output().await;
    match out {
        Ok(out) if out.status.success() => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, kind.content_type.parse().unwrap());
            headers.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
            headers.insert(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{}.{}\"", name, kind.name)
                    .parse()
                    .unwrap(),
            );
            (StatusCode::OK, headers, Body::from(out.stdout)).into_response()
        }
        Ok(out) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!(
                "ffmpeg failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        ),
        Err(err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("ffmpeg failed: {err}"),
        ),
    }
}

fn which_ffmpeg() -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// GET /api/jobs/{id}/audio: the mastered WAV with range support for seeking.
pub async fn handle_audio(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    match state.mgr.song_path(&id) {
        Some(path) => serve_file_range(&path, &headers, Some("audio/wav")),
        None => json_err(StatusCode::NOT_FOUND, "audio not ready"),
    }
}
