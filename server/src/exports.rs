//! Song exports (wav/flac/mp3, optional A/B range cut) and ranged file
//! serving. Port of the previous Go `exports.go`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::{Body, Bytes};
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

fn provisional_wav_header(data_bytes: u64) -> [u8; 44] {
    let data_size = data_bytes.min(u32::MAX as u64) as u32;
    let mut head = [0u8; 44];
    head[0..4].copy_from_slice(b"RIFF");
    head[4..8].copy_from_slice(&(36u32.saturating_add(data_size)).to_le_bytes());
    head[8..12].copy_from_slice(b"WAVE");
    head[12..16].copy_from_slice(b"fmt ");
    head[16..20].copy_from_slice(&16u32.to_le_bytes());
    head[20..22].copy_from_slice(&3u16.to_le_bytes()); // IEEE float
    head[22..24].copy_from_slice(&2u16.to_le_bytes());
    head[24..28].copy_from_slice(&48_000u32.to_le_bytes());
    head[28..32].copy_from_slice(&(48_000u32 * 8).to_le_bytes());
    head[32..34].copy_from_slice(&8u16.to_le_bytes());
    head[34..36].copy_from_slice(&32u16.to_le_bytes());
    head[36..40].copy_from_slice(b"data");
    head[40..44].copy_from_slice(&data_size.to_le_bytes());
    head
}

/// Streams a provisional WAV over the committed prefix of a float32 stereo stream.
async fn serve_provisional_wav(
    path: PathBuf,
    committed_samples: u64,
    headers: &HeaderMap,
) -> Response {
    let data_len = committed_samples.saturating_mul(8);
    let header = provisional_wav_header(data_len);
    let total = 44u64 + data_len;
    let mut out = HeaderMap::new();
    out.insert(header::CONTENT_TYPE, "audio/wav".parse().unwrap());
    out.insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
    out.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    let range_hdr = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let (start, end, status) = if let Some(raw) = range_hdr {
        match parse_byte_range(&raw, total) {
            Some((s, e)) => {
                out.insert(
                    header::CONTENT_RANGE,
                    format!("bytes {s}-{e}/{total}").parse().unwrap(),
                );
                (s, e, StatusCode::PARTIAL_CONTENT)
            }
            None => {
                out.insert(
                    header::CONTENT_RANGE,
                    format!("bytes */{total}").parse().unwrap(),
                );
                return (StatusCode::RANGE_NOT_SATISFIABLE, out, Body::empty()).into_response();
            }
        }
    } else {
        (0, total - 1, StatusCode::OK)
    };
    let content_len = end - start + 1;
    out.insert(
        header::CONTENT_LENGTH,
        content_len.to_string().parse().unwrap(),
    );
    let h_start = start.min(44) as usize;
    let h_end = (end + 1).min(44) as usize;
    let header_chunk: Vec<u8> = if h_end > h_start {
        header[h_start..h_end].to_vec()
    } else {
        Vec::new()
    };
    let data_start = if end >= 44 {
        start.saturating_sub(44)
    } else {
        0
    };
    let data_end_exclusive = if end >= 44 {
        (end - 43).min(data_len)
    } else {
        0
    };
    let remaining = data_end_exclusive.saturating_sub(data_start);
    let mut file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(err) => {
            return json_err(
                StatusCode::NOT_FOUND,
                &format!("committed stream unavailable: {err}"),
            )
        }
    };
    if data_start > 0 && remaining > 0 {
        use tokio::io::AsyncSeekExt;
        if let Err(err) = file.seek(std::io::SeekFrom::Start(data_start)).await {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("stream seek failed: {err}"),
            );
        }
    }
    struct StreamState {
        file: Option<tokio::fs::File>,
        header: Vec<u8>,
        header_pos: usize,
        remaining: u64,
    }
    let initial = StreamState {
        file: if remaining > 0 { Some(file) } else { None },
        header: header_chunk,
        header_pos: 0,
        remaining,
    };
    let body_stream = futures_util::stream::unfold(initial, |mut st| async move {
        if st.header_pos < st.header.len() {
            let chunk = Bytes::copy_from_slice(&st.header[st.header_pos..]);
            st.header_pos = st.header.len();
            return Some((Ok::<Bytes, std::io::Error>(chunk), st));
        }
        if st.remaining > 0 {
            if let Some(file) = st.file.as_mut() {
                use tokio::io::AsyncReadExt;
                let want = st.remaining.min(256 * 1024) as usize;
                let mut buf = vec![0u8; want];
                match file.read(&mut buf).await {
                    Ok(0) => return None,
                    Ok(n) => {
                        st.remaining = st.remaining.saturating_sub(n as u64);
                        buf.truncate(n);
                        return Some((Ok(Bytes::from(buf)), st));
                    }
                    Err(err) => return Some((Err(err), st)),
                }
            }
        }
        None
    });
    (status, out, Body::from_stream(body_stream)).into_response()
}

/// GET /api/jobs/{id}/audio: the mastered WAV with range support for seeking,
/// or the provisional WAV of committed audio while a streamed job is running.
pub async fn handle_audio(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    if let Some(path) = state.mgr.song_path(&id) {
        return serve_file_range(&path, &headers, Some("audio/wav"));
    }
    let stream = state.mgr.stream_path(&id);
    let (committed, job_state) = state.mgr.job_committed_samples(&id);
    if job_state.is_empty() {
        return json_err(StatusCode::NOT_FOUND, "job not found");
    }
    if committed <= 0 || !stream.is_file() {
        return json_err(StatusCode::NOT_FOUND, "audio not ready");
    }
    serve_provisional_wav(stream, committed as u64, &headers).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::parse_wav_chunks;

    #[test]
    fn provisional_header_is_valid_float_wav() {
        let header = provisional_wav_header(48_000 * 8);
        let mut bytes = header.to_vec();
        bytes.extend(std::iter::repeat(0u8).take(48_000 * 8));
        let info = parse_wav_chunks(&mut &bytes[..]).expect("header parses");
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bits, 32);
        assert_eq!(info.frames, 48_000);
        assert_eq!(info.data_size, 48_000 * 8);
    }

    #[tokio::test]
    async fn provisional_stream_response_chunks_and_ranges() {
        let dir = std::env::temp_dir().join(format!("kb-prov-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stream.f32");
        let samples = 48_000u64;
        let mut raw = vec![0u8; (samples * 8) as usize];
        for (i, chunk) in raw.chunks_mut(4).enumerate().take(64) {
            let v = ((i as f32) / 64.0).to_le_bytes();
            chunk.copy_from_slice(&v);
        }
        std::fs::write(&path, &raw).unwrap();
        let total = 44 + samples * 8;
        let resp = serve_provisional_wav(path.clone(), samples, &HeaderMap::new()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(header::CONTENT_LENGTH)
                .unwrap()
                .to_str()
                .unwrap(),
            total.to_string()
        );
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.len() as u64, total);
        let mut reader = &body[..];
        let info = crate::media::parse_wav_chunks(&mut reader).unwrap();
        assert_eq!(info.frames, samples);

        let mut range = HeaderMap::new();
        range.insert(header::RANGE, "bytes=100-163".parse().unwrap());
        let resp = serve_provisional_wav(path.clone(), samples, &range).await;
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            resp.headers()
                .get(header::CONTENT_RANGE)
                .unwrap()
                .to_str()
                .unwrap(),
            format!("bytes 100-163/{total}")
        );
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.len(), 64);
        assert_eq!(&body[..], &raw[56..120]);

        let mut past = HeaderMap::new();
        past.insert(header::RANGE, format!("bytes={total}-").parse().unwrap());
        let resp = serve_provisional_wav(path.clone(), samples, &past).await;
        assert_eq!(resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn provisional_ranges_clamp_to_committed_total() {
        let total = 44u64 + 8000;
        assert_eq!(parse_byte_range("bytes=0-99", total), Some((0, 99)));
        assert_eq!(
            parse_byte_range("bytes=100-", total),
            Some((100, total - 1))
        );
        assert_eq!(
            parse_byte_range("bytes=0-999999", total),
            Some((0, total - 1))
        );
        assert_eq!(parse_byte_range(&format!("bytes={total}-"), total), None);
        assert_eq!(parse_byte_range("bytes=9999-10000", total), None);
        assert_eq!(parse_byte_range("bytes=100-50", total), None);
    }
}
