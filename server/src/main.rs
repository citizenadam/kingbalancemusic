//! King Balance Studio server: axum HTTP API, job supervision and static UI.
//! Port of the previous Go `main.go`.

mod embed;
mod exports;
mod manager;
mod media;
mod types;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::process::Command as TokioCommand;

use manager::Manager;
use types::*;

pub struct AppState {
    pub mgr: Arc<Manager>,
    gpu: Arc<Mutex<GPUStatus>>,
    python: PathBuf,
    probe: PathBuf,
    model_dir: PathBuf,
}

pub fn json_err(status: StatusCode, msg: &str) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: msg.to_string(),
        }),
    )
        .into_response()
}

fn json_ok<T: Serialize>(value: T) -> Response {
    Json(value).into_response()
}

fn decode_body<T: DeserializeOwned>(body: &Bytes) -> Result<T, Response> {
    serde_json::from_slice(body)
        .map_err(|e| json_err(StatusCode::BAD_REQUEST, &format!("invalid JSON body: {e}")))
}

// ---------- GPU sampling ----------

async fn sample_gpu(gpu: &Arc<Mutex<GPUStatus>>) {
    let fut = TokioCommand::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let parsed = match tokio::time::timeout(Duration::from_secs(2), fut).await {
        Ok(Ok(out)) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let line = text.lines().next().unwrap_or("").trim().to_string();
            let parts: Vec<String> = line.split(',').map(|p| p.trim().to_string()).collect();
            if parts.len() < 4 {
                None
            } else {
                Some(GPUStatus {
                    ok: true,
                    name: parts[0].clone(),
                    util_pct: parts[1].parse().unwrap_or(0),
                    mem_used_mb: parts[2].parse().unwrap_or(0),
                    mem_total_mb: parts[3].parse().unwrap_or(0),
                })
            }
        }
        _ => None,
    };
    let mut guard = gpu.lock().unwrap();
    match parsed {
        Some(v) => *guard = v,
        None => guard.ok = false,
    }
}

// ---------- Probe ----------

#[derive(Default, Deserialize)]
struct ProbeOutput {
    #[serde(default)]
    causal_conv1d: bool,
    #[serde(default)]
    flash_attn: bool,
    #[serde(default)]
    triton: bool,
    #[serde(default)]
    default_shift: f64,
    #[serde(default)]
    default_cfg_scale: f64,
    #[serde(default)]
    supported_samplers: Vec<String>,
    #[serde(default)]
    guidance_supported: bool,
    #[serde(default)]
    negative_caption_supported: bool,
    #[serde(default)]
    reference_audio_supported: bool,
    #[serde(default)]
    diagnostics: Vec<BackendWarning>,
}

fn default_caps() -> RuntimeCaps {
    RuntimeCaps {
        supported_samplers: vec!["euler".into(), "ab3".into(), "midpoint".into()],
        default_shift: 1.0,
        default_cfg_scale: 1.0,
        ..Default::default()
    }
}

fn warning(id: &str, title: &str, detail: String) -> BackendWarning {
    BackendWarning {
        id: id.into(),
        level: "warning".into(),
        title: title.into(),
        detail,
    }
}

/// Runs py/probe.py, which reports capabilities without importing torch.
async fn runtime_from_probe(state: &AppState) -> (RuntimeCaps, Vec<BackendWarning>) {
    let caps = default_caps();
    if !state.probe.exists() {
        return (
            caps,
            vec![warning(
                "probe:missing",
                "Runtime probe missing",
                "py/probe.py was not found next to the server, so backend fallbacks cannot be reported.".into(),
            )],
        );
    }
    if !state.python.exists() {
        return (
            caps,
            vec![warning(
                "probe:python",
                "Python interpreter missing",
                format!(
                    "The configured interpreter {} does not exist; generation cannot start.",
                    state.python.display()
                ),
            )],
        );
    }
    let fut = TokioCommand::new(&state.python)
        .arg(&state.probe)
        .arg(&state.model_dir)
        .output();
    let out = match tokio::time::timeout(Duration::from_secs(20), fut).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => {
            return (
                caps,
                vec![warning(
                    "probe:failed",
                    "Runtime probe failed",
                    format!("py/probe.py exited with an error: {err}"),
                )],
            )
        }
        Err(_) => {
            return (
                caps,
                vec![warning(
                    "probe:failed",
                    "Runtime probe failed",
                    "py/probe.py timed out after 20s".into(),
                )],
            )
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = stderr.trim().lines().rev().take(3).collect();
        let detail = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
        return (
            caps,
            vec![warning(
                "probe:failed",
                "Runtime probe failed",
                format!("py/probe.py exited with an error ({detail})"),
            )],
        );
    }
    let parsed: ProbeOutput = match serde_json::from_slice(&out.stdout) {
        Ok(p) => p,
        Err(err) => {
            return (
                caps,
                vec![warning(
                    "probe:parse",
                    "Runtime probe output unreadable",
                    err.to_string(),
                )],
            )
        }
    };
    let caps = RuntimeCaps {
        causal_conv1d: parsed.causal_conv1d,
        flash_attn: parsed.flash_attn,
        triton: parsed.triton,
        default_shift: parsed.default_shift,
        default_cfg_scale: parsed.default_cfg_scale,
        supported_samplers: parsed.supported_samplers,
        guidance_supported: parsed.guidance_supported,
        negative_caption_supported: parsed.negative_caption_supported,
        reference_audio_supported: parsed.reference_audio_supported,
    };
    (caps, parsed.diagnostics)
}

// ---------- Handlers ----------

async fn handle_status(State(state): State<Arc<AppState>>) -> Response {
    let (busy, active_id, queue_depth) = state.mgr.state_snapshot();
    let python_ok = state.python.is_file();
    let (caps, warnings) = runtime_from_probe(&state).await;
    let gpu = state.gpu.lock().unwrap().clone();
    json_ok(Status {
        model_ready: state.mgr.model_ready(&state.model_dir),
        model_dir: state.model_dir.to_string_lossy().into_owned(),
        python_path: state.python.to_string_lossy().into_owned(),
        python_ok,
        gpu,
        busy,
        active_job_id: active_id,
        queue_depth: queue_depth as i32,
        concurrency: 1,
        gpu_paused: state.mgr.gpu_paused(),
        models: state.mgr.models(),
        default_model: state.mgr.default_model_id(),
        defaults: state.mgr.defaults(),
        warnings,
        runtime: caps,
        experimental_score_edit: state.mgr.experimental_score_edit,
    })
}

async fn handle_diagnostics(State(state): State<Arc<AppState>>) -> Response {
    let (caps, warnings) = runtime_from_probe(&state).await;
    #[derive(Serialize)]
    struct DiagnosticsBody {
        runtime: RuntimeCaps,
        warnings: Vec<BackendWarning>,
    }
    json_ok(DiagnosticsBody {
        runtime: caps,
        warnings,
    })
}

async fn handle_queue(State(state): State<Arc<AppState>>) -> Response {
    json_ok(state.mgr.queue())
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GpuBody {
    paused: bool,
    cancel_active: bool,
}

async fn handle_gpu(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: GpuBody = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if !req.paused {
        state.mgr.resume_gpu();
        return json_ok(json!({"paused": false}));
    }
    match state.mgr.pause_gpu(req.cancel_active) {
        Ok(active_id) => json_ok(json!({"paused": true, "activeJobId": active_id})),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_jobs_list(State(state): State<Arc<AppState>>) -> Response {
    json_ok(JobsResponse {
        jobs: state.mgr.list_jobs(),
    })
}

async fn handle_jobs_create(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: GenerateRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.create_job(req) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_job(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.get_job(&id) {
        Some(detail) => json_ok(detail),
        None => json_err(StatusCode::NOT_FOUND, "job not found"),
    }
}

async fn handle_delete_job(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.delete_job(&id) {
        Ok(freed_bytes) => json_ok(json!({"deleted": id, "freedBytes": freed_bytes})),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_retake(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: RetakeRequest = if body.is_empty() {
        RetakeRequest::default()
    } else {
        match decode_body(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    match state.mgr.retake_job(&id, req) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_replace_segment(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: ReplaceSegmentRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.replace_segment(&id, req) {
        Ok(job) => json_ok(job),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_undo_edit(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.undo_edit(&id) {
        Ok(job) => json_ok(job),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_clean_checkpoint(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.clean_checkpoint(&id) {
        Ok(freed_bytes) => json_ok(json!({"freedBytes": freed_bytes})),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_clean_all_checkpoints(State(state): State<Arc<AppState>>) -> Response {
    match state.mgr.clean_all_checkpoints() {
        Ok((count, freed_bytes)) => json_ok(BulkCleanResponse { count, freed_bytes }),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_disk(State(state): State<Arc<AppState>>) -> Response {
    let mgr = Arc::clone(&state.mgr);
    match tokio::task::spawn_blocking(move || mgr.disk_usage()).await {
        Ok(usage) => json_ok(usage),
        Err(err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("disk usage failed: {err}"),
        ),
    }
}

async fn handle_cancel(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: CancelRequest = if body.is_empty() {
        CancelRequest::default()
    } else {
        match decode_body(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    if let Err(err) = state
        .mgr
        .cancel_job_mode(&id, &req.mode, req.save_at_samples)
    {
        return json_err(StatusCode::BAD_REQUEST, &err);
    }
    match state.mgr.get_job(&id) {
        Some(detail) => json_ok(detail),
        None => json_ok(json!({"ok": true})),
    }
}

async fn handle_save_point(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.save_point(&id) {
        Ok((samples, committed_seconds)) => json_ok(SavePointResponse {
            samples: samples as i64,
            committed_seconds,
        }),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_rerender(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: RerenderRequest = if body.is_empty() {
        RerenderRequest::default()
    } else {
        match decode_body(&body) {
            Ok(v) => v,
            Err(resp) => return resp,
        }
    };
    match state.mgr.rerender_job(&id, req) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_waveform(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let mut buckets = 600usize;
    if let Some(raw) = query.get("buckets") {
        match raw.parse::<usize>() {
            Ok(v) => buckets = v,
            Err(_) => return json_err(StatusCode::BAD_REQUEST, "buckets must be an integer"),
        }
    }
    let wav = state.mgr.song_path(&id);
    if let Some(path) = wav {
        return match tokio::task::spawn_blocking(move || media::waveform_from_wav(&path, buckets))
            .await
        {
            Ok(Ok(wf)) => json_ok(wf),
            Ok(Err(err)) => json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("waveform failed: {err}"),
            ),
            Err(err) => json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("waveform failed: {err}"),
            ),
        };
    }
    let stream = state.mgr.stream_path(&id);
    let has_job = state.mgr.job_state(&id).is_some();
    if !has_job || !stream.is_file() {
        return json_err(StatusCode::NOT_FOUND, "audio not ready");
    }
    match tokio::task::spawn_blocking(move || media::waveform_from_f32(&stream, buckets, None))
        .await
    {
        Ok(Ok(wf)) => json_ok(wf),
        Ok(Err(err)) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("waveform failed: {err}"),
        ),
        Err(err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("waveform failed: {err}"),
        ),
    }
}

async fn handle_markers(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (path, provisional) = if let Some(path) = state.mgr.song_path(&id) {
        (path, false)
    } else {
        let stream = state.mgr.stream_path(&id);
        if state.mgr.job_state(&id).is_some() && stream.is_file() {
            (stream, true)
        } else {
            return json_err(StatusCode::NOT_FOUND, "audio not ready");
        }
    };
    match tokio::task::spawn_blocking(move || {
        if provisional {
            media::clip_markers_from_f32(&path)
        } else {
            media::clip_markers(&path)
        }
    })
    .await
    {
        Ok(Ok(marks)) => json_ok(marks),
        Ok(Err(err)) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("marker scan failed: {err}"),
        ),
        Err(err) => json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("marker scan failed: {err}"),
        ),
    }
}

async fn handle_log(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let Some(path) = state.mgr.log_path_for(&id) else {
        return json_err(StatusCode::NOT_FOUND, "job not found");
    };
    match std::fs::read(&path) {
        Ok(raw) => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], raw).into_response(),
        Err(_) => json_err(StatusCode::NOT_FOUND, "log not found"),
    }
}

async fn handle_plan_create(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: PlanRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.plan_job(req) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_plan_get(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.plan_result(&id) {
        Some(plan) => json_ok(plan),
        None => json_err(StatusCode::NOT_FOUND, "job has no plan"),
    }
}

async fn handle_plan_render(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: RenderPlanRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.render_plan_job(req) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_presets_get(State(state): State<Arc<AppState>>) -> Response {
    json_ok(PresetsResponse {
        presets: state.mgr.list_presets(),
    })
}

async fn handle_presets_post(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: PresetRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.save_preset(req) {
        Ok(list) => json_ok(PresetsResponse { presets: list }),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_rename(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let req: RenameRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.rename_job(&id, &req.title) {
        Ok(detail) => json_ok(detail),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_bulk_delete(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: BulkDeleteRequest = match decode_body(&body) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state.mgr.bulk_delete(&req.states) {
        Ok((deleted, failed)) => json_ok(BulkDeleteResponse { deleted, failed }),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_model_download(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.start_download(&id) {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"model": id, "state": manager::DOWNLOAD_RUNNING})),
        )
            .into_response(),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

async fn handle_model_download_cancel(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.mgr.cancel_download(&id) {
        Ok(()) => json_ok(json!({"model": id, "state": manager::DOWNLOAD_CANCELLED})),
        Err(err) => json_err(StatusCode::BAD_REQUEST, &err),
    }
}

// ---------- Startup ----------

struct Flags {
    addr: String,
    models: String,
    runs: String,
    python: String,
    devices: String,
    experimental_score_edit: bool,
}

impl Default for Flags {
    fn default() -> Self {
        Self {
            addr: "127.0.0.1:8434".into(),
            models: "./models/king-balance-preview,./models/king-diverse-preview".into(),
            runs: "./runs".into(),
            python: "./.venv/bin/python".into(),
            devices: "cuda:0".into(),
            experimental_score_edit: false,
        }
    }
}

fn parse_flags() -> Flags {
    let mut flags = Flags::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = match args[i].split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (args[i].clone(), None),
        };
        if matches!(
            name.as_str(),
            "-experimental-score-edit" | "--experimental-score-edit"
        ) {
            flags.experimental_score_edit = true;
            i += 1;
            continue;
        }
        let mut value = inline;
        if value.is_none() && i + 1 < args.len() {
            value = Some(args[i + 1].clone());
            i += 1;
        }
        match name.as_str() {
            "-addr" | "--addr" => flags.addr = value.unwrap_or(flags.addr),
            "-models" | "--models" => flags.models = value.unwrap_or(flags.models),
            "-runs" | "--runs" => flags.runs = value.unwrap_or(flags.runs),
            "-python" | "--python" => flags.python = value.unwrap_or(flags.python),
            "-devices" | "--devices" => flags.devices = value.unwrap_or(flags.devices),
            "-h" | "--help" => {
                println!(
                    "Usage: kingbalance-server [-addr 127.0.0.1:8434] [-models dir1,dir2] [-runs ./runs] [-python ./.venv/bin/python] [-devices cuda:0] [-experimental-score-edit]"
                );
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }
    flags
}

fn absolute(cwd: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    // Lexically normalize (like Go's filepath.Abs) so "./models/x" becomes "/abs/models/x".
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

async fn listen_open(addr: &str) -> std::io::Result<(tokio::net::TcpListener, String)> {
    let (host, port_str) = addr.rsplit_once(':').unwrap_or(("127.0.0.1", addr));
    let port: u16 = port_str
        .parse()
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid port"))?;
    let mut last_err = None;
    for p in port..port.saturating_add(50) {
        let candidate = format!("{host}:{p}");
        match tokio::net::TcpListener::bind(&candidate).await {
            Ok(ln) => {
                if p != port {
                    println!("port {port} is taken, using {p} instead");
                }
                return Ok((ln, candidate));
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("no open port")))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() {
    let flags = parse_flags();
    let cwd = std::env::current_dir().unwrap_or_default();

    let mut model_dirs = Vec::new();
    for part in flags.models.split(',') {
        let part = part.trim();
        if !part.is_empty() {
            model_dirs.push(absolute(&cwd, part));
        }
    }
    if model_dirs.is_empty() {
        eprintln!("at least one model directory is required");
        std::process::exit(1);
    }
    let runs_dir = absolute(&cwd, &flags.runs);
    let python = absolute(&cwd, &flags.python);

    let mgr = Arc::new(Manager::new(
        runs_dir,
        model_dirs.clone(),
        python.clone(),
        flags.devices.clone(),
        cwd.clone(),
        flags.experimental_score_edit,
    ));
    if let Err(err) = mgr.start() {
        eprintln!("manager start: {err}");
        std::process::exit(1);
    }

    let gpu = Arc::new(Mutex::new(GPUStatus::default()));
    sample_gpu(&gpu).await;
    {
        let gpu = Arc::clone(&gpu);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(2));
            loop {
                ticker.tick().await;
                sample_gpu(&gpu).await;
            }
        });
    }

    let state = Arc::new(AppState {
        mgr,
        gpu,
        python,
        probe: cwd.join("py").join("probe.py"),
        model_dir: model_dirs[0].clone(),
    });

    let app = Router::new()
        .route("/api/status", get(handle_status))
        .route("/api/diagnostics", get(handle_diagnostics))
        .route("/api/queue", get(handle_queue))
        .route("/api/gpu", post(handle_gpu))
        .route("/api/jobs", get(handle_jobs_list).post(handle_jobs_create))
        .route("/api/jobs/{id}", get(handle_job).delete(handle_delete_job))
        .route("/api/jobs/{id}/cancel", post(handle_cancel))
        .route("/api/jobs/{id}/save-point", post(handle_save_point))
        .route("/api/jobs/{id}/rerender", post(handle_rerender))
        .route("/api/jobs/{id}/retake", post(handle_retake))
        .route(
            "/api/jobs/{id}/replace-segment",
            post(handle_replace_segment),
        )
        .route("/api/jobs/{id}/undo-edit", post(handle_undo_edit))
        .route("/api/jobs/{id}/checkpoint", delete(handle_clean_checkpoint))
        .route("/api/checkpoints/clean", post(handle_clean_all_checkpoints))
        .route("/api/disk", get(handle_disk))
        .route("/api/jobs/{id}/audio", get(exports::handle_audio))
        .route("/api/jobs/{id}/waveform", get(handle_waveform))
        .route("/api/jobs/{id}/markers", get(handle_markers))
        .route("/api/jobs/{id}/log", get(handle_log))
        .route("/api/jobs/{id}/plan", get(handle_plan_get))
        .route("/api/jobs/{id}/export/{kind}", get(exports::handle_export))
        .route("/api/jobs/{id}/title", post(handle_rename))
        .route("/api/bulk-delete", post(handle_bulk_delete))
        .route("/api/plan", post(handle_plan_create))
        .route("/api/plan/render", post(handle_plan_render))
        .route(
            "/api/presets",
            get(handle_presets_get).post(handle_presets_post),
        )
        .route("/api/models/{id}/download", post(handle_model_download))
        .route(
            "/api/models/{id}/download/cancel",
            post(handle_model_download_cancel),
        )
        .fallback(embed::static_handler)
        .with_state(Arc::clone(&state));

    let (listener, listen_addr) = match listen_open(&flags.addr).await {
        Ok(v) => v,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    };
    println!("king-balance studio listening on http://{listen_addr}");
    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
