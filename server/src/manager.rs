//! Job manager: queue, subprocess supervision, provenance persistence,
//! presets and model downloads. Port of the previous Go `jobs.go`/`models.go`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::{DateTime, SecondsFormat, Utc};
use regex::Regex;
use serde::Deserialize;
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader as TokioBufReader};
use tokio::process::Command as TokioCommand;
use tokio::sync::Notify;

use crate::types::*;

pub const STATE_QUEUED: &str = "queued";
pub const STATE_RUNNING: &str = "running";
pub const STATE_COMPLETE: &str = "complete";
pub const STATE_ERROR: &str = "error";
pub const STATE_CANCELLED: &str = "cancelled";

pub const STAGE_QUEUED: &str = "queued";
pub const STAGE_LOADING: &str = "loading";
pub const STAGE_SAMPLING: &str = "sampling";
pub const STAGE_RENDERING: &str = "rendering";
pub const STAGE_DONE: &str = "done";

pub const PLAN_ACTION_RENDER: &str = "render";

pub const DOWNLOAD_IDLE: &str = "idle";
pub const DOWNLOAD_RUNNING: &str = "downloading";
pub const DOWNLOAD_DONE: &str = "done";
pub const DOWNLOAD_ERROR: &str = "error";
pub const DOWNLOAD_CANCELLED: &str = "cancelled";

const DOWNLOAD_DISK_MARGIN: u64 = 1 << 30; // keep 1 GiB free beyond the expected size

/// One model directory name mapped to its Hugging Face source.
pub struct ModelSource {
    pub repo: &'static str,
    pub size_gb: f64,
}

pub fn model_source(id: &str) -> Option<ModelSource> {
    match id {
        "king-balance-preview" => Some(ModelSource {
            repo: "longyu1315/king-balance-preview",
            size_gb: 15.0,
        }),
        "king-diverse-preview" => Some(ModelSource {
            repo: "longyu1315/king-diverse-preview",
            size_gb: 15.0,
        }),
        _ => None,
    }
}

#[derive(Default)]
pub struct DownloadSlot {
    pub state: String,
    pub message: String,
    pub pid: Option<i32>,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Default)]
pub struct ActiveRun {
    pub job_id: String,
    pub pid: Option<i32>,
    pub cancel_requested: bool,
    pub cancel_discard: bool,
    pub cancel_save_at: Option<u64>,
    pub last_lines: Vec<String>,
}

#[derive(Default)]
pub struct State {
    pub jobs: HashMap<String, Job>,
    pub queue: VecDeque<String>,
    pub active: Option<ActiveRun>,
    pub gpu_paused: bool,
    pub downloads: HashMap<String, DownloadSlot>,
}

pub struct Manager {
    pub state: Mutex<State>,
    wake: Notify,
    pub runs_dir: PathBuf,
    pub preset_path: PathBuf,
    pub model_dirs: Vec<PathBuf>,
    pub default_model: PathBuf,
    pub python: PathBuf,
    pub devices: String,
    pub script: PathBuf,
    pub cwd: PathBuf,
    pub experimental_score_edit: bool,
    disk_cache: Mutex<Option<(Instant, DiskUsage)>>,
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)
}

pub fn new_job_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!(
        "{}-{:04x}",
        Utc::now().format("%Y%m%d-%H%M%S"),
        (nanos >> 8) & 0xffff
    )
}

pub fn file_exists(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(st) => st.is_file() && st.len() > 0,
        Err(_) => false,
    }
}

pub fn dir_size(dir: &Path) -> i64 {
    let mut total = 0i64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                if let Ok(md) = entry.metadata() {
                    total += md.len() as i64;
                }
            }
        }
    }
    total
}

pub fn human_gb(n: i64) -> String {
    format!("{:.1} GB", n as f64 / f64::from(1u32 << 30))
}

pub fn default_sampling() -> BTreeMap<String, LMRecipe> {
    let mut m = BTreeMap::new();
    m.insert(
        "plan".into(),
        LMRecipe {
            temperature: 1.0,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.0,
            window: 0,
        },
    );
    m.insert(
        "abc".into(),
        LMRecipe {
            temperature: 0.7,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.005,
            window: 100,
        },
    );
    m.insert(
        "music".into(),
        LMRecipe {
            temperature: 1.0,
            top_k: 100,
            top_p: 0.95,
            penalty: 1.2,
            window: 50,
        },
    );
    m
}

pub fn valid_sampler(s: &str) -> bool {
    matches!(s, "ab3" | "euler" | "midpoint")
}

fn valid_offload(s: &str) -> bool {
    matches!(s, "" | "auto" | "resident" | "low-vram")
}

fn valid_precision(s: &str) -> bool {
    matches!(s, "" | "auto" | "fp32" | "fp16")
}

fn valid_attention(s: &str) -> bool {
    matches!(s, "" | "auto" | "sdpa" | "flash-attn")
}

pub fn allowed_kernel_flag(name: &str) -> bool {
    matches!(name, "ACEMUSIC_COMPILE" | "ACEMUSIC_LOW_VRAM")
}

fn validate_kernel_flags(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(String::new());
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        let Some((name, value)) = part.split_once('=') else {
            return Err(format!(
                "unsupported kernel flag {part:?} (allowed: ACEMUSIC_COMPILE=0|1, ACEMUSIC_LOW_VRAM=0|1)"
            ));
        };
        if !allowed_kernel_flag(name) || (value != "0" && value != "1") {
            return Err(format!(
                "unsupported kernel flag {part:?} (allowed: ACEMUSIC_COMPILE=0|1, ACEMUSIC_LOW_VRAM=0|1)"
            ));
        }
        out.push(format!("{name}={value}"));
    }
    Ok(out.join(","))
}

fn validate_recipe(stage: &str, r: &Option<LMRecipe>) -> Result<(), String> {
    let Some(r) = r else { return Ok(()) };
    let check = |name: &str, v: f64, low: f64, high: f64| -> Result<(), String> {
        if v < low || v > high {
            return Err(format!(
                "sampling {stage}.{name} must be between {low} and {high}"
            ));
        }
        Ok(())
    };
    check("temperature", r.temperature, 0.05, 2.0)?;
    check("top_k", r.top_k as f64, 1.0, 1000.0)?;
    check("top_p", r.top_p, 0.01, 1.0)?;
    check("penalty", r.penalty, 1.0, 2.0)?;
    check("window", r.window as f64, 0.0, 100.0)
}

fn validate_sampling(s: &Option<SamplingRequest>) -> Result<(), String> {
    let Some(s) = s else { return Ok(()) };
    validate_recipe("plan", &s.plan)?;
    validate_recipe("abc", &s.abc)?;
    validate_recipe("music", &s.music)
}

pub fn validate_checkpoint_interval(raw: Option<f64>) -> Result<f64, String> {
    let v = raw.unwrap_or(5.0);
    if !v.is_finite() || v <= 0.0 || v > 3600.0 {
        return Err("checkpointIntervalSeconds must be a positive number up to 3600".into());
    }
    Ok(v)
}

pub fn validate_score_text(score: &str) -> Result<(), String> {
    let trimmed = score.trim();
    if trimmed.is_empty() {
        return Err("score is empty".into());
    }
    let Some(k_pos) = trimmed.find("K:") else {
        return Err("score needs a K: header and at least one complete bar".into());
    };
    let after_k = match trimmed[k_pos..].split_once('\n') {
        Some((_, rest)) => rest,
        None => "",
    };
    if after_k.trim().is_empty() {
        return Err("score needs a K: header and at least one complete bar".into());
    }
    let has_bar = after_k.contains('|') || after_k.contains(']') || after_k.contains(':');
    if !has_bar {
        return Err("score needs a K: header and at least one complete bar".into());
    }
    Ok(())
}

pub fn score_prefix_boundary(prefix: &str) -> bool {
    let t = prefix.trim_end();
    if t.ends_with('|') || t.ends_with(']') || t.ends_with(':') {
        return true;
    }
    match t.rsplit_once('\n') {
        Some((_, last)) => last.trim_start().starts_with("K:") && t.contains('\n'),
        None => t.starts_with("K:") && t.len() > 2,
    }
}

pub fn sampling_arg(s: &Option<SamplingRequest>) -> String {
    let Some(s) = s else { return String::new() };
    // The inference bridge expects the runtime's snake_case keys (top_k, top_p).
    fn recipe_json(r: &LMRecipe) -> serde_json::Value {
        json!({
            "temperature": r.temperature,
            "top_k": r.top_k,
            "top_p": r.top_p,
            "penalty": r.penalty,
            "window": r.window,
        })
    }
    let mut out = serde_json::Map::new();
    if let Some(r) = &s.plan {
        out.insert("plan".into(), recipe_json(r));
    }
    if let Some(r) = &s.abc {
        out.insert("abc".into(), recipe_json(r));
    }
    if let Some(r) = &s.music {
        out.insert("music".into(), recipe_json(r));
    }
    if out.is_empty() {
        return String::new();
    }
    serde_json::to_string(&out).unwrap_or_default()
}

/// Legacy job.json files used snake_case field names.
#[derive(Default, Deserialize)]
struct LegacyJob {
    #[serde(default)]
    caption: String,
    #[serde(default)]
    lyrics: String,
    #[serde(default)]
    seed: i64,
    #[serde(default)]
    dit_steps: i32,
    #[serde(default)]
    dit_sampler: String,
    #[serde(default)]
    use_plan: bool,
    #[serde(default)]
    use_abc: bool,
    #[serde(default)]
    max_duration: f64,
    #[serde(default)]
    music_temperature: Option<f64>,
    #[serde(default)]
    rerender_of: String,
    #[serde(default)]
    created_at: String,
    #[serde(default)]
    started_at: String,
    #[serde(default)]
    finished_at: String,
    #[serde(default)]
    error: String,
    #[serde(default)]
    duration_seconds: f64,
    #[serde(default)]
    music_tokens: i32,
    #[serde(default)]
    wav_gain: f64,
    #[serde(default)]
    lm_seconds: f64,
    #[serde(default)]
    dit_seconds: f64,
    #[serde(default)]
    total_seconds: f64,
    #[serde(default)]
    condition: Option<Condition>,
}

impl Job {
    fn merge_legacy(&mut self, old: LegacyJob) {
        self.caption = old.caption;
        self.lyrics = old.lyrics;
        self.seed = old.seed;
        self.dit_seed = old.seed;
        self.dit_steps = old.dit_steps;
        self.dit_sampler = old.dit_sampler;
        self.use_plan = old.use_plan;
        self.use_abc = old.use_abc;
        self.max_duration = old.max_duration;
        self.music_temperature = old.music_temperature;
        self.rerender_of = old.rerender_of;
        self.created_at = old.created_at;
        self.started_at = old.started_at;
        self.finished_at = old.finished_at;
        self.error = old.error;
        self.duration_seconds = old.duration_seconds;
        self.music_tokens = old.music_tokens;
        self.wav_gain = old.wav_gain;
        self.lm_seconds = old.lm_seconds;
        self.dit_seconds = old.dit_seconds;
        self.total_seconds = old.total_seconds;
        self.condition = old.condition;
    }
}

// ---------- Manifest and plan files written by the inference bridge ----------

#[derive(Default, Deserialize)]
struct ManifestItem {
    #[serde(default)]
    music_tokens: i32,
    #[serde(default)]
    duration_seconds: f64,
    #[serde(default)]
    wav_gain: f64,
    #[serde(default)]
    condition: Condition,
}

#[derive(Default, Deserialize)]
struct ManifestExecuted {
    #[serde(default)]
    model_path: String,
    #[serde(default)]
    lm_seed: i64,
    #[serde(default)]
    dit_seed: i64,
    #[serde(default)]
    sampler: String,
    #[serde(default)]
    steps: i32,
    #[serde(default)]
    max_duration_s: f64,
    #[serde(default)]
    actual_duration_s: f64,
    #[serde(default)]
    plan_source: String,
    #[serde(default)]
    tokens: i32,
    #[serde(default)]
    timings_ms: BTreeMap<String, f64>,
    #[serde(default)]
    gain: f64,
    #[serde(default)]
    lufs: Option<f64>,
    #[serde(default)]
    loudness_target_lufs: Option<f64>,
    #[serde(default)]
    gpu_mem_peak_mb: i32,
    #[serde(default)]
    warnings: Option<Vec<String>>,
    #[serde(default)]
    caption: String,
    #[serde(default)]
    planned_caption: String,
    #[serde(default)]
    bpm: Option<i32>,
    #[serde(default)]
    keyscale: String,
    #[serde(default)]
    timesignature: String,
    #[serde(default)]
    vocal_language: String,
    #[serde(default)]
    planned_duration_s: f64,
    #[serde(default)]
    guidance: f64,
    #[serde(default)]
    shift: Option<f64>,
    #[serde(default)]
    context: i32,
    #[serde(default)]
    max_music_tokens: i32,
    #[serde(default)]
    use_plan: bool,
    #[serde(default)]
    use_abc: bool,
    #[serde(default)]
    max_abc_tokens: i32,
    #[serde(default)]
    sampling: BTreeMap<String, LMRecipe>,
    #[serde(default)]
    runtime: RuntimeInfo,
    #[serde(default)]
    cached_tokens: bool,
    #[serde(default)]
    gdn_backend: String,
    #[serde(default)]
    conv_backend: String,
    #[serde(default)]
    nfe: Option<i32>,
}

#[derive(Default, Deserialize)]
struct ManifestFile {
    #[serde(default)]
    lm_seconds: f64,
    #[serde(default)]
    dit_seconds: f64,
    #[serde(default)]
    total_seconds: f64,
    #[serde(default)]
    streaming: bool,
    #[serde(default)]
    windows: i32,
    #[serde(default)]
    first_audio_seconds: Option<f64>,
    #[serde(default)]
    executed: Option<ManifestExecuted>,
    #[serde(default)]
    items: Vec<ManifestItem>,
}

#[derive(Default, Deserialize)]
struct PlanFile {
    #[serde(default)]
    plan_text: String,
    #[serde(default)]
    caption: String,
    #[serde(default)]
    planned_caption: String,
    #[serde(default)]
    bpm: Option<i32>,
    #[serde(default)]
    keyscale: String,
    #[serde(default)]
    timesignature: String,
    #[serde(default)]
    vocal_language: String,
    #[serde(default)]
    duration_seconds: f64,
    #[serde(default)]
    caption_source: String,
    #[serde(default)]
    lyrics: String,
    #[serde(default)]
    user_caption: String,
    #[serde(default)]
    lm_seed: i64,
    #[serde(default)]
    meta: BTreeMap<String, String>,
}

fn read_log_tail(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(f) = fs::File::open(path) else {
        return Vec::new();
    };
    let mut lines: Vec<String> = BufReader::new(f).lines().map_while(Result::ok).collect();
    if lines.len() > max_lines {
        lines = lines.split_off(lines.len() - max_lines);
    }
    lines
}

fn fill_elapsed(job: &mut Job) {
    if job.state == STATE_RUNNING && !job.started_at.is_empty() {
        if let Ok(t) = DateTime::parse_from_rfc3339(&job.started_at) {
            job.elapsed_seconds =
                (Utc::now() - t.with_timezone(&Utc)).num_milliseconds() as f64 / 1000.0;
        }
    }
}

impl Manager {
    pub fn new(
        runs_dir: PathBuf,
        model_dirs: Vec<PathBuf>,
        python: PathBuf,
        devices: String,
        cwd: PathBuf,
        experimental_score_edit: bool,
    ) -> Self {
        let model_dirs = if model_dirs.is_empty() {
            vec![PathBuf::from("./models/king-balance-preview")]
        } else {
            model_dirs
        };
        let default_model = model_dirs[0].clone();
        let mut script = cwd.join("py").join("studio_generate.py");
        if !script.exists() {
            script = default_model.join("inference").join("fast_generate.py");
        }
        let preset_path = runs_dir.join("presets.json");
        Self {
            state: Mutex::new(State::default()),
            wake: Notify::new(),
            runs_dir,
            preset_path,
            model_dirs,
            default_model,
            python,
            devices,
            script,
            cwd,
            experimental_score_edit,
            disk_cache: Mutex::new(None),
        }
    }

    pub fn job_dir(&self, id: &str) -> PathBuf {
        self.runs_dir.join("jobs").join(id)
    }

    pub fn output_dir(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("output")
    }

    pub fn log_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("run.log")
    }

    pub fn start(self: &Arc<Self>) -> std::io::Result<()> {
        fs::create_dir_all(self.runs_dir.join("jobs"))?;
        self.load_existing();
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                mgr.wake.notified().await;
                loop {
                    let job = {
                        let mut st = mgr.state.lock().unwrap();
                        if st.queue.is_empty() || st.active.is_some() || st.gpu_paused {
                            break;
                        }
                        let id = st.queue.pop_front().unwrap();
                        st.jobs.get(&id).cloned()
                    };
                    if let Some(job) = job {
                        if job.edit_state == "queued" {
                            Arc::clone(&mgr).run_edit(job).await;
                        } else {
                            Arc::clone(&mgr).run_job(job).await;
                        }
                    }
                }
            }
        });
        Ok(())
    }

    pub fn signal(&self) {
        self.wake.notify_one();
    }

    fn load_existing(&self) {
        let jobs_root = self.runs_dir.join("jobs");
        let Ok(entries) = fs::read_dir(&jobs_root) else {
            return;
        };
        let mut st = self.state.lock().unwrap();
        for entry in entries.flatten() {
            self.reconcile_pending_edit(&entry.path());
            let path = entry.path().join("job.json");
            let Ok(raw) = fs::read(&path) else { continue };
            let Ok(mut job) = serde_json::from_slice::<Job>(&raw) else {
                continue;
            };
            if job.id.is_empty() {
                continue;
            }
            // Earlier versions wrote snake_case fields; keep their metadata readable.
            if let Ok(probe) = serde_json::from_slice::<serde_json::Value>(&raw) {
                if probe.get("duration_seconds").is_some() {
                    if let Ok(old) = serde_json::from_slice::<LegacyJob>(&raw) {
                        job.merge_legacy(old);
                    }
                }
            }
            if job.state == STATE_QUEUED || job.state == STATE_RUNNING {
                job.state = STATE_ERROR.into();
                job.stage = STAGE_DONE.into();
                job.stage_index = 4;
                job.error = "interrupted by server restart".into();
                job.finished_at = now_rfc3339();
                let _ = self.write_job_file(&job);
            }
            if job.edit_state == "queued" || job.edit_state == "running" {
                job.edit_state = "failed".into();
                job.edit_error = "interrupted by server restart".into();
                job.edit_request = None;
                let _ = self.write_job_file(&job);
            }
            if job.model_path.is_empty() {
                job.model_path = self.default_model.to_string_lossy().into_owned();
            }
            if job.title.is_empty() {
                job.title = job.caption.clone();
            }
            // Legacy records never stored a context; the runtime used the 10240 default.
            if !(1024..=16384).contains(&job.context) {
                job.context = 10240;
            }
            if !job.checkpoint_interval_seconds.is_finite()
                || job.checkpoint_interval_seconds <= 0.0
                || job.checkpoint_interval_seconds > 3600.0
            {
                job.checkpoint_interval_seconds = 5.0;
            }
            self.apply_edit_artifacts(&mut job);
            st.jobs.insert(job.id.clone(), job);
        }
    }

    pub fn refresh_artifacts(&self, job: &mut Job) {
        let out = self.output_dir(&job.id);
        job.has_audio = file_exists(&out.join("001").join("song.wav"));
        job.has_tokens = file_exists(&out.join("001").join("stage1_tokens.json"));
        job.has_plan = file_exists(&out.join("plan.json"));
        let cp = self.job_dir(&job.id).join("checkpoint.npz");
        job.has_checkpoint = file_exists(&cp);
        job.checkpoint_bytes = fs::metadata(&cp).map(|m| m.len() as i64).unwrap_or(0);
        if !job.has_checkpoint {
            job.checkpoint_bytes = 0;
        }
        job.dir_bytes = dir_size(&self.job_dir(&job.id));
    }

    pub fn checkpoint_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("checkpoint.npz")
    }

    pub fn stream_path(&self, id: &str) -> PathBuf {
        self.output_dir(id).join("001").join("stream.f32")
    }

    pub fn job_state(&self, id: &str) -> Option<String> {
        let st = self.state.lock().unwrap();
        st.jobs.get(id).map(|j| j.state.clone())
    }

    fn sync_partial_stream_stats(&self, job: &mut Job) {
        let out = self.output_dir(&job.id);
        if !file_exists(&out.join("001").join("song.wav")) {
            let raw = self.stream_path(&job.id);
            if let Ok(md) = fs::metadata(&raw) {
                let secs = (md.len() as f64 / 8.0) / 48_000.0;
                if secs >= job.committed_seconds {
                    job.committed_seconds = secs;
                }
                job.stream_buffer_seconds = job.committed_seconds;
            }
        } else if job.duration_seconds > 0.0 {
            job.committed_seconds = job.duration_seconds;
            job.stream_buffer_seconds = job.committed_seconds;
        }
        self.refresh_artifacts(job);
    }

    pub fn job_committed_samples(&self, id: &str) -> (i64, String) {
        let st = self.state.lock().unwrap();
        st.jobs
            .get(id)
            .map(|j| {
                (
                    (j.committed_seconds * 48_000.0).round() as i64,
                    j.state.clone(),
                )
            })
            .unwrap_or((0, String::new()))
    }

    pub fn write_job_file(&self, job: &Job) -> std::io::Result<()> {
        let dir = self.job_dir(&job.id);
        fs::create_dir_all(&dir)?;
        let mut data = serde_json::to_vec_pretty(job).map_err(std::io::Error::other)?;
        data.push(b'\n');
        let tmp = dir.join("job.json.tmp");
        fs::write(&tmp, data)?;
        fs::rename(tmp, dir.join("job.json"))
    }

    fn persist(&self, job: &Job) {
        let _ = self.write_job_file(job);
    }

    pub fn model_ready(&self, dir: &Path) -> bool {
        for rel in ["lm/config.json", "dit/config.json", "decoder/config.json"] {
            if !dir.join(rel).exists() {
                return false;
            }
        }
        file_exists(&self.script)
    }

    pub fn model_path(&self, id: &str) -> Option<PathBuf> {
        if id.is_empty() {
            return Some(self.default_model.clone());
        }
        for dir in &self.model_dirs {
            let base = dir
                .file_name()
                .map(|n| n.to_string_lossy() == id)
                .unwrap_or(false);
            if base || dir.to_string_lossy() == id {
                return Some(dir.clone());
            }
        }
        None
    }

    pub fn default_model_id(&self) -> String {
        self.default_model
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn defaults(&self) -> Defaults {
        Defaults {
            seed: 42,
            dit_seed: 42,
            sampling: default_sampling(),
            dit_steps: 15,
            dit_sampler: "ab3".into(),
            max_duration: 340.0,
            max_music_tokens: 8500,
            context: 10240,
            use_plan: true,
            use_abc: false,
            loudness_target: -16.0,
            dit_shift: 1.0,
            model: self.default_model_id(),
        }
    }

    // ---------- Models and downloads ----------

    pub fn models(&self) -> Vec<ModelInfo> {
        self.model_dirs
            .iter()
            .map(|dir| {
                let id = dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let (state, src, size) = self.download_info(&id);
                ModelInfo {
                    ready: self.model_ready(dir),
                    path: dir.to_string_lossy().into_owned(),
                    repo: src.as_ref().map(|s| s.repo.to_string()).unwrap_or_default(),
                    expected_bytes: src
                        .as_ref()
                        .map(|s| (s.size_gb * f64::from(1u32 << 30)) as i64)
                        .unwrap_or(0),
                    downloaded_bytes: size,
                    download_state: state.state,
                    download_message: state.message,
                    id,
                }
            })
            .collect()
    }

    fn download_info(&self, id: &str) -> (DownloadSlot, Option<ModelSource>, i64) {
        let Some(src) = model_source(id) else {
            return (
                DownloadSlot {
                    state: DOWNLOAD_IDLE.into(),
                    ..Default::default()
                },
                None,
                0,
            );
        };
        let slot = {
            let st = self.state.lock().unwrap();
            st.downloads.get(id).map(|d| DownloadSlot {
                state: if d.state.is_empty() {
                    DOWNLOAD_IDLE.into()
                } else {
                    d.state.clone()
                },
                message: d.message.clone(),
                pid: d.pid,
                cancel: Arc::clone(&d.cancel),
            })
        };
        let size = self.model_path(id).map(|d| dir_size(&d)).unwrap_or(0);
        (
            slot.unwrap_or(DownloadSlot {
                state: DOWNLOAD_IDLE.into(),
                ..Default::default()
            }),
            Some(src),
            size,
        )
    }

    pub fn start_download(self: &Arc<Self>, id: &str) -> Result<(), String> {
        let Some(dir) = self.model_path(id) else {
            return Err(format!("unknown model {id:?}"));
        };
        let Some(src) = model_source(id) else {
            return Err(format!(
                "model {id:?} has no download source; start the studio with -models pointing at a known model directory"
            ));
        };
        if self.model_ready(&dir) {
            return Err(format!("model {id:?} is already installed"));
        }
        {
            let st = self.state.lock().unwrap();
            if let Some(d) = st.downloads.get(id) {
                if d.state == DOWNLOAD_RUNNING {
                    return Err(format!("model {id:?} is already downloading"));
                }
            }
        }
        fs::create_dir_all(&dir).map_err(|e| format!("create model directory: {e}"))?;
        let free = fs2::available_space(&dir).map_err(|e| format!("check disk space: {e}"))?;
        let need = (src.size_gb * f64::from(1u32 << 30)) as u64 + DOWNLOAD_DISK_MARGIN;
        if free < need {
            return Err(format!(
                "not enough disk space: {} free, about {} needed for {id:?} ({})",
                human_gb(free as i64),
                human_gb(need as i64),
                src.repo
            ));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut st = self.state.lock().unwrap();
            st.downloads.insert(
                id.to_string(),
                DownloadSlot {
                    state: DOWNLOAD_RUNNING.into(),
                    message: format!("downloading {}", src.repo),
                    pid: None,
                    cancel: Arc::clone(&cancel),
                },
            );
        }
        let mgr = Arc::clone(self);
        let id_owned = id.to_string();
        tokio::spawn(async move {
            mgr.run_download(id_owned, dir, src, cancel).await;
        });
        Ok(())
    }

    async fn run_download(
        self: Arc<Self>,
        id: String,
        dir: PathBuf,
        src: ModelSource,
        cancel: Arc<AtomicBool>,
    ) {
        let python = format!(
            "from huggingface_hub import snapshot_download; snapshot_download(repo_id={:?}, local_dir={:?})",
            src.repo,
            dir.to_string_lossy()
        );
        let mut cmd = TokioCommand::new(&self.python);
        cmd.arg("-c").arg(python);
        cmd.current_dir(&self.cwd);
        cmd.env("HF_HUB_DISABLE_PROGRESS_BARS", "1");
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                self.set_download_state(&id, DOWNLOAD_ERROR, format!("download failed: {err}"));
                return;
            }
        };
        if let Some(pid) = child.id() {
            let mut st = self.state.lock().unwrap();
            if let Some(slot) = st.downloads.get_mut(&id) {
                slot.pid = Some(pid as i32);
            }
        }
        let out = child.wait_with_output().await;
        if cancel.load(Ordering::SeqCst) {
            self.set_download_state(&id, DOWNLOAD_CANCELLED, "download cancelled".into());
            return;
        }
        match out {
            Ok(out) if out.status.success() && self.model_ready(&dir) => {
                self.set_download_state(&id, DOWNLOAD_DONE, "model installed".into());
            }
            Ok(out) if out.status.success() => {
                self.set_download_state(
                    &id,
                    DOWNLOAD_ERROR,
                    "download finished but the model files are incomplete".into(),
                );
            }
            Ok(out) => {
                let raw = String::from_utf8_lossy(&out.stderr);
                let mut lines: Vec<&str> = raw.trim().lines().rev().take(3).collect();
                lines.reverse();
                let msg = if lines.is_empty() {
                    format!("exit status {}", out.status)
                } else {
                    lines.join("\n")
                };
                self.set_download_state(&id, DOWNLOAD_ERROR, format!("download failed: {msg}"));
            }
            Err(err) => {
                self.set_download_state(&id, DOWNLOAD_ERROR, format!("download failed: {err}"))
            }
        }
    }

    fn set_download_state(&self, id: &str, state: &str, message: String) {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(slot) = st.downloads.get_mut(id) {
                slot.state = state.into();
                slot.message = message;
                slot.pid = None;
            }
        }
        self.invalidate_disk_cache();
    }

    pub fn cancel_download(&self, id: &str) -> Result<(), String> {
        let pid = {
            let st = self.state.lock().unwrap();
            let Some(slot) = st.downloads.get(id) else {
                return Err(format!("model {id:?} is not downloading"));
            };
            if slot.state != DOWNLOAD_RUNNING {
                return Err(format!("model {id:?} is not downloading"));
            }
            slot.cancel.store(true, Ordering::SeqCst);
            slot.pid
        };
        if let Some(pid) = pid {
            #[cfg(unix)]
            unsafe {
                libc::kill(-pid, libc::SIGTERM);
            }
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .spawn();
            }
            #[cfg(not(any(unix, windows)))]
            let _ = pid;
        }
        Ok(())
    }

    // ---------- Job creation ----------

    pub fn create_job(&self, req: GenerateRequest) -> Result<Job, String> {
        let caption = req.caption.trim().to_string();
        if caption.is_empty() {
            return Err("caption is required".into());
        }
        let model_path = self
            .model_path(&req.model)
            .ok_or_else(|| format!("unknown model: {}", req.model))?;
        if !self.model_ready(&model_path) {
            return Err(format!(
                "model files are not present in {}",
                model_path.display()
            ));
        }
        validate_sampling(&req.sampling)?;
        let flags = validate_kernel_flags(&req.kernel_flags)?;
        if !valid_offload(&req.offload_mode) {
            return Err("offload_mode must be auto, resident or low-vram".into());
        }
        if !valid_precision(&req.precision) {
            return Err("precision must be auto, fp32 or fp16".into());
        }
        if !valid_attention(&req.attention) {
            return Err("attention must be auto, sdpa or flash-attn".into());
        }
        let checkpoint_interval = validate_checkpoint_interval(req.checkpoint_interval_seconds)?;
        let streaming = req.streaming.unwrap_or(true);
        let score_text = req.score.trim().to_string();
        let mut score_semitones = 0i32;
        let mut score_octaves = 0i32;
        if !score_text.is_empty() {
            if !self.experimental_score_edit {
                return Err("score editing is experimental and disabled on this server".into());
            }
            score_semitones = req.score_semitones.unwrap_or(0);
            score_octaves = req.score_octaves.unwrap_or(0);
            if !(-12..=12).contains(&score_semitones) {
                return Err("scoreSemitones must be between -12 and 12".into());
            }
            if !(-2..=2).contains(&score_octaves) {
                return Err("scoreOctaves must be between -2 and 2".into());
            }
            validate_score_text(&score_text)?;
        }
        let def = self.defaults();
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: if streaming {
                "Queued (streaming)".into()
            } else {
                "Queued".into()
            },
            title: caption.clone(),
            caption,
            lyrics: req.lyrics.clone(),
            seed: def.seed,
            dit_seed: def.dit_seed,
            sampling: req.sampling.clone(),
            dit_steps: def.dit_steps,
            dit_sampler: def.dit_sampler.clone(),
            context: def.context,
            max_duration: def.max_duration,
            max_music_tokens: def.max_music_tokens,
            max_abc_tokens: 8192,
            use_plan: def.use_plan,
            use_abc: def.use_abc || !score_text.is_empty(),
            model_path: model_path.to_string_lossy().into_owned(),
            precision: req.precision.clone(),
            attention: req.attention.clone(),
            kernel_flags: flags,
            offload_mode: req.offload_mode.clone(),
            created_at: now_rfc3339(),
            streaming,
            checkpoint_interval_seconds: checkpoint_interval,
            score: score_text.clone(),
            score_semitones,
            score_octaves,
            experimental: !score_text.is_empty(),
            ..Default::default()
        };
        if let Some(seed) = req.seed {
            if seed < 0 {
                return Err("seed must be non-negative".into());
            }
            job.seed = seed;
        }
        job.dit_seed = job.seed;
        if let Some(v) = req.dit_seed {
            if v < 0 {
                return Err("dit_seed must be non-negative".into());
            }
            job.dit_seed = v;
        }
        if let Some(v) = req.dit_steps {
            if !(1..=100).contains(&v) {
                return Err("dit_steps must be between 1 and 100".into());
            }
            job.dit_steps = v;
        }
        if !req.dit_sampler.is_empty() {
            if !valid_sampler(&req.dit_sampler) {
                return Err(format!("unsupported dit_sampler: {}", req.dit_sampler));
            }
            job.dit_sampler = req.dit_sampler.clone();
        }
        if job.dit_sampler == "ab3" && job.dit_steps < 2 {
            return Err("ab3 requires at least 2 DiT steps".into());
        }
        if let Some(v) = req.dit_shift {
            if !(0.05..=10.0).contains(&v) {
                return Err("dit_shift must be between 0.05 and 10".into());
            }
            job.dit_shift = Some(v);
        }
        if let Some(v) = req.guidance {
            if v != 1.0 {
                return Err("this DiT was evaluated at guidance scale 1; other values are rejected by the backend".into());
            }
            job.guidance = Some(v);
        }
        if !req.negative_caption.is_empty() {
            return Err("the Flash DiT has no negative-caption input".into());
        }
        if !req.reference_audio.is_empty() {
            return Err("reference audio is not supported by the whole-song Flash renderer".into());
        }
        job.negative_caption = req.negative_caption.clone();
        job.reference_audio = req.reference_audio.clone();
        if let Some(v) = req.loudness_target {
            if !(-40.0..=-5.0).contains(&v) {
                return Err("loudness_target must be between -40 and -5 LUFS".into());
            }
            job.loudness_target = Some(v);
        }
        if let Some(v) = req.context {
            if !(1024..=16384).contains(&v) {
                return Err(format!("context must be between 1024 and 16384 (got {v})"));
            }
            job.context = v;
        }
        if let Some(v) = req.max_duration {
            if !(5.0..=340.0).contains(&v) {
                return Err("max_duration must be between 5 and 340 seconds".into());
            }
            job.max_duration = v;
        }
        if let Some(v) = req.max_music_tokens {
            if !(125..=8500).contains(&v) {
                return Err("max_music_tokens must be between 125 and 8500".into());
            }
            job.max_music_tokens = v;
        }
        if let Some(v) = req.max_abc_tokens {
            if !(256..=8192).contains(&v) {
                return Err("max_abc_tokens must be between 256 and 8192".into());
            }
            job.max_abc_tokens = v;
        }
        if let Some(v) = req.use_plan {
            job.use_plan = v;
        }
        if let Some(v) = req.use_abc {
            job.use_abc = v;
        }
        if let Some(v) = req.music_temperature {
            if v <= 0.0 || v > 3.0 {
                return Err("music_temperature must be between 0 and 3".into());
            }
            job.music_temperature = Some(v);
        }
        fs::create_dir_all(self.output_dir(&job.id)).map_err(|e| e.to_string())?;
        let snapshot = {
            let mut st = self.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job.clone());
            st.queue.push_back(job.id.clone());
            self.persist(&job);
            job
        };
        self.signal();
        Ok(snapshot)
    }

    pub fn plan_job(&self, req: PlanRequest) -> Result<Job, String> {
        if req.caption.trim().is_empty() {
            return Err("caption is required".into());
        }
        let model_path = self
            .model_path(&req.model)
            .ok_or_else(|| format!("unknown model: {}", req.model))?;
        if !self.model_ready(&model_path) {
            return Err(format!(
                "model files are not present in {}",
                model_path.display()
            ));
        }
        validate_sampling(&req.sampling)?;
        let def = self.defaults();
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: "Queued (plan only)".into(),
            title: req.caption.trim().to_string(),
            caption: req.caption.trim().to_string(),
            lyrics: req.lyrics.clone(),
            seed: def.seed,
            dit_seed: def.seed,
            sampling: req.sampling.clone(),
            dit_steps: def.dit_steps,
            dit_sampler: def.dit_sampler.clone(),
            context: def.context,
            max_duration: def.max_duration,
            max_music_tokens: def.max_music_tokens,
            use_plan: def.use_plan,
            use_abc: false,
            model_path: model_path.to_string_lossy().into_owned(),
            created_at: now_rfc3339(),
            plan_only: true,
            checkpoint_interval_seconds: 5.0,
            ..Default::default()
        };
        if let Some(seed) = req.seed {
            if seed < 0 {
                return Err("seed must be non-negative".into());
            }
            job.seed = seed;
            job.dit_seed = seed;
        }
        if let Some(v) = req.max_duration {
            if !(5.0..=340.0).contains(&v) {
                return Err("max_duration must be between 5 and 340 seconds".into());
            }
            job.max_duration = v;
        }
        if let Some(v) = req.context {
            if !(1024..=16384).contains(&v) {
                return Err(format!("context must be between 1024 and 16384 (got {v})"));
            }
            job.context = v;
        }
        if let Some(v) = req.use_plan {
            job.use_plan = v;
        }
        fs::create_dir_all(self.output_dir(&job.id)).map_err(|e| e.to_string())?;
        let snapshot = {
            let mut st = self.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job.clone());
            st.queue.push_back(job.id.clone());
            self.persist(&job);
            job
        };
        self.signal();
        Ok(snapshot)
    }

    pub fn render_plan_job(&self, req: RenderPlanRequest) -> Result<Job, String> {
        let Some(plan) = req.plan.clone() else {
            return Err("plan is required".into());
        };
        if plan.plan_text.trim().is_empty() {
            return Err("plan text is required".into());
        }
        if !plan.plan_text.contains("</think>") {
            return Err("plan text must close its think block".into());
        }
        if plan.duration_seconds < 1.0 || plan.duration_seconds > 600.0 {
            return Err("plan duration must be between 1 and 600 seconds".into());
        }
        let model_path = self
            .model_path(&req.model)
            .ok_or_else(|| format!("unknown model: {}", req.model))?;
        if !self.model_ready(&model_path) {
            return Err(format!(
                "model files are not present in {}",
                model_path.display()
            ));
        }
        let score_text = req.score.trim().to_string();
        let mut score_semitones = 0i32;
        let mut score_octaves = 0i32;
        if !score_text.is_empty() {
            if !self.experimental_score_edit {
                return Err("score editing is experimental and disabled on this server".into());
            }
            score_semitones = req.score_semitones.unwrap_or(0);
            score_octaves = req.score_octaves.unwrap_or(0);
            if !(-12..=12).contains(&score_semitones) {
                return Err("scoreSemitones must be between -12 and 12".into());
            }
            if !(-2..=2).contains(&score_octaves) {
                return Err("scoreOctaves must be between -2 and 2".into());
            }
            validate_score_text(&score_text)?;
        }
        let def = self.defaults();
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: "Queued (render from plan)".into(),
            title: plan.caption.clone(),
            caption: plan.caption.clone(),
            lyrics: plan.lyrics.clone(),
            seed: plan.lm_seed,
            dit_seed: plan.lm_seed,
            dit_steps: def.dit_steps,
            dit_sampler: def.dit_sampler.clone(),
            context: def.context,
            max_duration: def.max_duration,
            max_music_tokens: def.max_music_tokens,
            use_plan: true,
            use_abc: !score_text.is_empty(),
            model_path: model_path.to_string_lossy().into_owned(),
            created_at: now_rfc3339(),
            checkpoint_interval_seconds: 5.0,
            streaming: req.streaming.unwrap_or(true),
            score: score_text.clone(),
            score_semitones,
            score_octaves,
            experimental: !score_text.is_empty(),
            plan_action: PLAN_ACTION_RENDER.into(),
            plan: Some(PlanInfo {
                plan_text: plan.plan_text.clone(),
                caption: plan.caption.clone(),
                planned_caption: plan.planned_caption.clone(),
                bpm: plan.bpm,
                keyscale: plan.keyscale.clone(),
                timesignature: plan.timesignature.clone(),
                vocal_language: plan.vocal_language.clone(),
                duration_seconds: plan.duration_seconds,
                caption_source: plan.caption_source.clone(),
                user_caption: plan.user_caption.clone(),
                lyrics: plan.lyrics.clone(),
                lm_seed: plan.lm_seed,
                meta: plan.meta.clone(),
            }),
            ..Default::default()
        };
        if plan.caption_source == "cot" {
            if let Some(p) = job.plan.as_mut() {
                p.caption_source = "edited".into();
            }
        }
        if let Some(v) = req.dit_steps {
            if !(1..=100).contains(&v) {
                return Err("dit_steps must be between 1 and 100".into());
            }
            job.dit_steps = v;
        }
        if !req.dit_sampler.is_empty() {
            if !valid_sampler(&req.dit_sampler) {
                return Err(format!("unsupported dit_sampler: {}", req.dit_sampler));
            }
            job.dit_sampler = req.dit_sampler.clone();
        }
        if job.dit_sampler == "ab3" && job.dit_steps < 2 {
            return Err("ab3 requires at least 2 DiT steps".into());
        }
        if let Some(v) = req.dit_seed {
            if v < 0 {
                return Err("dit_seed must be non-negative".into());
            }
            job.dit_seed = v;
        }
        if let Some(v) = req.dit_shift {
            if !(0.05..=10.0).contains(&v) {
                return Err("dit_shift must be between 0.05 and 10".into());
            }
            job.dit_shift = Some(v);
        }
        if let Some(v) = req.loudness_target {
            if !(-40.0..=-5.0).contains(&v) {
                return Err("loudness_target must be between -40 and -5 LUFS".into());
            }
            job.loudness_target = Some(v);
        }
        fs::create_dir_all(self.output_dir(&job.id)).map_err(|e| e.to_string())?;
        let snapshot = {
            let mut st = self.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job.clone());
            st.queue.push_back(job.id.clone());
            self.persist(&job);
            job
        };
        self.signal();
        Ok(snapshot)
    }

    pub fn rerender_job(&self, id: &str, req: RerenderRequest) -> Result<Job, String> {
        let orig = {
            let st = self.state.lock().unwrap();
            st.jobs.get(id).cloned().ok_or("job not found")?
        };
        let token_path = self.output_dir(id).join("001").join("stage1_tokens.json");
        if !file_exists(&token_path) {
            return Err("job has no cached language-model tokens to rerender from".into());
        }
        if orig.state == STATE_RUNNING || orig.state == STATE_QUEUED {
            return Err("job is still running".into());
        }
        let mut steps = orig.dit_steps;
        if let Some(v) = req.dit_steps {
            if !(1..=100).contains(&v) {
                return Err("dit_steps must be between 1 and 100".into());
            }
            steps = v;
        }
        let mut sampler = orig.dit_sampler.clone();
        if !req.dit_sampler.is_empty() {
            if !valid_sampler(&req.dit_sampler) {
                return Err(format!("unsupported dit_sampler: {}", req.dit_sampler));
            }
            sampler = req.dit_sampler.clone();
        }
        if sampler == "ab3" && steps < 2 {
            return Err("ab3 requires at least 2 DiT steps".into());
        }
        let mut dit_seed = orig.dit_seed;
        if let Some(v) = req.dit_seed {
            if v < 0 {
                return Err("dit_seed must be non-negative".into());
            }
            dit_seed = v;
        }
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: "Queued (cached LM tokens)".into(),
            title: if orig.title.is_empty() {
                orig.caption.clone()
            } else {
                orig.title.clone()
            },
            caption: orig.caption.clone(),
            lyrics: orig.lyrics.clone(),
            seed: orig.seed,
            dit_seed,
            sampling: orig.sampling.clone(),
            dit_steps: steps,
            dit_sampler: sampler,
            dit_shift: orig.dit_shift,
            guidance: orig.guidance,
            negative_caption: orig.negative_caption.clone(),
            reference_audio: orig.reference_audio.clone(),
            loudness_target: orig.loudness_target,
            context: orig.context,
            max_duration: orig.max_duration,
            max_music_tokens: orig.max_music_tokens,
            max_abc_tokens: orig.max_abc_tokens,
            use_plan: orig.use_plan,
            use_abc: orig.use_abc,
            music_temperature: orig.music_temperature,
            precision: orig.precision.clone(),
            attention: orig.attention.clone(),
            kernel_flags: orig.kernel_flags.clone(),
            offload_mode: orig.offload_mode.clone(),
            model_path: orig.model_path.clone(),
            rerender_of: id.to_string(),
            created_at: now_rfc3339(),
            plan: orig.plan.clone(),
            streaming: req.streaming.unwrap_or(false),
            checkpoint_interval_seconds: orig.checkpoint_interval_seconds.max(0.001),
            ..Default::default()
        };
        if let Some(v) = req.dit_shift {
            if !(0.05..=10.0).contains(&v) {
                return Err("dit_shift must be between 0.05 and 10".into());
            }
            job.dit_shift = Some(v);
        }
        if let Some(v) = req.loudness_target {
            if !(-40.0..=-5.0).contains(&v) {
                return Err("loudness_target must be between -40 and -5 LUFS".into());
            }
            job.loudness_target = Some(v);
        }
        let out_child = self.output_dir(&job.id).join("001");
        fs::create_dir_all(&out_child).map_err(|e| e.to_string())?;
        let data = fs::read(&token_path).map_err(|e| e.to_string())?;
        fs::write(out_child.join("stage1_tokens.json"), data).map_err(|e| e.to_string())?;
        job.has_tokens = true;
        let snapshot = {
            let mut st = self.state.lock().unwrap();
            if let Some(parent) = st.jobs.get_mut(id) {
                parent.parent_of = job.id.clone();
                let p = parent.clone();
                self.persist(&p);
            }
            st.jobs.insert(job.id.clone(), job.clone());
            st.queue.push_back(job.id.clone());
            self.persist(&job);
            job
        };
        self.signal();
        Ok(snapshot)
    }

    pub fn retake_job(&self, id: &str, req: RetakeRequest) -> Result<Job, String> {
        let orig = {
            let st = self.state.lock().unwrap();
            st.jobs.get(id).cloned().ok_or("job not found")?
        };
        if orig.state == STATE_QUEUED || orig.state == STATE_RUNNING {
            return Err("wait for the job to finish or cancel it before retaking".into());
        }
        let checkpoint = self.checkpoint_path(id);
        if !file_exists(&checkpoint) {
            return Err("job has no checkpoint to retake from".into());
        }
        let score_mode = !req.abc_prefix.trim().is_empty();
        let mut abc_prefix = String::new();
        let mut cut_seconds = 0.0f64;
        let mut cut_frame = 0i32;
        let retake_kind;
        if score_mode {
            if !self.experimental_score_edit {
                return Err("score editing is experimental and disabled on this server".into());
            }
            let tokens_path = self.output_dir(id).join("001").join("stage1_tokens.json");
            let raw = fs::read(&tokens_path)
                .map_err(|_| "parent has no saved score to edit".to_string())?;
            let parsed: serde_json::Value = serde_json::from_slice(&raw)
                .map_err(|e| format!("parent tokens unreadable: {e}"))?;
            let parent_abc = parsed.get("abc").and_then(|v| v.as_str()).unwrap_or("");
            if parent_abc.is_empty() {
                return Err("parent job was generated without an ABC score".into());
            }
            abc_prefix = req.abc_prefix.trim().trim_end().to_string();
            if !parent_abc.starts_with(&abc_prefix) {
                return Err("abcPrefix is not a prefix of the parent's stored score".into());
            }
            if !score_prefix_boundary(&abc_prefix) {
                return Err("abcPrefix must end at a complete bar boundary".into());
            }
            retake_kind = "score";
        } else {
            let cut = req.cut_seconds.ok_or("cutSeconds is required")?;
            if !cut.is_finite() || cut < 0.0 {
                return Err("cutSeconds must be non-negative".into());
            }
            let committed = if orig.committed_seconds > 0.0 {
                orig.committed_seconds
            } else {
                orig.duration_seconds
            };
            if committed > 0.0 && cut > committed + 1e-6 {
                return Err("cutSeconds lies past the parent's committed audio".into());
            }
            let raw_frame = (cut * 25.0).floor() as i32;
            cut_frame = raw_frame - (raw_frame % 2);
            cut_seconds = cut_frame as f64 / 25.0;
            retake_kind = "audio";
        }
        let seed = match req.seed {
            Some(v) if v >= 0 => v,
            Some(_) => return Err("seed must be non-negative".into()),
            None => {
                let mut s = orig.seed.wrapping_add(1);
                if s == orig.seed {
                    s = orig.seed.wrapping_add(7);
                }
                s
            }
        };
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: if retake_kind == "score" {
                "Queued (score retake)".into()
            } else {
                "Queued (retake)".into()
            },
            caption: orig.caption.clone(),
            lyrics: orig.lyrics.clone(),
            seed,
            dit_seed: seed,
            sampling: orig.sampling.clone(),
            dit_steps: orig.dit_steps,
            dit_sampler: orig.dit_sampler.clone(),
            dit_shift: orig.dit_shift,
            guidance: orig.guidance,
            negative_caption: orig.negative_caption.clone(),
            reference_audio: orig.reference_audio.clone(),
            loudness_target: orig.loudness_target,
            context: orig.context,
            max_duration: orig.max_duration,
            max_music_tokens: orig.max_music_tokens,
            max_abc_tokens: orig.max_abc_tokens,
            use_plan: orig.use_plan,
            use_abc: orig.use_abc || retake_kind == "score",
            music_temperature: orig.music_temperature,
            precision: orig.precision.clone(),
            attention: orig.attention.clone(),
            kernel_flags: orig.kernel_flags.clone(),
            offload_mode: orig.offload_mode.clone(),
            model_path: orig.model_path.clone(),
            created_at: now_rfc3339(),
            plan: orig.plan.clone(),
            streaming: true,
            checkpoint_interval_seconds: orig.checkpoint_interval_seconds.max(0.001),
            retake_of: id.to_string(),
            cut_seconds,
            cut_frame,
            retake_kind: retake_kind.to_string(),
            experimental: orig.experimental || retake_kind == "score",
            ..Default::default()
        };
        if retake_kind == "score" {
            job.score = abc_prefix.clone();
        }
        fs::create_dir_all(self.output_dir(&job.id)).map_err(|e| e.to_string())?;
        if retake_kind == "score" {
            let prefix_path = self.job_dir(&job.id).join("abc_prefix.txt");
            fs::write(&prefix_path, abc_prefix.as_bytes()).map_err(|e| e.to_string())?;
        }
        let snapshot = {
            let mut st = self.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job.clone());
            st.queue.push_back(job.id.clone());
            self.persist(&job);
            job
        };
        self.signal();
        Ok(snapshot)
    }

    // ---------- In-place segment edits ----------

    fn edits_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("edits.json")
    }

    fn undo_root(&self, id: &str) -> PathBuf {
        self.job_dir(id).join("undo")
    }

    fn load_edit_history(&self, id: &str) -> Vec<EditRecordView> {
        let Ok(raw) = fs::read(self.edits_path(id)) else {
            return Vec::new();
        };
        let items: Vec<serde_json::Value> = serde_json::from_slice(&raw).unwrap_or_default();
        items
            .iter()
            .filter_map(|v| {
                Some(EditRecordView {
                    edit_id: v.get("editId")?.as_str()?.to_string(),
                    created_at: v
                        .get("createdAt")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    engine: v
                        .get("engine")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    start_seconds: v
                        .get("startSeconds")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0),
                    end_seconds: v.get("endSeconds").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    start_frame: v.get("startFrame").and_then(|x| x.as_i64()).unwrap_or(0) as i32,
                    end_frame: v.get("endFrame").and_then(|x| x.as_i64()).unwrap_or(0) as i32,
                    feather_frames: v.get("featherFrames").and_then(|x| x.as_i64()).unwrap_or(0)
                        as i32,
                    wav_crossfade_seconds: v
                        .get("wavCrossfadeSeconds")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0),
                    regenerated_tokens: v
                        .get("regeneratedTokens")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false),
                    undone: v.get("undone").and_then(|x| x.as_bool()).unwrap_or(false),
                })
            })
            .collect()
    }

    fn apply_edit_artifacts(&self, job: &mut Job) {
        self.refresh_artifacts(job);
        job.edits = self.load_edit_history(&job.id);
        job.edit_backup_bytes = dir_size(&self.undo_root(&job.id));
        let wav = self.output_dir(&job.id).join("001").join("song.wav");
        if let Ok(info) = crate::media::read_wav_header(&wav) {
            let secs = info.frames as f64 / f64::from(info.sample_rate);
            if secs > 0.0 {
                job.duration_seconds = secs;
                job.committed_seconds = secs;
                job.stream_buffer_seconds = secs;
            }
        }
        if let Ok(raw) = fs::read(
            self.output_dir(&job.id)
                .join("001")
                .join("stage1_tokens.json"),
        ) {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&raw) {
                if let Some(arr) = v.get("music_tokens").and_then(|a| a.as_array()) {
                    job.music_tokens = arr.len() as i32;
                }
            }
        }
    }

    fn reconcile_pending_edit(&self, job_dir: &Path) {
        let journal = job_dir.join("edit.pending.json");
        let Ok(raw) = fs::read(&journal) else {
            return;
        };
        let Ok(data) = serde_json::from_slice::<serde_json::Value>(&raw) else {
            return;
        };
        let backup = data.get("backup").and_then(|v| v.as_str()).unwrap_or("");
        let targets = [
            (
                "checkpoint.npz",
                data.get("checkpoint").and_then(|v| v.as_str()),
            ),
            ("song.wav", data.get("wav").and_then(|v| v.as_str())),
        ];
        for (name, target) in targets {
            let (Some(target), false) = (target, backup.is_empty()) else {
                continue;
            };
            let source = Path::new(backup).join(name);
            if source.is_file() {
                let target = Path::new(target);
                let tmp = target.with_extension(format!("{name}.restore"));
                if fs::copy(&source, &tmp).is_ok() {
                    let _ = fs::rename(&tmp, target);
                }
            }
        }
        for key in ["wavTmp", "checkpointTmp"] {
            if let Some(path) = data.get(key).and_then(|v| v.as_str()) {
                let _ = fs::remove_file(path);
            }
        }
        let _ = fs::remove_file(&journal);
    }

    pub fn replace_segment(&self, id: &str, req: ReplaceSegmentRequest) -> Result<Job, String> {
        if !req.start_seconds.is_finite() || !req.end_seconds.is_finite() {
            return Err("selection must be finite".into());
        }
        if req.start_seconds < 0.0 || req.end_seconds <= req.start_seconds {
            return Err("endSeconds must be after startSeconds".into());
        }
        let fade = req.repaint_wav_crossfade.unwrap_or(0.02);
        if !fade.is_finite() || !(0.0..=0.5).contains(&fade) {
            return Err("repaintWavCrossfade must be between 0 and 0.5 seconds".into());
        }
        let feather = req.repaint_latent_crossfade_frames.unwrap_or(10);
        if !(0..=100).contains(&feather) {
            return Err("repaintLatentCrossfadeFrames must be between 0 and 100".into());
        }
        if let Some(steps) = req.steps {
            if !(1..=100).contains(&steps) {
                return Err("steps must be between 1 and 100".into());
            }
        }
        if let Some(sampler) = &req.sampler {
            if !["euler", "midpoint", "ab3"].contains(&sampler.as_str()) {
                return Err("sampler must be euler, midpoint or ab3".into());
            }
        }
        let mut st = self.state.lock().unwrap();
        let job = st.jobs.get(id).ok_or("job not found")?.clone();
        if job.state == STATE_QUEUED || job.state == STATE_RUNNING {
            return Err("wait for the job to finish before editing it".into());
        }
        if !job.edit_state.is_empty() {
            return Err("an edit is already queued or running for this job".into());
        }
        if !job.has_checkpoint {
            return Err("job has no checkpoint to edit".into());
        }
        if !job.has_audio {
            return Err("job has no audio to edit".into());
        }
        let duration = if job.committed_seconds > 0.0 {
            job.committed_seconds
        } else {
            job.duration_seconds
        };
        if duration > 0.0 && req.end_seconds > duration + 0.04 {
            return Err("selection lies past the song's audio".into());
        }
        let mut updated = job;
        updated.edit_state = "queued".into();
        updated.edit_error.clear();
        updated.edit_request = Some(req);
        st.jobs.insert(id.to_string(), updated.clone());
        st.queue.push_back(id.to_string());
        self.persist(&updated);
        drop(st);
        self.signal();
        Ok(updated)
    }

    pub fn undo_edit(&self, id: &str) -> Result<Job, String> {
        let mut st = self.state.lock().unwrap();
        let job = st.jobs.get(id).ok_or("job not found")?.clone();
        if job.state == STATE_QUEUED || job.state == STATE_RUNNING || !job.edit_state.is_empty() {
            return Err("wait for the running work to finish before undoing".into());
        }
        let history_path = self.edits_path(id);
        let raw = fs::read(&history_path).map_err(|_| "job has no edit history".to_string())?;
        let mut history: Vec<serde_json::Value> =
            serde_json::from_slice(&raw).map_err(|e| format!("edit history unreadable: {e}"))?;
        let index = history
            .iter()
            .rposition(|v| v.get("undone").and_then(|x| x.as_bool()) != Some(true))
            .ok_or("no edit left to undo")?;
        let record = history[index].clone();
        let edit_id = record
            .get("editId")
            .and_then(|x| x.as_str())
            .ok_or("edit record has no id")?
            .to_string();
        let backup = self.undo_root(id).join(&edit_id);
        let backup_wav = backup.join("song.wav");
        let backup_cp = backup.join("checkpoint.npz");
        if !backup_wav.is_file() || !backup_cp.is_file() {
            return Err("undo backup is incomplete".into());
        }
        let info = crate::media::read_wav_header(&backup_wav)
            .map_err(|e| format!("undo backup WAV invalid: {e}"))?;
        if info.sample_rate != 48_000 || info.channels != 2 || info.frames == 0 {
            return Err("undo backup WAV has the wrong format".into());
        }
        let wav = self.output_dir(id).join("001").join("song.wav");
        let cp = self.checkpoint_path(id);
        let tmp_wav = wav.with_extension("wav.undo.tmp");
        let tmp_cp = cp.with_extension("npz.undo.tmp");
        fs::copy(&backup_wav, &tmp_wav).map_err(|e| e.to_string())?;
        fs::copy(&backup_cp, &tmp_cp).map_err(|e| e.to_string())?;
        if crate::media::read_wav_header(&tmp_wav).is_err() {
            let _ = fs::remove_file(&tmp_wav);
            let _ = fs::remove_file(&tmp_cp);
            return Err("staged undo WAV is invalid".into());
        }
        fs::rename(&tmp_cp, &cp).map_err(|e| e.to_string())?;
        fs::rename(&tmp_wav, &wav).map_err(|e| e.to_string())?;
        history[index]["undone"] = serde_json::json!(true);
        let tmp_h = history_path.with_extension("json.tmp");
        fs::write(
            &tmp_h,
            serde_json::to_vec_pretty(&history).unwrap_or_default(),
        )
        .map_err(|e| e.to_string())?;
        fs::rename(&tmp_h, &history_path).map_err(|e| e.to_string())?;
        let mut updated = job;
        self.apply_edit_artifacts(&mut updated);
        st.jobs.insert(id.to_string(), updated.clone());
        self.persist(&updated);
        self.invalidate_disk_cache();
        drop(st);
        Ok(updated)
    }

    async fn run_edit(self: Arc<Self>, job: Job) {
        let Some(req) = job.edit_request.clone() else {
            return;
        };
        let edit_id = format!("edit-{}", Utc::now().format("%Y%m%d-%H%M%S"));
        {
            let mut st = self.state.lock().unwrap();
            if let Some(cur) = st.jobs.get_mut(&job.id) {
                cur.edit_state = "running".into();
                cur.edit_error.clear();
                cur.edit_id = edit_id.clone();
                let j = cur.clone();
                self.persist(&j);
            }
        }
        let log_path = self.job_dir(&job.id).join("edit.log");
        let log_file = match fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
        {
            Ok(f) => f,
            Err(err) => {
                self.finish_edit_error(&job.id, &format!("cannot create edit log: {err}"));
                self.signal();
                return;
            }
        };
        let mut args: Vec<String> = vec![
            self.script.to_string_lossy().into_owned(),
            "--model-dir".into(),
            job.model_path.clone(),
            "--output-dir".into(),
            self.output_dir(&job.id).to_string_lossy().into_owned(),
            "--devices".into(),
            self.devices.clone(),
            "--repaint-from".into(),
            self.job_dir(&job.id).to_string_lossy().into_owned(),
            "--start-seconds".into(),
            fmt_float(req.start_seconds),
            "--end-seconds".into(),
            fmt_float(req.end_seconds),
            "--repaint-latent-crossfade-frames".into(),
            req.repaint_latent_crossfade_frames
                .unwrap_or(10)
                .to_string(),
            "--repaint-wav-crossfade".into(),
            fmt_float(req.repaint_wav_crossfade.unwrap_or(0.02)),
            "--dit-steps".into(),
            req.steps.unwrap_or(job.dit_steps).to_string(),
            "--dit-sampler".into(),
            req.sampler
                .clone()
                .unwrap_or_else(|| job.dit_sampler.clone()),
            "--context".into(),
            job.context.to_string(),
            "--edit-id".into(),
            edit_id.clone(),
            if req.regenerate_tokens.unwrap_or(true) {
                "--regenerate-tokens".into()
            } else {
                "--no-regenerate-tokens".into()
            },
        ];
        let seed = req.seed.unwrap_or(job.seed);
        args.extend(["--lm-seed".into(), seed.to_string()]);
        let mut cmd = TokioCommand::new(&self.python);
        cmd.args(&args);
        cmd.current_dir(&self.cwd);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("TRITON_DEFAULT_FP_FUSION", "1");
        match job.precision.as_str() {
            "fp32" => {
                cmd.env("ACEMUSIC_DECODER_HALF", "0");
            }
            "fp16" => {
                cmd.env("ACEMUSIC_DECODER_HALF", "1");
            }
            _ => {}
        }
        match job.offload_mode.as_str() {
            "low-vram" => {
                cmd.env("ACEMUSIC_LOW_VRAM", "1");
            }
            "resident" => {
                cmd.env("ACEMUSIC_LOW_VRAM", "0");
            }
            _ => {}
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                drop(log_file);
                self.finish_edit_error(&job.id, &format!("failed to start edit: {err}"));
                self.signal();
                return;
            }
        };
        let pid = child.id().map(|p| p as i32);
        {
            let mut st = self.state.lock().unwrap();
            st.active = Some(ActiveRun {
                job_id: job.id.clone(),
                pid,
                ..Default::default()
            });
        }
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let sink = Arc::new(tokio::sync::Mutex::new((log_file, Vec::<String>::new())));
        let mut tasks = Vec::new();
        if let Some(out) = stdout {
            tasks.push(tokio::spawn(consume_lines(
                self.clone(),
                sink.clone(),
                job.id.clone(),
                out,
            )));
        }
        if let Some(err) = stderr {
            tasks.push(tokio::spawn(consume_lines(
                self.clone(),
                sink.clone(),
                job.id.clone(),
                err,
            )));
        }
        for t in tasks {
            let _ = t.await;
        }
        let wait_status = child.wait().await;
        drop(sink);
        let active_run = {
            let mut st = self.state.lock().unwrap();
            st.active.take()
        };
        let cancelled = active_run
            .as_ref()
            .map(|a| a.cancel_requested)
            .unwrap_or(false);
        if cancelled {
            let _ = fs::remove_dir_all(self.undo_root(&job.id).join(&edit_id));
            if let Ok(entries) = fs::read_dir(self.job_dir(&job.id)) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("song.edit.") || name.starts_with("checkpoint.edit.") {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
            let mut st = self.state.lock().unwrap();
            if let Some(cur) = st.jobs.get_mut(&job.id) {
                cur.edit_state.clear();
                cur.edit_request = None;
                cur.edit_error = "cancelled".into();
                let j = cur.clone();
                self.persist(&j);
            }
            drop(st);
            self.signal();
            return;
        }
        match wait_status {
            Ok(status) if status.success() => {
                let snapshot = {
                    let st = self.state.lock().unwrap();
                    st.jobs.get(&job.id).cloned().unwrap_or_default()
                };
                let mut updated = snapshot;
                updated.edit_state.clear();
                updated.edit_request = None;
                updated.edit_error.clear();
                self.apply_edit_artifacts(&mut updated);
                {
                    let mut st = self.state.lock().unwrap();
                    st.jobs.insert(job.id.clone(), updated.clone());
                }
                self.persist(&updated);
                self.invalidate_disk_cache();
            }
            Ok(status) => {
                let msg = {
                    let st = self.state.lock().unwrap();
                    let lines = st
                        .active
                        .as_ref()
                        .map(|a| a.last_lines.clone())
                        .unwrap_or_default();
                    let msg = last_meaningful_line(&lines);
                    if msg.is_empty() {
                        match status.code() {
                            Some(code) => format!("edit exit status {code}"),
                            None => status.to_string(),
                        }
                    } else {
                        msg
                    }
                };
                self.finish_edit_error(&job.id, &msg);
            }
            Err(err) => self.finish_edit_error(&job.id, &err.to_string()),
        }
        self.signal();
    }

    fn finish_edit_error(&self, id: &str, message: &str) {
        let edit_id = {
            let mut st = self.state.lock().unwrap();
            if let Some(job) = st.jobs.get_mut(id) {
                job.edit_state.clear();
                job.edit_request = None;
                job.edit_error = message.to_string();
                let edit_id = job.edit_id.clone();
                let j = job.clone();
                self.persist(&j);
                edit_id
            } else {
                String::new()
            }
        };
        // A pending journal means the swap may be half done: leave the backup for reconciliation.
        if !self.job_dir(id).join("edit.pending.json").is_file() {
            if !edit_id.is_empty() {
                let _ = fs::remove_dir_all(self.undo_root(id).join(edit_id));
            }
            if let Ok(entries) = fs::read_dir(self.job_dir(id)) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("song.edit.") || name.starts_with("checkpoint.edit.") {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
        }
    }

    // ---------- Checkpoints, clean and disk ----------

    pub fn clean_checkpoint(&self, id: &str) -> Result<i64, String> {
        let job = {
            let st = self.state.lock().unwrap();
            st.jobs.get(id).cloned().ok_or("job not found")?
        };
        if job.state == STATE_QUEUED || job.state == STATE_RUNNING || !job.edit_state.is_empty() {
            return Err("cannot clean a queued, running or editing job's checkpoint".into());
        }
        let path = self.checkpoint_path(id);
        if !file_exists(&path) {
            return Err("job has no checkpoint".into());
        }
        let mut freed = fs::metadata(&path).map(|m| m.len() as i64).unwrap_or(0);
        fs::remove_file(&path).map_err(|e| e.to_string())?;
        let undo = self.undo_root(id);
        if undo.is_dir() {
            freed += dir_size(&undo);
            fs::remove_dir_all(&undo).map_err(|e| e.to_string())?;
        }
        let _ = fs::remove_file(self.edits_path(id));
        let mut updated = job;
        updated.has_checkpoint = false;
        updated.checkpoint_bytes = 0;
        updated.edit_backup_bytes = 0;
        updated.edits.clear();
        updated.edit_state.clear();
        updated.edit_request = None;
        updated.dir_bytes = dir_size(&self.job_dir(id));
        self.invalidate_disk_cache();
        {
            let mut st = self.state.lock().unwrap();
            if let Some(cur) = st.jobs.get_mut(id) {
                *cur = updated.clone();
            }
            self.persist(&updated);
        }
        Ok(freed)
    }

    pub fn clean_all_checkpoints(&self) -> Result<(i32, i64), String> {
        let ids: Vec<String> = {
            let st = self.state.lock().unwrap();
            st.jobs
                .iter()
                .filter(|(_, j)| j.state != STATE_QUEUED && j.state != STATE_RUNNING)
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut count = 0i32;
        let mut freed = 0i64;
        for id in ids {
            let path = self.checkpoint_path(&id);
            if !file_exists(&path) {
                continue;
            }
            if let Ok(meta) = fs::metadata(&path) {
                freed += meta.len() as i64;
            }
            if fs::remove_file(&path).is_ok() {
                count += 1;
                let updated = {
                    let st = self.state.lock().unwrap();
                    st.jobs.get(&id).cloned()
                };
                if let Some(mut job) = updated {
                    job.has_checkpoint = false;
                    job.checkpoint_bytes = 0;
                    job.dir_bytes = dir_size(&self.job_dir(&id));
                    let mut st = self.state.lock().unwrap();
                    if let Some(cur) = st.jobs.get_mut(&id) {
                        *cur = job.clone();
                    }
                    self.persist(&job);
                }
            }
        }
        self.invalidate_disk_cache();
        Ok((count, freed))
    }

    fn invalidate_disk_cache(&self) {
        if let Ok(mut guard) = self.disk_cache.lock() {
            *guard = None;
        }
    }

    pub fn disk_usage(&self) -> DiskUsage {
        if let Ok(guard) = self.disk_cache.lock() {
            if let Some((at, cached)) = guard.as_ref() {
                if at.elapsed() < std::time::Duration::from_secs(2) {
                    return cached.clone();
                }
            }
        }
        let usage = self.compute_disk_usage();
        if let Ok(mut guard) = self.disk_cache.lock() {
            *guard = Some((Instant::now(), usage.clone()));
        }
        usage
    }

    fn compute_disk_usage(&self) -> DiskUsage {
        let total_bytes = fs2::total_space(&self.runs_dir).unwrap_or(0) as i64;
        let free_bytes = fs2::available_space(&self.runs_dir).unwrap_or(0) as i64;
        let mut categories = DiskCategories::default();
        let mut largest_jobs: Vec<DiskJob> = Vec::new();
        let jobs_root = self.runs_dir.join("jobs");
        let mut runs_bytes = 0i64;
        fn walk_dir(root: &Path, target: &mut DiskCategories, runs_total: &mut i64) {
            let mut stack = vec![(root.to_path_buf(), false)];
            while let Some((dir, in_undo)) = stack.pop() {
                let Ok(entries) = fs::read_dir(&dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    let Ok(ft) = entry.file_type() else { continue };
                    if ft.is_dir() {
                        let is_undo =
                            in_undo || path.file_name().and_then(|n| n.to_str()) == Some("undo");
                        stack.push((path, is_undo));
                        continue;
                    }
                    let Ok(md) = entry.metadata() else { continue };
                    let len = md.len() as i64;
                    *runs_total += len;
                    if in_undo {
                        target.edit_backups += len;
                        continue;
                    }
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    match name {
                        "checkpoint.npz" => target.checkpoints += len,
                        "run.log" => target.logs += len,
                        "stage1_tokens.json"
                        | "plan.json"
                        | "generation_manifest.json"
                        | "meta.json"
                        | "job.json"
                        | "plan_input.json"
                        | "score_input.json" => target.tokens_manifests += len,
                        "presets.json" => target.presets_other += len,
                        _ if ext == "wav"
                            || ext == "mp3"
                            || ext == "flac"
                            || name == "stream.f32" =>
                        {
                            target.audio += len
                        }
                        _ => target.presets_other += len,
                    }
                }
            }
        }
        if jobs_root.is_dir() {
            walk_dir(&jobs_root, &mut categories, &mut runs_bytes);
            if let Ok(entries) = fs::read_dir(&jobs_root) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if !path.is_dir() {
                        continue;
                    }
                    let id = entry.file_name().to_string_lossy().into_owned();
                    let bytes = dir_size(&path);
                    let cp = path.join("checkpoint.npz");
                    let checkpoint_bytes = fs::metadata(&cp).map(|m| m.len() as i64).unwrap_or(0);
                    let (state, has_audio, caption) = {
                        let st = self.state.lock().unwrap();
                        st.jobs
                            .get(&id)
                            .map(|j| {
                                (
                                    j.state.clone(),
                                    j.has_audio,
                                    if j.title.trim().is_empty() {
                                        j.caption.clone()
                                    } else {
                                        j.title.clone()
                                    },
                                )
                            })
                            .unwrap_or_else(|| ("unknown".into(), false, String::new()))
                    };
                    largest_jobs.push(DiskJob {
                        id,
                        caption,
                        bytes,
                        checkpoint_bytes,
                        state,
                        has_audio,
                    });
                }
            }
        }
        for extra in [
            self.runs_dir.join("presets.json"),
            self.runs_dir.join("single"),
        ] {
            if extra.is_file() {
                let len = fs::metadata(&extra).map(|m| m.len() as i64).unwrap_or(0);
                categories.presets_other += len;
                runs_bytes += len;
            } else if extra.is_dir() {
                walk_dir(&extra, &mut categories, &mut runs_bytes);
            }
        }
        largest_jobs.sort_by_key(|a| std::cmp::Reverse(a.bytes));
        let models = self
            .model_dirs
            .iter()
            .map(|dir| DiskModel {
                id: dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                bytes: dir_size(dir),
            })
            .collect();
        DiskUsage {
            path: self.runs_dir.to_string_lossy().into_owned(),
            total_bytes,
            free_bytes,
            runs_bytes,
            categories,
            models,
            largest_jobs,
        }
    }

    // ---------- GPU pause ----------

    pub fn pause_gpu(&self, cancel_active: bool) -> Result<String, String> {
        let active_id = {
            let mut st = self.state.lock().unwrap();
            st.gpu_paused = true;
            st.active
                .as_ref()
                .map(|a| a.job_id.clone())
                .unwrap_or_default()
        };
        if cancel_active && !active_id.is_empty() {
            self.cancel_job(&active_id)?;
        }
        Ok(active_id)
    }

    pub fn resume_gpu(&self) {
        self.state.lock().unwrap().gpu_paused = false;
        self.signal();
    }

    pub fn gpu_paused(&self) -> bool {
        self.state.lock().unwrap().gpu_paused
    }

    // ---------- Queue control ----------

    pub fn delete_job(&self, id: &str) -> Result<i64, String> {
        {
            let mut st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get(id) else {
                return Err("job not found".into());
            };
            if job.state == STATE_QUEUED || job.state == STATE_RUNNING || !job.edit_state.is_empty()
            {
                return Err("cancel the job or its edit before deleting it".into());
            }
            st.jobs.remove(id);
        }
        let freed = dir_size(&self.job_dir(id));
        fs::remove_dir_all(self.job_dir(id)).map_err(|e| e.to_string())?;
        self.invalidate_disk_cache();
        Ok(freed)
    }

    /// Renames the display title. The provenance record keeps the original caption.
    pub fn rename_job(&self, id: &str, title: &str) -> Result<JobDetail, String> {
        let title = title.trim();
        if title.is_empty() {
            return Err("title is required".into());
        }
        if title.chars().count() > 200 {
            return Err("title must be at most 200 characters".into());
        }
        {
            let mut st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get_mut(id) else {
                return Err("job not found".into());
            };
            if job.state == STATE_RUNNING {
                return Err("cannot rename a running song".into());
            }
            job.title = title.to_string();
            let snapshot = job.clone();
            self.persist(&snapshot);
        }
        self.get_job(id).ok_or_else(|| "job not found".into())
    }

    /// Deletes every finished job whose state is in `states`.
    /// Queued and running jobs are never deleted.
    pub fn bulk_delete(&self, states: &[String]) -> Result<(i64, i64), String> {
        let allowed = [STATE_COMPLETE, STATE_ERROR, STATE_CANCELLED];
        let wanted: Vec<&str> = states
            .iter()
            .map(|s| s.as_str())
            .filter(|s| allowed.contains(s))
            .collect();
        if wanted.is_empty() {
            return Err("states must name complete, error or cancelled jobs".into());
        }
        let ids: Vec<String> = {
            let st = self.state.lock().unwrap();
            st.jobs
                .values()
                .filter(|j| wanted.contains(&j.state.as_str()))
                .map(|j| j.id.clone())
                .collect()
        };
        let mut deleted = 0i64;
        let mut failed = 0i64;
        for id in ids {
            match self.delete_job(&id) {
                Ok(_) => deleted += 1,
                Err(_) => failed += 1,
            }
        }
        Ok((deleted, failed))
    }

    pub fn save_point(&self, id: &str) -> Result<(u64, f64), String> {
        let committed = {
            let st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get(id) else {
                return Err("job not found".into());
            };
            if job.state != STATE_RUNNING {
                return Err("job is not running".into());
            }
            if !job.streaming {
                return Err("job is not live streaming".into());
            }
            (job.committed_seconds.max(0.0) * 48_000.0).round() as u64
        };
        let available = fs::metadata(self.stream_path(id))
            .map(|m| m.len() / 8)
            .unwrap_or(0);
        let samples = committed.min(available);
        let frames = samples / 1920;
        let even = frames - frames % 2;
        let aligned = even * 1920;
        if aligned == 0 {
            return Err("no committed audio to save yet".into());
        }
        Ok((aligned, aligned as f64 / 48_000.0))
    }

    pub fn cancel_job(&self, id: &str) -> Result<(), String> {
        self.cancel_job_mode(id, "", None)
    }

    pub fn cancel_job_mode(
        &self,
        id: &str,
        mode: &str,
        save_at_samples: Option<i64>,
    ) -> Result<(), String> {
        let mode = mode.trim();
        if !matches!(mode, "" | "discard" | "save") {
            return Err("cancel mode must be discard or save".into());
        }
        let save_samples = if mode == "save" {
            let s = save_at_samples.ok_or("saveAtSamples is required for save cancel")?;
            if s <= 0 {
                return Err("saveAtSamples must be positive".into());
            }
            Some(s as u64)
        } else {
            None
        };
        let mut kill_pid: Option<i32> = None;
        {
            let mut st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get(id) else {
                return Err("job not found".into());
            };
            let (job_state, edit_running, edit_queued) = (
                job.state.clone(),
                job.edit_state == "running",
                job.edit_state == "queued",
            );
            if edit_queued {
                st.queue.retain(|q| q != id);
                if let Some(job) = st.jobs.get_mut(id) {
                    job.edit_state.clear();
                    job.edit_request = None;
                    job.edit_error = "cancelled".into();
                    let j = job.clone();
                    self.persist(&j);
                }
                return Ok(());
            }
            if job_state == STATE_QUEUED {
                st.queue.retain(|q| q != id);
                if let Some(job) = st.jobs.get_mut(id) {
                    job.state = STATE_CANCELLED.into();
                    job.stage = STAGE_DONE.into();
                    job.stage_index = 4;
                    job.stage_detail = "Cancelled".into();
                    job.error = "cancelled".into();
                    job.finished_at = now_rfc3339();
                    let j = job.clone();
                    self.persist(&j);
                }
                return Ok(());
            }
            if job_state == STATE_RUNNING {
                if let Some(run) = st.active.as_mut() {
                    if run.job_id == id {
                        run.cancel_requested = true;
                        if mode == "discard" {
                            run.cancel_discard = true;
                        } else if let Some(s) = save_samples {
                            run.cancel_save_at = Some(s);
                        }
                        kill_pid = run.pid;
                    }
                }
            }
            if edit_running {
                if let Some(run) = st.active.as_mut() {
                    if run.job_id == id {
                        run.cancel_requested = true;
                        run.cancel_discard = true;
                        kill_pid = run.pid;
                    }
                }
            }
            if kill_pid.is_none() {
                return Err("job is not queued or running".into());
            }
        }
        if let Some(samples) = save_samples {
            let path = self.output_dir(id).join("cancel_at.txt");
            fs::write(&path, samples.to_string())
                .map_err(|e| format!("cannot write save point: {e}"))?;
        }
        if let Some(pid) = kill_pid {
            #[cfg(unix)]
            {
                unsafe {
                    libc::kill(-pid, libc::SIGTERM);
                }
                let grace_secs = if save_samples.is_some() { 60 } else { 4 };
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(grace_secs)).await;
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                    }
                });
            }
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .spawn();
            }
            #[cfg(not(any(unix, windows)))]
            let _ = pid;
        }
        Ok(())
    }

    pub fn list_jobs(&self) -> Vec<Job> {
        let mut list: Vec<Job> = {
            let st = self.state.lock().unwrap();
            st.jobs.values().cloned().collect()
        };
        list.sort_by(|a, b| b.id.cmp(&a.id));
        for j in &mut list {
            fill_elapsed(j);
        }
        list
    }

    pub fn get_job(&self, id: &str) -> Option<JobDetail> {
        let mut snap = {
            let st = self.state.lock().unwrap();
            st.jobs.get(id).cloned()?
        };
        fill_elapsed(&mut snap);
        let tail = read_log_tail(&self.log_path(id), 200);
        Some(JobDetail {
            job: snap,
            log_tail: tail,
        })
    }

    pub fn state_snapshot(&self) -> (bool, String, usize) {
        let st = self.state.lock().unwrap();
        let active_id = st
            .active
            .as_ref()
            .map(|a| a.job_id.clone())
            .unwrap_or_default();
        (st.active.is_some(), active_id, st.queue.len())
    }

    pub fn queue(&self) -> QueueResponse {
        let st = self.state.lock().unwrap();
        let active = st
            .active
            .as_ref()
            .and_then(|a| st.jobs.get(&a.job_id).cloned())
            .map(|mut j| {
                fill_elapsed(&mut j);
                j
            });
        let pending = st
            .queue
            .iter()
            .filter_map(|id| st.jobs.get(id).cloned())
            .collect();
        QueueResponse {
            active,
            pending,
            concurrency: 1,
        }
    }

    pub fn song_path(&self, id: &str) -> Option<PathBuf> {
        {
            let st = self.state.lock().unwrap();
            if !st.jobs.contains_key(id) {
                return None;
            }
        }
        let p = self.output_dir(id).join("001").join("song.wav");
        if file_exists(&p) {
            Some(p)
        } else {
            None
        }
    }

    pub fn log_path_for(&self, id: &str) -> Option<PathBuf> {
        let st = self.state.lock().unwrap();
        if st.jobs.contains_key(id) {
            Some(self.log_path(id))
        } else {
            None
        }
    }

    pub fn plan_result(&self, id: &str) -> Option<PlanResult> {
        let plan = {
            let st = self.state.lock().unwrap();
            st.jobs.get(id)?.plan.clone()?
        };
        Some(PlanResult {
            job_id: id.to_string(),
            plan_text: plan.plan_text,
            caption: plan.caption,
            planned_caption: plan.planned_caption,
            bpm: plan.bpm,
            keyscale: plan.keyscale,
            timesignature: plan.timesignature,
            vocal_language: plan.vocal_language,
            duration_seconds: plan.duration_seconds,
            caption_source: plan.caption_source,
            user_caption: plan.user_caption,
            lyrics: plan.lyrics,
            lm_seed: plan.lm_seed,
            meta: plan.meta,
        })
    }

    // ---------- Presets ----------

    pub fn list_presets(&self) -> Vec<Preset> {
        let Ok(raw) = fs::read(&self.preset_path) else {
            return Vec::new();
        };
        serde_json::from_slice::<Vec<Preset>>(&raw).unwrap_or_default()
    }

    pub fn save_preset(&self, req: PresetRequest) -> Result<Vec<Preset>, String> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err("preset name is required".into());
        }
        if req.request.caption.trim().is_empty() {
            return Err("preset caption is required".into());
        }
        let _guard = self.state.lock().unwrap();
        let mut list = self.list_presets();
        list.retain(|p| p.name != name);
        list.insert(
            0,
            Preset {
                name,
                request: req.request,
            },
        );
        list.truncate(50);
        let mut raw = serde_json::to_vec_pretty(&list).map_err(|e| e.to_string())?;
        raw.push(b'\n');
        if let Some(parent) = self.preset_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = self.preset_path.with_extension("json.tmp");
        fs::write(&tmp, raw).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &self.preset_path).map_err(|e| e.to_string())?;
        Ok(list)
    }

    // ---------- Worker ----------

    async fn run_job(self: Arc<Self>, job: Job) {
        let out_dir = self.output_dir(&job.id);
        let (plan_only, plan_action, plan_text) = {
            let mut st = self.state.lock().unwrap();
            if let Some(cur) = st.jobs.get_mut(&job.id) {
                cur.state = STATE_RUNNING.into();
                cur.stage = STAGE_LOADING.into();
                cur.stage_index = 1;
                cur.started_at = now_rfc3339();
                cur.stage_detail = "Starting inference process...".into();
                let j = cur.clone();
                self.persist(&j);
            }
            let plan_text = job
                .plan
                .as_ref()
                .map(|p| p.plan_text.clone())
                .unwrap_or_default();
            (job.plan_only, job.plan_action.clone(), plan_text)
        };

        let log_path = self.log_path(&job.id);
        if let Some(parent) = log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let log_file = match fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
        {
            Ok(f) => f,
            Err(err) => {
                self.finish_with_error(&job.id, &format!("cannot create log file: {err}"));
                return;
            }
        };

        let mut args: Vec<String> = vec![
            self.script.to_string_lossy().into_owned(),
            "--model-dir".into(),
            job.model_path.clone(),
            "--output-dir".into(),
            out_dir.to_string_lossy().into_owned(),
            "--devices".into(),
            self.devices.clone(),
            "--caption".into(),
            job.caption.clone(),
            "--lyrics".into(),
            job.lyrics.clone(),
            "--lm-seed".into(),
            job.seed.to_string(),
            "--dit-seed".into(),
            job.dit_seed.to_string(),
            "--context".into(),
            job.context.to_string(),
            "--max-duration".into(),
            fmt_float(job.max_duration),
            "--max-music-tokens".into(),
            job.max_music_tokens.to_string(),
        ];
        let s = sampling_arg(&job.sampling);
        if !s.is_empty() {
            args.push("--sampling-json".into());
            args.push(s);
        }
        if plan_only {
            args.push("--plan-only".into());
            args.push("--plan-out".into());
            args.push(out_dir.join("plan.json").to_string_lossy().into_owned());
            args.push("--max-duration".into());
            args.push(fmt_float(job.max_duration));
            args.push(if job.use_plan {
                "--use-plan".into()
            } else {
                "--no-use-plan".into()
            });
        } else if plan_action == PLAN_ACTION_RENDER && !plan_text.is_empty() {
            let plan = job.plan.clone().unwrap_or_default();
            let plan_file = self.job_dir(&job.id).join("plan_input.json");
            let plan_input = json!({
                "plan_text": plan_text,
                "caption": job.caption.clone(),
                "lyrics": job.lyrics.clone(),
                "planned_caption": plan.planned_caption,
                "bpm": plan.bpm,
                "keyscale": plan.keyscale,
                "timesignature": plan.timesignature,
                "vocal_language": plan.vocal_language,
                "duration_seconds": plan.duration_seconds,
                "caption_source": plan.caption_source,
                "changed_fields": ["planned_caption", "bpm", "keyscale", "timesignature", "duration", "vocal_language"],
            });
            let raw = serde_json::to_vec_pretty(&plan_input).unwrap_or_default();
            if let Err(err) = fs::write(&plan_file, raw) {
                drop(log_file);
                self.finish_with_error(&job.id, &format!("cannot write plan input: {err}"));
                return;
            }
            args.extend([
                "--plan-input".into(),
                plan_file.to_string_lossy().into_owned(),
                "--dit-steps".into(),
                job.dit_steps.to_string(),
                "--dit-sampler".into(),
                job.dit_sampler.clone(),
                "--use-plan".into(),
                if job.score.is_empty() {
                    "--no-use-abc".into()
                } else {
                    "--use-abc".into()
                },
            ]);
        } else {
            args.extend([
                "--dit-steps".into(),
                job.dit_steps.to_string(),
                "--dit-sampler".into(),
                job.dit_sampler.clone(),
            ]);
            args.push(if job.use_plan {
                "--use-plan".into()
            } else {
                "--no-use-plan".into()
            });
            args.push(if job.use_abc {
                "--use-abc".into()
            } else {
                "--no-use-abc".into()
            });
            if let Some(t) = job.music_temperature {
                args.push("--music-temperature".into());
                args.push(fmt_float(t));
            }
            args.push("--max-abc-tokens".into());
            args.push(job.max_abc_tokens.to_string());
        }
        if !plan_only {
            args.push("--checkpoint-interval".into());
            args.push(fmt_float(job.checkpoint_interval_seconds));
            if job.streaming {
                args.push("--stream".into());
            }
            if !job.retake_of.is_empty() {
                args.push("--retake-from".into());
                args.push(self.job_dir(&job.retake_of).to_string_lossy().into_owned());
                if job.retake_kind == "score" {
                    args.push("--abc-prefix-file".into());
                    args.push(
                        self.job_dir(&job.id)
                            .join("abc_prefix.txt")
                            .to_string_lossy()
                            .into_owned(),
                    );
                } else {
                    args.push("--cut-seconds".into());
                    args.push(fmt_float(job.cut_seconds));
                }
            }
            if !job.score.is_empty() && job.retake_kind != "score" {
                let score_file = self.job_dir(&job.id).join("score_input.json");
                let payload = json!({
                    "score": job.score,
                    "semitones": job.score_semitones,
                    "octaves": job.score_octaves,
                });
                if let Err(err) = fs::write(
                    &score_file,
                    serde_json::to_vec_pretty(&payload).unwrap_or_default(),
                ) {
                    drop(log_file);
                    self.finish_with_error(&job.id, &format!("cannot write score input: {err}"));
                    return;
                }
                args.push("--score-input".into());
                args.push(score_file.to_string_lossy().into_owned());
            }
            if let Some(v) = job.dit_shift {
                args.push("--dit-shift".into());
                args.push(fmt_float(v));
            }
            if let Some(v) = job.loudness_target {
                args.push("--loudness-target".into());
                args.push(fmt_float(v));
            }
        }

        let mut cmd = TokioCommand::new(&self.python);
        cmd.args(&args);
        cmd.current_dir(&self.cwd);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("TRITON_DEFAULT_FP_FUSION", "1");
        match job.precision.as_str() {
            "fp32" => {
                cmd.env("ACEMUSIC_DECODER_HALF", "0");
            }
            "fp16" => {
                cmd.env("ACEMUSIC_DECODER_HALF", "1");
            }
            _ => {}
        }
        match job.offload_mode.as_str() {
            "low-vram" => {
                cmd.env("ACEMUSIC_LOW_VRAM", "1");
            }
            "resident" => {
                cmd.env("ACEMUSIC_LOW_VRAM", "0");
            }
            _ => {}
        }
        for flag in job.kernel_flags.split(',') {
            if let Some((name, value)) = flag.trim().split_once('=') {
                if allowed_kernel_flag(name) {
                    cmd.env(name, value);
                }
            }
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                drop(log_file);
                self.finish_with_error(&job.id, &format!("failed to start inference: {err}"));
                return;
            }
        };
        let pid = child.id().map(|p| p as i32);
        {
            let mut st = self.state.lock().unwrap();
            st.active = Some(ActiveRun {
                job_id: job.id.clone(),
                pid,
                ..Default::default()
            });
        }
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let sink = Arc::new(tokio::sync::Mutex::new((log_file, Vec::<String>::new())));
        let mut tasks = Vec::new();
        if let Some(out) = stdout {
            tasks.push(tokio::spawn(consume_lines(
                self.clone(),
                sink.clone(),
                job.id.clone(),
                out,
            )));
        }
        if let Some(err) = stderr {
            tasks.push(tokio::spawn(consume_lines(
                self.clone(),
                sink.clone(),
                job.id.clone(),
                err,
            )));
        }
        for t in tasks {
            let _ = t.await;
        }
        let wait_status = child.wait().await;
        // Flush and close the log file.
        drop(sink);

        let active_run = {
            let mut st = self.state.lock().unwrap();
            st.active.take()
        };
        let cancel_requested = active_run
            .as_ref()
            .map(|a| a.cancel_requested)
            .unwrap_or(false);
        let cancel_discard = active_run
            .as_ref()
            .map(|a| a.cancel_discard)
            .unwrap_or(false);
        let cancel_save_at = active_run.as_ref().and_then(|a| a.cancel_save_at);
        if cancel_requested {
            let _ = fs::remove_file(self.output_dir(&job.id).join("cancel_at.txt"));
            let snapshot = {
                let st = self.state.lock().unwrap();
                st.jobs.get(&job.id).cloned()
            };
            if let Some(mut snapshot) = snapshot {
                snapshot.state = STATE_CANCELLED.into();
                snapshot.stage = STAGE_DONE.into();
                snapshot.stage_index = 4;
                snapshot.error = "cancelled by user".into();
                snapshot.finished_at = now_rfc3339();
                if cancel_discard {
                    let _ = fs::remove_dir_all(self.output_dir(&job.id));
                    let _ = fs::remove_file(self.checkpoint_path(&job.id));
                    snapshot.stage_detail = "Cancelled (discarded)".into();
                    snapshot.committed_seconds = 0.0;
                    snapshot.duration_seconds = 0.0;
                    snapshot.stream_buffer_seconds = 0.0;
                    snapshot.music_tokens = 0;
                    snapshot.has_audio = false;
                    snapshot.has_tokens = false;
                    snapshot.has_checkpoint = false;
                    snapshot.checkpoint_bytes = 0;
                    self.refresh_artifacts(&mut snapshot);
                    snapshot.dir_bytes = dir_size(&self.job_dir(&job.id));
                } else if cancel_save_at.is_some() {
                    let wav = self.output_dir(&job.id).join("001").join("song.wav");
                    if file_exists(&wav) {
                        if let Ok(info) = crate::media::read_wav_header(&wav) {
                            let secs = info.frames as f64 / f64::from(info.sample_rate);
                            if secs > 0.0 {
                                snapshot.duration_seconds = secs;
                                snapshot.committed_seconds = secs;
                                snapshot.stream_buffer_seconds = secs;
                            }
                        }
                        if let Ok(raw) = fs::read(
                            self.output_dir(&job.id)
                                .join("001")
                                .join("stage1_tokens.json"),
                        ) {
                            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&raw) {
                                if let Some(arr) = v.get("music_tokens").and_then(|a| a.as_array())
                                {
                                    snapshot.music_tokens = arr.len() as i32;
                                }
                                snapshot.has_tokens = true;
                            }
                        }
                        snapshot.stage_detail = if snapshot.duration_seconds > 0.0 {
                            format!("Cancelled (saved {:.1}s)", snapshot.duration_seconds)
                        } else {
                            "Cancelled".into()
                        };
                        self.refresh_artifacts(&mut snapshot);
                    } else {
                        if let Some(boundary) = cancel_save_at {
                            let stream = self.stream_path(&job.id);
                            if let Ok(f) = fs::OpenOptions::new().write(true).open(&stream) {
                                let len = fs::metadata(&stream).map(|m| m.len()).unwrap_or(0);
                                let _ = f.set_len((boundary * 8).min(len));
                            }
                        }
                        snapshot.stage_detail = "Cancelled".into();
                        self.sync_partial_stream_stats(&mut snapshot);
                    }
                } else {
                    snapshot.stage_detail = "Cancelled".into();
                    self.sync_partial_stream_stats(&mut snapshot);
                }
                {
                    let mut st = self.state.lock().unwrap();
                    if let Some(cur) = st.jobs.get_mut(&job.id) {
                        *cur = snapshot.clone();
                    }
                    self.persist(&snapshot);
                }
                self.invalidate_disk_cache();
            }
            self.signal();
            return;
        }
        match wait_status {
            Ok(status) if status.success() => self.finish_complete(&job.id),
            Ok(status) => {
                let msg = {
                    let st = self.state.lock().unwrap();
                    let lines = st
                        .active
                        .as_ref()
                        .map(|a| a.last_lines.clone())
                        .unwrap_or_default();
                    let msg = last_meaningful_line(&lines);
                    if msg.is_empty() {
                        match status.code() {
                            Some(code) => format!("exit status {code}"),
                            None => status.to_string(),
                        }
                    } else {
                        msg
                    }
                };
                self.finish_with_error(&job.id, &msg);
            }
            Err(err) => self.finish_with_error(&job.id, &err.to_string()),
        }
        self.signal();
    }

    fn handle_log_line(&self, job_id: &str, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap();
        let Some(cur) = st.jobs.get_mut(job_id) else {
            return;
        };
        let mut changed = false;
        if let Some(entry) = parse_stream_line(trimmed) {
            if let Some(samples) = entry.get("committed_samples").and_then(|v| v.as_i64()) {
                let seconds = samples as f64 / 48_000.0;
                if seconds > cur.committed_seconds {
                    cur.committed_seconds = seconds;
                }
            }
            cur.streaming = true;
            cur.windows_rendered += 1;
            cur.stream_buffer_seconds = cur.committed_seconds;
            let dit = entry
                .get("dit_seconds")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let dec = entry
                .get("decoder_seconds")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            cur.dit_seconds += dit + dec;
            if cur.first_audio_seconds == 0.0 && cur.committed_seconds > 0.0 {
                if let Ok(t) = DateTime::parse_from_rfc3339(&cur.started_at) {
                    cur.first_audio_seconds =
                        (Utc::now() - t.with_timezone(&Utc)).num_milliseconds() as f64 / 1000.0;
                }
            }
            let ws = entry
                .get("window_start")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let we = entry
                .get("window_end")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            cur.stage = STAGE_RENDERING.into();
            cur.stage_index = 3;
            cur.stage_detail = format!(
                "Streaming audio: {:.1}s committed · window {}–{} (DiT {:.1}s + decode {:.1}s)",
                cur.committed_seconds, ws, we, dit, dec
            );
            changed = true;
        } else if trimmed.contains("Worker cuda") && trimmed.contains("CUDA Graph") {
            cur.stage = STAGE_LOADING.into();
            cur.stage_index = 1;
            cur.stage_detail = "Language model CUDA graph captured".into();
            changed = true;
        } else if trimmed.contains("Initialized")
            && trimmed.contains("batched")
            && trimmed.contains("workers")
        {
            cur.stage = STAGE_SAMPLING.into();
            cur.stage_index = 2;
            cur.stage_detail = "Writing music tokens (BF16 looped LM)".into();
            if let Ok(t) = DateTime::parse_from_rfc3339(&cur.started_at) {
                cur.load_seconds =
                    (Utc::now() - t.with_timezone(&Utc)).num_milliseconds() as f64 / 1000.0;
            }
            changed = true;
        } else if let Some(mm) = re_lm_complete().captures(trimmed) {
            if let Some(v) = mm.get(1).and_then(|c| c.as_str().parse::<f64>().ok()) {
                cur.lm_seconds = v;
            }
            cur.stage = STAGE_RENDERING.into();
            cur.stage_index = 3;
            cur.stage_detail = "Loading DiT + audio decoder...".into();
            changed = true;
        } else if let Some(mm) = re_plan_seconds().captures(trimmed) {
            if let Some(v) = mm.get(1).and_then(|c| c.as_str().parse::<f64>().ok()) {
                cur.lm_seconds = v;
            }
            cur.stage_detail = "Plan written".into();
            changed = true;
        } else if trimmed.contains("Initialized") && trimmed.contains("DiT+AudioDecoder") {
            cur.stage = STAGE_RENDERING.into();
            cur.stage_index = 3;
            cur.stage_detail = format!("Rendering audio ({}-step DiT + decoder)", cur.dit_steps);
            changed = true;
        } else if trimmed.contains("[ACE-FastInfer-S2]") {
            cur.stage = STAGE_RENDERING.into();
            cur.stage_index = 3;
            cur.stage_detail = "Finalizing mastered 24-bit WAV...".into();
            changed = true;
        } else if let Some(mm) = re_dit_seconds().captures(trimmed) {
            if let Some(v) = mm.get(1).and_then(|c| c.as_str().parse::<f64>().ok()) {
                cur.dit_seconds = v;
            }
            cur.stage_detail = "Audio complete".into();
            changed = true;
        } else if trimmed.contains("Cached LM tokens loaded") {
            cur.stage = STAGE_RENDERING.into();
            cur.stage_index = 3;
            cur.stage_detail = "Using cached LM tokens".into();
            changed = true;
        }
        if changed {
            let j = cur.clone();
            self.persist(&j);
        }
    }

    fn finish_with_error(&self, job_id: &str, msg: &str) {
        let mut snapshot = {
            let st = self.state.lock().unwrap();
            let Some(cur) = st.jobs.get(job_id) else {
                return;
            };
            cur.clone()
        };
        snapshot.state = STATE_ERROR.into();
        snapshot.stage = STAGE_DONE.into();
        snapshot.stage_index = 4;
        snapshot.stage_detail = "Failed".into();
        snapshot.error = msg.to_string();
        snapshot.finished_at = now_rfc3339();
        self.sync_partial_stream_stats(&mut snapshot);
        {
            let mut st = self.state.lock().unwrap();
            if let Some(cur) = st.jobs.get_mut(job_id) {
                *cur = snapshot.clone();
            }
            self.persist(&snapshot);
        }
        self.invalidate_disk_cache();
    }

    fn finish_complete(&self, job_id: &str) {
        let out_dir = self.output_dir(job_id);
        let mf: ManifestFile = fs::read(out_dir.join("generation_manifest.json"))
            .ok()
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .unwrap_or_default();
        let plan_only = {
            let st = self.state.lock().unwrap();
            st.jobs.get(job_id).map(|j| j.plan_only).unwrap_or(false)
        };
        if plan_only {
            self.finish_plan(job_id);
            return;
        }
        let mut st = self.state.lock().unwrap();
        let Some(cur) = st.jobs.get_mut(job_id) else {
            return;
        };
        cur.error = String::new();
        cur.finished_at = now_rfc3339();
        cur.lm_seconds = mf.lm_seconds;
        cur.dit_seconds = mf.dit_seconds;
        cur.total_seconds = mf.total_seconds;
        if mf.streaming {
            cur.streaming = true;
            if mf.windows > 0 {
                cur.windows_rendered = mf.windows;
            }
            if let Some(v) = mf.first_audio_seconds {
                cur.first_audio_seconds = v;
            }
        }
        if let Some(ex) = &mf.executed {
            let warnings = ex.warnings.clone().unwrap_or_default();
            cur.executed = Some(ExecutedParams {
                model_path: ex.model_path.clone(),
                lm_seed: ex.lm_seed,
                dit_seed: ex.dit_seed,
                sampler: ex.sampler.clone(),
                steps: ex.steps,
                max_duration_s: ex.max_duration_s,
                actual_duration_s: ex.actual_duration_s,
                plan_source: ex.plan_source.clone(),
                tokens: ex.tokens,
                timings_ms: ex.timings_ms.clone(),
                gain: ex.gain,
                lufs: ex.lufs,
                loudness_target: ex.loudness_target_lufs,
                gpu_mem_peak_mb: ex.gpu_mem_peak_mb,
                warnings,
                caption: ex.caption.clone(),
                planned_caption: ex.planned_caption.clone(),
                bpm: ex.bpm,
                keyscale: ex.keyscale.clone(),
                timesignature: ex.timesignature.clone(),
                vocal_language: ex.vocal_language.clone(),
                planned_duration_s: ex.planned_duration_s,
                guidance: ex.guidance,
                shift: ex.shift,
                context: ex.context,
                max_music_tokens: ex.max_music_tokens,
                use_plan: ex.use_plan,
                use_abc: ex.use_abc,
                max_abc_tokens: ex.max_abc_tokens,
                sampling: ex.sampling.clone(),
                runtime: ex.runtime.clone(),
                cached_tokens: ex.cached_tokens,
                gdn_backend: ex.gdn_backend.clone(),
                conv_backend: ex.conv_backend.clone(),
                nfe: ex.nfe.unwrap_or(0),
                ..Default::default()
            });
            cur.music_tokens = ex.tokens;
            cur.max_abc_tokens = ex.max_abc_tokens;
            cur.duration_seconds = ex.actual_duration_s;
            cur.committed_seconds = ex.actual_duration_s;
            cur.stream_buffer_seconds = cur.committed_seconds;
            cur.lufs = ex.lufs;
            cur.wav_gain = ex.gain;
            // The displayed caption/parameters now come from the immutable executed record.
            cur.caption = ex.caption.clone();
            let mut cond = Condition {
                caption: ex.caption.clone(),
                lyrics: cur.lyrics.clone(),
                duration_seconds: ex.actual_duration_s,
                bpm: ex.bpm.unwrap_or(0),
                timesignature: ex.timesignature.clone(),
                keyscale: ex.keyscale.clone(),
                vocal_language: ex.vocal_language.clone(),
                caption_source: ex.plan_source.clone(),
            };
            if let Some(bpm) = ex.bpm {
                cond.bpm = bpm;
            }
            cur.condition = Some(cond);
            if cur.plan.is_none() && !ex.planned_caption.is_empty() {
                cur.plan = Some(PlanInfo {
                    caption: ex.caption.clone(),
                    planned_caption: ex.planned_caption.clone(),
                    bpm: ex.bpm,
                    keyscale: ex.keyscale.clone(),
                    timesignature: ex.timesignature.clone(),
                    vocal_language: ex.vocal_language.clone(),
                    duration_seconds: ex.planned_duration_s,
                    caption_source: ex.plan_source.clone(),
                    lyrics: cur.lyrics.clone(),
                    ..Default::default()
                });
            }
        } else if let Some(it) = mf.items.first() {
            cur.music_tokens = it.music_tokens;
            cur.duration_seconds = it.duration_seconds;
            cur.wav_gain = it.wav_gain;
            cur.condition = Some(it.condition.clone());
        }
        let mut cur_clone = cur.clone();
        drop(st);
        self.refresh_artifacts(&mut cur_clone);
        let mut st = self.state.lock().unwrap();
        let Some(cur) = st.jobs.get_mut(job_id) else {
            return;
        };
        cur.has_audio = cur_clone.has_audio;
        cur.has_tokens = cur_clone.has_tokens;
        cur.has_plan = cur_clone.has_plan;
        cur.has_checkpoint = cur_clone.has_checkpoint;
        cur.checkpoint_bytes = cur_clone.checkpoint_bytes;
        cur.dir_bytes = cur_clone.dir_bytes;
        if cur.committed_seconds == 0.0 {
            cur.committed_seconds = cur.duration_seconds;
            cur.stream_buffer_seconds = cur.committed_seconds;
        }
        if !cur.has_audio {
            cur.state = STATE_ERROR.into();
            cur.stage_detail = "Failed".into();
            cur.error = "inference exited without producing song.wav".into();
        } else {
            cur.state = STATE_COMPLETE.into();
            cur.stage = STAGE_DONE.into();
            cur.stage_index = 4;
            cur.stage_detail = "Ready".into();
        }
        let j = cur.clone();
        self.persist(&j);
        drop(st);
        self.invalidate_disk_cache();
    }

    fn finish_plan(&self, job_id: &str) {
        let raw = fs::read(self.output_dir(job_id).join("plan.json"));
        let parsed: Result<PlanFile, String> = match raw {
            Ok(raw) => serde_json::from_slice(&raw).map_err(|e| e.to_string()),
            Err(err) => Err(err.to_string()),
        };
        let mut st = self.state.lock().unwrap();
        let Some(cur) = st.jobs.get_mut(job_id) else {
            return;
        };
        cur.finished_at = now_rfc3339();
        match parsed {
            Err(err) => {
                cur.state = STATE_ERROR.into();
                cur.stage = STAGE_DONE.into();
                cur.stage_index = 4;
                cur.stage_detail = "Failed".into();
                cur.error = format!("plan was not written: {err}");
            }
            Ok(pf) => {
                cur.state = STATE_COMPLETE.into();
                cur.stage = STAGE_DONE.into();
                cur.stage_index = 4;
                cur.stage_detail = "Plan ready".into();
                cur.error = String::new();
                cur.plan = Some(PlanInfo {
                    plan_text: pf.plan_text,
                    caption: pf.caption,
                    planned_caption: pf.planned_caption,
                    bpm: pf.bpm,
                    keyscale: pf.keyscale,
                    timesignature: pf.timesignature,
                    vocal_language: pf.vocal_language,
                    duration_seconds: pf.duration_seconds,
                    caption_source: pf.caption_source,
                    user_caption: pf.user_caption,
                    lyrics: pf.lyrics,
                    lm_seed: pf.lm_seed,
                    meta: pf.meta,
                });
                cur.has_plan = true;
            }
        }
        let j = cur.clone();
        self.persist(&j);
    }
}

async fn consume_lines<R>(
    mgr: Arc<Manager>,
    sink: Arc<tokio::sync::Mutex<(fs::File, Vec<String>)>>,
    job_id: String,
    reader: R,
) where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut lines = TokioBufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        {
            let mut guard = sink.lock().await;
            let (file, last) = &mut *guard;
            let _ = writeln!(file, "{line}");
            last.push(line.clone());
            if last.len() > 12 {
                let cut = last.len() - 12;
                last.drain(0..cut);
            }
        }
        {
            let mut st = mgr.state.lock().unwrap();
            if let Some(run) = st.active.as_mut() {
                run.last_lines.push(line.clone());
                if run.last_lines.len() > 12 {
                    let cut = run.last_lines.len() - 12;
                    run.last_lines.drain(0..cut);
                }
            }
        }
        mgr.handle_log_line(&job_id, &line);
    }
}

fn last_meaningful_line(lines: &[String]) -> String {
    for line in lines.iter().rev() {
        let s = line.trim();
        if s.is_empty() || s.starts_with("warn_once") {
            continue;
        }
        return if s.len() > 300 {
            s[..300].to_string()
        } else {
            s.to_string()
        };
    }
    String::new()
}

fn parse_stream_line(trimmed: &str) -> Option<serde_json::Value> {
    let pos = trimmed.find("[ACE-Stream]")?;
    serde_json::from_str::<serde_json::Value>(trimmed[pos + "[ACE-Stream]".len()..].trim()).ok()
}

fn re_lm_complete() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r"Stage 1 LM complete: \d+ songs in ([0-9.]+)s").unwrap())
}

fn re_plan_seconds() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r"Plan complete: \d+ plans? in ([0-9.]+)s").unwrap())
}

fn re_dit_seconds() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r"Stage 2 DiT\+Dec complete: \d+ WAVs in ([0-9.]+)s").unwrap())
}

/// Formats a float like Go's strconv.FormatFloat(v, 'f', -1, 64).
pub fn fmt_float(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_runs(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("kb-mgr-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_manager(runs: &Path, experimental: bool) -> Manager {
        Manager::new(
            runs.to_path_buf(),
            vec![runs.join("models")],
            PathBuf::from("/usr/bin/false"),
            "cuda:0".into(),
            runs.to_path_buf(),
            experimental,
        )
    }

    fn done_job(id: &str, runs: &Path) -> Job {
        let mut job = Job {
            id: id.to_string(),
            state: STATE_COMPLETE.into(),
            stage: STAGE_DONE.into(),
            stage_detail: "Ready".into(),
            caption: "test song".into(),
            lyrics: "[Verse 1]
la la"
                .into(),
            seed: 42,
            dit_seed: 43,
            dit_steps: 15,
            dit_sampler: "ab3".into(),
            context: 10240,
            max_duration: 120.0,
            max_music_tokens: 3000,
            max_abc_tokens: 8192,
            use_plan: true,
            use_abc: false,
            checkpoint_interval_seconds: 5.0,
            duration_seconds: 10.0,
            committed_seconds: 10.0,
            streaming: true,
            created_at: now_rfc3339(),
            ..Default::default()
        };
        let _ = runs;
        let out = runs.join("jobs").join(id).join("output").join("001");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("song.wav"), b"wavbytes").unwrap();
        fs::write(
            runs.join("jobs").join(id).join("checkpoint.npz"),
            vec![7u8; 128],
        )
        .unwrap();
        job.has_audio = true;
        job.has_checkpoint = true;
        job.checkpoint_bytes = 128;
        job
    }

    fn tiny_wav() -> Vec<u8> {
        let data = vec![0u8; 48_000];
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&48_000u32.to_le_bytes());
        out.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    #[test]
    fn replace_segment_queues_one_edit_and_validates() {
        let runs = temp_runs("replace");
        let mgr = test_manager(&runs, false);
        let job = done_job("job-edit", &runs);
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job.clone());
        }
        let request = || ReplaceSegmentRequest {
            start_seconds: 1.0,
            end_seconds: 4.0,
            ..Default::default()
        };
        assert!(mgr.replace_segment("missing", request()).is_err());
        let mut bad = request();
        bad.end_seconds = 0.5;
        assert!(mgr.replace_segment("job-edit", bad).is_err());
        let mut past = request();
        past.end_seconds = 20.0;
        assert!(mgr.replace_segment("job-edit", past).is_err());
        let mut bad_fade = request();
        bad_fade.repaint_wav_crossfade = Some(3.0);
        assert!(mgr.replace_segment("job-edit", bad_fade).is_err());
        let queued = mgr
            .replace_segment("job-edit", request())
            .expect("queue edit");
        assert_eq!(queued.edit_state, "queued");
        assert!(mgr.replace_segment("job-edit", request()).is_err());
        {
            let st = mgr.state.lock().unwrap();
            assert_eq!(st.queue.len(), 1);
            assert_eq!(st.jobs["job-edit"].state, STATE_COMPLETE);
        }
        mgr.cancel_job_mode("job-edit", "discard", None)
            .expect("cancel queued edit");
        {
            let st = mgr.state.lock().unwrap();
            assert!(st.queue.is_empty());
            assert!(st.jobs["job-edit"].edit_state.is_empty());
            assert_eq!(st.jobs["job-edit"].edit_error, "cancelled");
        }
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn undo_edit_restores_backup_and_marks_history() {
        let runs = temp_runs("undo");
        let mgr = test_manager(&runs, false);
        let job = done_job("job-undo", &runs);
        let job_dir = runs.join("jobs").join("job-undo");
        let out = job_dir.join("output").join("001");
        fs::write(out.join("song.wav"), tiny_wav()).unwrap();
        let backup = job_dir.join("undo").join("edit-1");
        fs::create_dir_all(&backup).unwrap();
        fs::write(backup.join("song.wav"), tiny_wav()).unwrap();
        fs::write(backup.join("checkpoint.npz"), vec![9u8; 64]).unwrap();
        fs::write(
            job_dir.join("edits.json"),
            serde_json::to_vec(&json!([{
                "editId": "edit-1",
                "engine": "flash-native-repaint",
                "startSeconds": 1.0,
                "endSeconds": 2.0,
                "undone": false
            }]))
            .unwrap(),
        )
        .unwrap();
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job);
        }
        assert!(mgr.undo_edit("job-undo").is_err() == false);
        assert_eq!(
            fs::read(job_dir.join("checkpoint.npz")).unwrap(),
            vec![9u8; 64]
        );
        let updated = mgr.undo_edit("job-undo");
        assert!(updated.is_err(), "second undo must have nothing left");
        let history: Vec<serde_json::Value> =
            serde_json::from_slice(&fs::read(job_dir.join("edits.json")).unwrap()).unwrap();
        assert_eq!(history[0]["undone"], json!(true));
        let st = mgr.state.lock().unwrap();
        assert!(st.jobs["job-undo"].edits[0].undone);
        assert!(st.jobs["job-undo"].edit_backup_bytes > 0);
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn clean_checkpoint_frees_undo_backups() {
        let runs = temp_runs("cleanundo");
        let mgr = test_manager(&runs, false);
        let job = done_job("job-cleanundo", &runs);
        let job_dir = runs.join("jobs").join("job-cleanundo");
        let backup = job_dir.join("undo").join("edit-1");
        fs::create_dir_all(&backup).unwrap();
        fs::write(backup.join("song.wav"), tiny_wav()).unwrap();
        fs::write(backup.join("checkpoint.npz"), vec![3u8; 32]).unwrap();
        let backup_bytes = dir_size(&backup);
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert(job.id.clone(), job);
        }
        let freed = mgr.clean_checkpoint("job-cleanundo").expect("clean");
        assert!(!backup.exists());
        assert!(freed >= backup_bytes + 128);
        let st = mgr.state.lock().unwrap();
        let cleaned = &st.jobs["job-cleanundo"];
        assert_eq!(cleaned.edit_backup_bytes, 0);
        assert!(cleaned.edits.is_empty());
        assert!(!cleaned.has_checkpoint);
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn pending_edit_journal_restores_backup() {
        let runs = temp_runs("journal");
        let mgr = test_manager(&runs, false);
        let job_dir = runs.join("jobs").join("job-crash");
        let out = job_dir.join("output").join("001");
        fs::create_dir_all(&out).unwrap();
        let backup = job_dir.join("undo").join("edit-9");
        fs::create_dir_all(&backup).unwrap();
        fs::write(backup.join("song.wav"), tiny_wav()).unwrap();
        fs::write(backup.join("checkpoint.npz"), b"backup-checkpoint").unwrap();
        let wav = out.join("song.wav");
        let checkpoint = job_dir.join("checkpoint.npz");
        fs::write(&wav, b"new-audio").unwrap();
        fs::write(&checkpoint, b"new-checkpoint").unwrap();
        let wav_tmp = job_dir.join("song.edit.1.wav");
        fs::write(&wav_tmp, b"tmp").unwrap();
        fs::write(
            job_dir.join("edit.pending.json"),
            serde_json::to_vec(&json!({
                "backup": backup.to_string_lossy(),
                "wav": wav.to_string_lossy(),
                "checkpoint": checkpoint.to_string_lossy(),
                "wavTmp": wav_tmp.to_string_lossy(),
                "checkpointTmp": job_dir.join("checkpoint.edit.1.npz").to_string_lossy(),
            }))
            .unwrap(),
        )
        .unwrap();
        mgr.reconcile_pending_edit(&job_dir);
        assert_eq!(fs::read(&checkpoint).unwrap(), b"backup-checkpoint");
        assert_eq!(fs::read(&wav).unwrap(), tiny_wav());
        assert!(!wav_tmp.exists());
        assert!(!job_dir.join("edit.pending.json").exists());
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn job_json_uses_camel_case_streaming_fields() {
        let job = Job {
            streaming: true,
            committed_seconds: 1.5,
            windows_rendered: 2,
            first_audio_seconds: 3.25,
            stream_buffer_seconds: 1.5,
            has_checkpoint: true,
            checkpoint_bytes: 4096,
            dir_bytes: 8192,
            retake_of: "parent".into(),
            cut_seconds: 1.2,
            cut_frame: 30,
            retake_kind: "audio".into(),
            checkpoint_interval_seconds: 0.5,
            experimental: true,
            score: "K:C\nCDEF|".into(),
            score_semitones: 2,
            score_octaves: -1,
            ..Default::default()
        };
        let value = serde_json::to_value(&job).expect("serialize job");
        for key in [
            "streaming",
            "committedSeconds",
            "windowsRendered",
            "firstAudioSeconds",
            "streamBufferSeconds",
            "hasCheckpoint",
            "checkpointBytes",
            "dirBytes",
            "retakeOf",
            "cutSeconds",
            "cutFrame",
            "retakeKind",
            "checkpointIntervalSeconds",
            "experimental",
            "score",
            "scoreSemitones",
            "scoreOctaves",
        ] {
            assert!(value.get(key).is_some(), "missing field {key}");
        }
        let legacy: Job = serde_json::from_str("{\"caption\":\"old\"}").expect("legacy defaults");
        assert!(!legacy.streaming);
        assert_eq!(legacy.committed_seconds, 0.0);
        assert_eq!(legacy.checkpoint_interval_seconds, 0.0);
    }

    #[test]
    fn checkpoint_interval_defaults_to_5s_and_accepts_subsecond() {
        assert_eq!(validate_checkpoint_interval(None), Ok(5.0));
        assert_eq!(validate_checkpoint_interval(Some(5.0)), Ok(5.0));
        assert_eq!(validate_checkpoint_interval(Some(0.25)), Ok(0.25));
        assert!(validate_checkpoint_interval(Some(0.0)).is_err());
        assert!(validate_checkpoint_interval(Some(-1.0)).is_err());
        assert!(validate_checkpoint_interval(Some(5000.0)).is_err());
        assert!(validate_checkpoint_interval(Some(f64::NAN)).is_err());
    }

    #[test]
    fn score_validation_requires_header_and_bars() {
        assert!(validate_score_text("X:1\nT:t\nK:C\nCDEF GABC |").is_ok());
        assert!(validate_score_text("X:1\nK:C\n").is_err());
        assert!(validate_score_text("CDEF|").is_err());
        assert!(score_prefix_boundary("K:C\nCDEF GABC |"));
        assert!(score_prefix_boundary("K:C"));
        assert!(!score_prefix_boundary("K:C\nCDEF G"));
    }

    #[test]
    fn stream_log_lines_update_monotonically() {
        let runs = temp_runs("streamlog");
        let mgr = test_manager(&runs, false);
        let mut job = done_job("job-stream", &runs);
        job.committed_seconds = 0.0;
        job.windows_rendered = 0;
        job.dit_seconds = 0.0;
        job.streaming = false;
        fs::create_dir_all(mgr.job_dir("job-stream")).unwrap();
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("job-stream".into(), job);
        }
        mgr.handle_log_line(
            "job-stream",
            "[ACE-Stream] {\"window_start\":0,\"window_end\":512,\"locked\":0,\"redo\":0,\"final\":false,\"committed_samples\":24576,\"dit_seconds\":2.5,\"decoder_seconds\":0.5}",
        );
        {
            let st = mgr.state.lock().unwrap();
            let j = st.jobs.get("job-stream").unwrap();
            assert!(j.streaming);
            assert_eq!(j.windows_rendered, 1);
            assert!((j.committed_seconds - 0.512).abs() < 1e-9);
            assert!((j.first_audio_seconds - 0.0).abs() < 1e-9);
            assert!((j.dit_seconds - 3.0).abs() < 1e-9);
            assert!(j.stage_detail.contains("Streaming audio"));
        }
        mgr.handle_log_line(
            "job-stream",
            "[ACE-Stream] {\"window_start\":0,\"window_end\":256,\"committed_samples\":8192,\"dit_seconds\":1.0,\"decoder_seconds\":0.2}",
        );
        {
            let st = mgr.state.lock().unwrap();
            let j = st.jobs.get("job-stream").unwrap();
            assert!((j.committed_seconds - 0.512).abs() < 1e-9);
            assert_eq!(j.windows_rendered, 2);
            assert!((j.dit_seconds - 4.2).abs() < 1e-9);
        }
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn retake_audio_creates_child_and_score_is_gated() {
        let runs = temp_runs("retake");
        let mgr = test_manager(&runs, false);
        let parent = done_job("parent-1", &runs);
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("parent-1".into(), parent);
        }
        let child = mgr
            .retake_job(
                "parent-1",
                RetakeRequest {
                    cut_seconds: Some(1.0),
                    seed: Some(77),
                    abc_prefix: String::new(),
                },
            )
            .expect("audio retake");
        assert_eq!(child.retake_of, "parent-1");
        assert_eq!(child.retake_kind, "audio");
        assert_eq!(child.cut_frame, 24);
        assert!((child.cut_seconds - 0.96).abs() < 1e-9);
        assert!(child.streaming);
        assert_eq!(child.seed, 77);
        assert_eq!(child.checkpoint_interval_seconds, 5.0);
        assert!(mgr.job_dir("parent-1").join("checkpoint.npz").is_file());
        let score_err = mgr
            .retake_job(
                "parent-1",
                RetakeRequest {
                    cut_seconds: None,
                    seed: None,
                    abc_prefix: "K:C".into(),
                },
            )
            .expect_err("score edit gated");
        assert!(score_err.contains("experimental"));
        let past = mgr
            .retake_job(
                "parent-1",
                RetakeRequest {
                    cut_seconds: Some(99.0),
                    seed: None,
                    abc_prefix: String::new(),
                },
            )
            .expect_err("cut past committed");
        assert!(past.contains("committed"));
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn retake_score_requires_prefix_boundary_and_parent_score() {
        let runs = temp_runs("score");
        let mgr = test_manager(&runs, true);
        let mut parent = done_job("parent-2", &runs);
        parent.use_abc = true;
        fs::write(
            runs.join("jobs")
                .join("parent-2")
                .join("output")
                .join("001")
                .join("stage1_tokens.json"),
            br#"{"abc":"X:1\nK:C\nCDEF GABC |"}"#,
        )
        .unwrap();
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("parent-2".into(), parent);
        }
        let err = mgr
            .retake_job(
                "parent-2",
                RetakeRequest {
                    cut_seconds: None,
                    seed: None,
                    abc_prefix: "X:1\nK:C\nCDEF G".into(),
                },
            )
            .expect_err("not a bar boundary");
        assert!(err.contains("bar boundary"));
        let child = mgr
            .retake_job(
                "parent-2",
                RetakeRequest {
                    cut_seconds: None,
                    seed: None,
                    abc_prefix: "X:1\nK:C\nCDEF GABC |".into(),
                },
            )
            .expect("score retake");
        assert_eq!(child.retake_kind, "score");
        assert!(child.experimental);
        assert!(mgr.job_dir(&child.id).join("abc_prefix.txt").is_file());
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn save_point_snaps_to_even_stream_frames() {
        let runs = temp_runs("savepoint");
        let mgr = test_manager(&runs, false);
        let mut job = done_job("job-live", &runs);
        job.state = STATE_RUNNING.into();
        job.streaming = true;
        job.committed_seconds = 0.5;
        let stream = mgr.stream_path("job-live");
        fs::write(&stream, vec![0u8; 60_000 * 8]).unwrap();
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("job-live".into(), job);
        }
        let (samples, seconds) = mgr.save_point("job-live").expect("save point");
        assert_eq!(samples, 23_040);
        assert!((seconds - 0.48).abs() < 1e-9);
        assert!(mgr.cancel_job_mode("job-live", "bogus", None).is_err());
        assert!(mgr.cancel_job_mode("job-live", "save", None).is_err());
        assert!(mgr.cancel_job_mode("job-live", "save", Some(0)).is_err());
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn disk_lists_all_jobs_with_titles() {
        let runs = temp_runs("diskall");
        let mgr = test_manager(&runs, false);
        {
            let mut st = mgr.state.lock().unwrap();
            for i in 0..12 {
                let id = format!("job-{i:02}");
                let mut job = done_job(&id, &runs);
                job.caption = format!("caption {i}");
                if i % 2 == 0 {
                    job.title = format!("Title {i}");
                }
                st.jobs.insert(id, job);
            }
        }
        let usage = mgr.disk_usage();
        assert_eq!(usage.largest_jobs.len(), 12);
        let titled = usage
            .largest_jobs
            .iter()
            .find(|j| j.id == "job-02")
            .unwrap();
        assert_eq!(titled.caption, "Title 2");
        let untitled = usage
            .largest_jobs
            .iter()
            .find(|j| j.id == "job-03")
            .unwrap();
        assert_eq!(untitled.caption, "caption 3");
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn clean_checkpoint_delete_and_disk_usage() {
        let runs = temp_runs("disk");
        let mgr = test_manager(&runs, false);
        let a = done_job("job-a", &runs);
        let b = done_job("job-b", &runs);
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("job-a".into(), a);
            st.jobs.insert("job-b".into(), b);
        }
        let freed = mgr.clean_checkpoint("job-a").expect("clean checkpoint");
        assert_eq!(freed, 128);
        assert!(!mgr.job_dir("job-a").join("checkpoint.npz").exists());
        assert!(mgr.job_dir("job-a").join("output").is_dir());
        {
            let st = mgr.state.lock().unwrap();
            let j = st.jobs.get("job-a").unwrap();
            assert!(!j.has_checkpoint);
            assert_eq!(j.checkpoint_bytes, 0);
        }
        let _ = mgr.disk_usage();
        let (count, freed_all) = mgr.clean_all_checkpoints().expect("clean all");
        assert_eq!(count, 1);
        assert_eq!(freed_all, 128);
        let usage = mgr.disk_usage();
        assert!(usage.runs_bytes > 0);
        assert_eq!(usage.categories.checkpoints, 0);
        assert_eq!(usage.largest_jobs.len(), 2);
        let deleted = mgr.delete_job("job-b").expect("delete job");
        assert!(deleted > 0);
        assert!(!mgr.job_dir("job-b").exists());
        let after = mgr.disk_usage();
        assert_eq!(after.largest_jobs.len(), 1);
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn streaming_manifest_with_null_nfe_populates_job_metadata() {
        let runs = temp_runs("manifest");
        let mgr = test_manager(&runs, false);
        let id = "job-manifest";
        let out_dir = runs.join("jobs").join(id).join("output");
        let song_dir = out_dir.join("001");
        fs::create_dir_all(&song_dir).unwrap();
        fs::write(song_dir.join("song.wav"), b"wavbytes").unwrap();
        fs::write(
            runs.join("jobs").join(id).join("checkpoint.npz"),
            vec![1u8; 64],
        )
        .unwrap();
        let manifest = r#"{
            "lm_seconds": 35.4,
            "dit_seconds": 25.5,
            "total_seconds": 162.1,
            "streaming": true,
            "windows": 2,
            "first_audio_seconds": 145.0,
            "executed": {
                "model_path": "/m",
                "lm_seed": 321,
                "dit_seed": 321,
                "sampler": "ab3",
                "steps": 15,
                "max_duration_s": 50.0,
                "actual_duration_s": 49.96,
                "plan_source": "cot",
                "tokens": 1249,
                "timings_ms": {},
                "gain": 1.0,
                "lufs": null,
                "loudness_target_lufs": null,
                "gpu_mem_peak_mb": 9889,
                "warnings": [],
                "caption": "c",
                "planned_caption": "c",
                "bpm": null,
                "keyscale": "",
                "timesignature": "",
                "vocal_language": "",
                "planned_duration_s": 50.0,
                "guidance": 1.0,
                "shift": null,
                "context": 10240,
                "max_music_tokens": 8500,
                "use_plan": true,
                "use_abc": false,
                "max_abc_tokens": 8192,
                "sampling": {},
                "runtime": {},
                "cached_tokens": false,
                "gdn_backend": "",
                "conv_backend": "",
                "nfe": null
            },
            "items": []
        }"#;
        fs::write(out_dir.join("generation_manifest.json"), manifest).unwrap();
        let job = Job {
            id: id.to_string(),
            state: STATE_RUNNING.into(),
            caption: "c".into(),
            created_at: now_rfc3339(),
            ..Default::default()
        };
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert(id.into(), job);
        }
        mgr.finish_complete(id);
        let st = mgr.state.lock().unwrap();
        let j = st.jobs.get(id).unwrap();
        assert_eq!(j.state, STATE_COMPLETE);
        assert!((j.duration_seconds - 49.96).abs() < 1e-9);
        assert!((j.committed_seconds - 49.96).abs() < 1e-9);
        assert_eq!(j.windows_rendered, 2);
        assert!((j.first_audio_seconds - 145.0).abs() < 1e-9);
        assert_eq!(j.music_tokens, 1249);
        assert!(j.executed.is_some());
        assert_eq!(j.executed.as_ref().unwrap().nfe, 0);
        assert_eq!(j.executed.as_ref().unwrap().gpu_mem_peak_mb, 9889);
        assert!(j.has_audio && j.has_checkpoint);
        assert_eq!(j.checkpoint_bytes, 64);
        assert!(j.dir_bytes > 0);
        let _ = fs::remove_dir_all(&runs);
    }

    #[test]
    fn active_jobs_reject_clean_and_delete() {
        let runs = temp_runs("active");
        let mgr = test_manager(&runs, false);
        let mut active = done_job("job-run", &runs);
        active.state = STATE_RUNNING.into();
        let mut queued = done_job("job-queued", &runs);
        queued.state = STATE_QUEUED.into();
        {
            let mut st = mgr.state.lock().unwrap();
            st.jobs.insert("job-run".into(), active);
            st.jobs.insert("job-queued".into(), queued);
        }
        assert!(mgr.clean_checkpoint("job-run").is_err());
        assert!(mgr.delete_job("job-run").is_err());
        let (count, freed) = mgr.clean_all_checkpoints().expect("bulk skips active");
        assert_eq!(count, 0);
        assert_eq!(freed, 0);
        assert!(mgr.job_dir("job-run").join("checkpoint.npz").is_file());
        assert!(mgr.job_dir("job-queued").join("checkpoint.npz").is_file());
        let _ = fs::remove_dir_all(&runs);
    }
}
