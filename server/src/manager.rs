//! Job manager: queue, subprocess supervision, provenance persistence,
//! presets and model downloads. Port of the previous Go `jobs.go`/`models.go`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
    nfe: i32,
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
                        Arc::clone(&mgr).run_job(job).await;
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
            if job.model_path.is_empty() {
                job.model_path = self.default_model.to_string_lossy().into_owned();
            }
            // Legacy records never stored a context; the runtime used the 10240 default.
            if !(1024..=16384).contains(&job.context) {
                job.context = 10240;
            }
            self.refresh_artifacts(&mut job);
            st.jobs.insert(job.id.clone(), job);
        }
    }

    pub fn refresh_artifacts(&self, job: &mut Job) {
        let out = self.output_dir(&job.id);
        job.has_audio = file_exists(&out.join("001").join("song.wav"));
        job.has_tokens = file_exists(&out.join("001").join("stage1_tokens.json"));
        job.has_plan = file_exists(&out.join("plan.json"));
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
        let mut st = self.state.lock().unwrap();
        if let Some(slot) = st.downloads.get_mut(id) {
            slot.state = state.into();
            slot.message = message;
            slot.pid = None;
        }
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
        let def = self.defaults();
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: "Queued".into(),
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
            use_abc: def.use_abc,
            model_path: model_path.to_string_lossy().into_owned(),
            precision: req.precision.clone(),
            attention: req.attention.clone(),
            kernel_flags: flags,
            offload_mode: req.offload_mode.clone(),
            created_at: now_rfc3339(),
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
        let def = self.defaults();
        let mut job = Job {
            id: new_job_id(),
            state: STATE_QUEUED.into(),
            stage: STAGE_QUEUED.into(),
            stage_detail: "Queued (render from plan)".into(),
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
            model_path: model_path.to_string_lossy().into_owned(),
            created_at: now_rfc3339(),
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

    pub fn delete_job(&self, id: &str) -> Result<(), String> {
        {
            let mut st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get(id) else {
                return Err("job not found".into());
            };
            if job.state == STATE_QUEUED || job.state == STATE_RUNNING {
                return Err("cancel the job before deleting it".into());
            }
            st.jobs.remove(id);
        }
        fs::remove_dir_all(self.job_dir(id)).map_err(|e| e.to_string())
    }

    pub fn cancel_job(&self, id: &str) -> Result<(), String> {
        let mut kill_pid: Option<i32> = None;
        {
            let mut st = self.state.lock().unwrap();
            let Some(job) = st.jobs.get(id) else {
                return Err("job not found".into());
            };
            if job.state == STATE_QUEUED {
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
            if job.state == STATE_RUNNING {
                if let Some(run) = st.active.as_mut() {
                    if run.job_id == id {
                        run.cancel_requested = true;
                        kill_pid = run.pid;
                    }
                }
            }
            if kill_pid.is_none() {
                return Err("job is not queued or running".into());
            }
        }
        if let Some(pid) = kill_pid {
            #[cfg(unix)]
            {
                unsafe {
                    libc::kill(-pid, libc::SIGTERM);
                }
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(4)).await;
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
                "--no-use-abc".into(),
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

        let cancel_requested = {
            let mut st = self.state.lock().unwrap();
            let cancel = st
                .active
                .as_ref()
                .map(|a| a.cancel_requested)
                .unwrap_or(false);
            st.active = None;
            cancel
        };
        if cancel_requested {
            let mut st = self.state.lock().unwrap();
            if let Some(job) = st.jobs.get_mut(&job.id) {
                job.state = STATE_CANCELLED.into();
                job.stage = STAGE_DONE.into();
                job.stage_index = 4;
                job.stage_detail = "Cancelled".into();
                job.error = "cancelled by user".into();
                job.finished_at = now_rfc3339();
                let j = job.clone();
                self.persist(&j);
            }
            drop(st);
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
        if trimmed.contains("Worker cuda") && trimmed.contains("CUDA Graph") {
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
        let mut st = self.state.lock().unwrap();
        let Some(cur) = st.jobs.get_mut(job_id) else {
            return;
        };
        cur.state = STATE_ERROR.into();
        cur.stage = STAGE_DONE.into();
        cur.stage_index = 4;
        cur.stage_detail = "Failed".into();
        cur.error = msg.to_string();
        cur.finished_at = now_rfc3339();
        let j = cur.clone();
        self.persist(&j);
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
                nfe: ex.nfe,
                ..Default::default()
            });
            cur.music_tokens = ex.tokens;
            cur.max_abc_tokens = ex.max_abc_tokens;
            cur.duration_seconds = ex.actual_duration_s;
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
