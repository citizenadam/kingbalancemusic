use std::collections::BTreeMap;
use std::sync::mpsc::Sender;

use egui::Context;
use serde::{Deserialize, Serialize};

// ---------- Shared JSON contracts (mirror server/types.go; camelCase on the wire) ----------

macro_rules! camel_struct {
    ($(#[$meta:meta])* $name:ident { $($field:ident: $ty:ty,)* }) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Default, Serialize, Deserialize)]
        #[serde(default, rename_all = "camelCase")]
        pub struct $name {
            $(pub $field: $ty,)*
        }
    };
}

camel_struct!(Condition {
    caption: String,
    lyrics: String,
    duration_seconds: f64,
    bpm: i32,
    timesignature: String,
    keyscale: String,
    vocal_language: String,
    caption_source: String,
});

camel_struct!(LMRecipe {
    temperature: f64,
    top_k: i32,
    top_p: f64,
    penalty: f64,
    window: i32,
});

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SamplingRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<LMRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub abc: Option<LMRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub music: Option<LMRecipe>,
}

camel_struct!(RuntimeInfo {
    decoder_dtype: String,
    compile_mode: String,
    encoder_bits: i32,
    low_vram: bool,
    precision: String,
    attention: String,
    kernel_flags: String,
    offload_mode: String,
    causal_conv1d: bool,
});

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ExecutedParams {
    pub model_path: String,
    pub lm_seed: i64,
    pub dit_seed: i64,
    pub sampler: String,
    pub steps: i32,
    pub max_duration_s: f64,
    pub actual_duration_s: f64,
    pub plan_source: String,
    pub tokens: i32,
    pub timings_ms: BTreeMap<String, f64>,
    pub gain: f64,
    pub lufs: Option<f64>,
    pub loudness_target: Option<f64>,
    pub gpu_mem_peak_mb: i32,
    pub warnings: Vec<String>,
    pub caption: String,
    pub planned_caption: String,
    pub bpm: Option<i32>,
    pub keyscale: String,
    pub timesignature: String,
    pub vocal_language: String,
    pub planned_duration_s: f64,
    pub guidance: f64,
    pub shift: Option<f64>,
    pub context: i32,
    pub max_music_tokens: i32,
    pub use_plan: bool,
    pub use_abc: bool,
    pub max_abc_tokens: i32,
    pub sampling: BTreeMap<String, LMRecipe>,
    pub runtime: RuntimeInfo,
    pub cached_tokens: bool,
    pub gdn_backend: String,
    pub conv_backend: String,
    pub nfe: i32,
}

camel_struct!(PlanInfo {
    plan_text: String,
    caption: String,
    planned_caption: String,
    bpm: Option<i32>,
    keyscale: String,
    timesignature: String,
    vocal_language: String,
    duration_seconds: f64,
    caption_source: String,
    user_caption: String,
    lyrics: String,
    lm_seed: i64,
    meta: BTreeMap<String, String>,
});

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Job {
    pub id: String,
    pub state: String,
    pub stage: String,
    pub stage_detail: String,
    pub stage_index: i32,
    pub caption: String,
    pub title: String,
    pub lyrics: String,
    pub seed: i64,
    pub dit_seed: i64,
    pub sampling: Option<SamplingRequest>,
    pub dit_steps: i32,
    pub dit_sampler: String,
    pub dit_shift: Option<f64>,
    pub guidance: Option<f64>,
    pub negative_caption: String,
    pub reference_audio: String,
    pub loudness_target: Option<f64>,
    pub context: i32,
    pub max_duration: f64,
    pub max_music_tokens: i32,
    pub max_abc_tokens: i32,
    pub use_plan: bool,
    pub use_abc: bool,
    pub music_temperature: Option<f64>,
    pub precision: String,
    pub attention: String,
    pub kernel_flags: String,
    pub offload_mode: String,
    pub model_path: String,
    pub rerender_of: String,
    pub parent_of: String,
    pub plan_only: bool,
    pub plan_action: String,
    pub created_at: String,
    pub started_at: String,
    pub finished_at: String,
    pub error: String,
    pub duration_seconds: f64,
    pub music_tokens: i32,
    pub wav_gain: f64,
    pub lufs: Option<f64>,
    pub lm_seconds: f64,
    pub dit_seconds: f64,
    pub total_seconds: f64,
    pub elapsed_seconds: f64,
    pub executed: Option<ExecutedParams>,
    pub condition: Option<Condition>,
    pub plan: Option<PlanInfo>,
    pub has_audio: bool,
    pub has_tokens: bool,
    pub has_plan: bool,
    pub load_seconds: f64,
    pub streaming: bool,
    pub committed_seconds: f64,
    pub windows_rendered: i32,
    pub first_audio_seconds: f64,
    pub stream_buffer_seconds: f64,
    pub has_checkpoint: bool,
    pub checkpoint_bytes: i64,
    pub dir_bytes: i64,
    pub retake_of: String,
    pub cut_seconds: f64,
    pub cut_frame: i32,
    pub retake_kind: String,
    pub checkpoint_interval_seconds: f64,
    pub experimental: bool,
    pub score: String,
    pub score_semitones: i32,
    pub score_octaves: i32,
    pub edit_state: String,
    pub edit_error: String,
    pub edit_id: String,
    pub edits: Vec<EditRecord>,
    pub edit_backup_bytes: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EditRecord {
    pub edit_id: String,
    pub created_at: String,
    pub engine: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub start_frame: i32,
    pub end_frame: i32,
    pub feather_frames: i32,
    pub wav_crossfade_seconds: f64,
    pub regenerated_tokens: bool,
    pub undone: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct JobDetail {
    #[serde(flatten)]
    pub job: Job,
    pub log_tail: Vec<String>,
}

camel_struct!(GpuStatus {
    ok: bool,
    name: String,
    util_pct: i32,
    mem_used_mb: i32,
    mem_total_mb: i32,
});

camel_struct!(ModelInfo {
    id: String,
    path: String,
    ready: bool,
    repo: String,
    download_state: String,
    downloaded_bytes: i64,
    expected_bytes: i64,
    download_message: String,
});

camel_struct!(Defaults {
    seed: i64,
    dit_seed: i64,
    sampling: BTreeMap<String, LMRecipe>,
    dit_steps: i32,
    dit_sampler: String,
    max_duration: f64,
    max_music_tokens: i32,
    context: i32,
    use_plan: bool,
    use_abc: bool,
    loudness_target: f64,
    dit_shift: f64,
    model: String,
});

camel_struct!(BackendWarning {
    id: String,
    level: String,
    title: String,
    detail: String,
});

camel_struct!(RuntimeCaps {
    causal_conv1d: bool,
    flash_attn: bool,
    triton: bool,
    default_shift: f64,
    default_cfg_scale: f64,
    supported_samplers: Vec<String>,
    guidance_supported: bool,
    negative_caption_supported: bool,
    reference_audio_supported: bool,
});

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Status {
    pub model_ready: bool,
    pub model_dir: String,
    pub python_path: String,
    pub python_ok: bool,
    pub gpu: GpuStatus,
    pub busy: bool,
    pub active_job_id: String,
    pub queue_depth: i32,
    pub concurrency: i32,
    pub gpu_paused: bool,
    pub models: Vec<ModelInfo>,
    pub default_model: String,
    pub defaults: Defaults,
    pub warnings: Vec<BackendWarning>,
    pub runtime: RuntimeCaps,
    pub experimental_score_edit: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct JobsResponse {
    pub jobs: Vec<Job>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct QueueResponse {
    pub active: Option<Job>,
    pub pending: Vec<Job>,
    pub concurrency: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GenerateRequest {
    pub caption: String,
    pub lyrics: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_steps: Option<i32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub dit_sampler: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub negative_caption: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reference_audio: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loudness_target: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_music_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abc_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_plan: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_abc: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub music_temperature: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub precision: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub attention: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kernel_flags: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub offload_mode: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_interval_seconds: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub score: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_semitones: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_octaves: Option<i32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RerenderRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_steps: Option<i32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub dit_sampler: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loudness_target: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming: Option<bool>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RetakeRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cut_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub abc_prefix: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ReplaceSegmentRequest {
    pub start_seconds: f64,
    pub end_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repaint_latent_crossfade_frames: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repaint_wav_crossfade: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regenerate_tokens: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct BulkCleanResponse {
    pub count: i32,
    pub freed_bytes: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiskCategories {
    pub audio: i64,
    pub checkpoints: i64,
    pub tokens_manifests: i64,
    pub edit_backups: i64,
    pub logs: i64,
    pub presets_other: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiskModel {
    pub id: String,
    pub bytes: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiskJob {
    pub id: String,
    pub caption: String,
    pub bytes: i64,
    pub checkpoint_bytes: i64,
    pub state: String,
    pub has_audio: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SavePointResponse {
    pub samples: i64,
    pub committed_seconds: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiskUsage {
    pub path: String,
    pub total_bytes: i64,
    pub free_bytes: i64,
    pub runs_bytes: i64,
    pub categories: DiskCategories,
    pub models: Vec<DiskModel>,
    pub largest_jobs: Vec<DiskJob>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PlanRequest {
    pub caption: String,
    pub lyrics: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_plan: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<i32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PlanResult {
    pub job_id: String,
    pub plan_text: String,
    pub caption: String,
    pub planned_caption: String,
    pub bpm: Option<i32>,
    pub keyscale: String,
    pub timesignature: String,
    pub vocal_language: String,
    pub duration_seconds: f64,
    pub caption_source: String,
    pub user_caption: String,
    pub lyrics: String,
    pub lm_seed: i64,
    pub meta: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RenderPlanRequest {
    pub plan: Option<PlanResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_steps: Option<i32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub dit_sampler: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loudness_target: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming: Option<bool>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub score: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_semitones: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_octaves: Option<i32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Waveform {
    pub sample_rate: i32,
    pub duration_seconds: f64,
    pub peaks: Vec<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ClipMarkers {
    pub sample_rate: i32,
    pub clips: Vec<f64>,
    pub silences: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Preset {
    pub name: String,
    pub request: GenerateRequest,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PresetsResponse {
    pub presets: Vec<Preset>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PresetRequest {
    pub name: String,
    pub request: GenerateRequest,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DiagnosticsResponse {
    pub runtime: RuntimeCaps,
    pub warnings: Vec<BackendWarning>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ErrorResponse {
    #[serde(default)]
    pub error: String,
}

// ---------- Async event channel ----------

pub enum ApiEvent {
    Status(Result<Status, String>),
    Jobs(Result<Vec<Job>, String>),
    Detail(String, Result<JobDetail, String>),
    Waveform(String, Result<Waveform, String>),
    Markers(String, Result<ClipMarkers, String>),
    Created(Result<Job, String>),
    Rerendered(Result<Job, String>),
    Retaken(Result<Job, String>),
    SegmentReplaced(Result<Job, String>),
    EditUndone(Result<Job, String>),
    Cancelled(Result<(), String>),
    SavePoint(String, Result<SavePointResponse, String>),
    Deleted(Result<(String, i64), String>),
    CheckpointCleaned(Result<(String, i64), String>),
    CheckpointsCleaned(Result<BulkCleanResponse, String>),
    Disk(Result<DiskUsage, String>),
    PlanCreated(Result<Job, String>),
    PlanLoaded(String, Result<PlanResult, String>),
    PlanRendered(Result<Job, String>),
    Presets(Result<Vec<Preset>, String>),
    Queue(Result<QueueResponse, String>),
    Diagnostics(Result<DiagnosticsResponse, String>),
    GpuState(Result<bool, String>),
    Renamed(Result<String, String>),
    BulkDeleted(Result<(i64, i64), String>),
    DownloadAction(Result<String, String>),
}

#[cfg(target_arch = "wasm32")]
fn detect_base() -> String {
    web_sys::window()
        .and_then(|w| w.location().origin().ok())
        .filter(|s| !s.is_empty() && s != "null")
        .unwrap_or_else(|| "http://127.0.0.1:8434".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_base() -> String {
    "http://127.0.0.1:8434".to_string()
}

#[derive(Clone)]
pub struct Api {
    pub base: String,
    tx: Sender<ApiEvent>,
    ctx: Context,
}

fn fetch_json<T, F>(req: ehttp::Request, tx: Sender<ApiEvent>, ctx: Context, map: F)
where
    T: serde::de::DeserializeOwned + Send + 'static,
    F: FnOnce(Result<T, String>) -> ApiEvent + Send + 'static,
{
    ehttp::fetch(req, move |res| {
        let parsed: Result<T, String> = match res {
            Ok(resp) if (200..300).contains(&resp.status) => {
                resp.json::<T>().map_err(|e| format!("decode error: {e}"))
            }
            Ok(resp) => {
                let msg = resp
                    .json::<ErrorResponse>()
                    .map(|e| e.error)
                    .unwrap_or_else(|_| format!("HTTP {}", resp.status));
                Err(msg)
            }
            Err(err) => Err(err.to_string()),
        };
        let _ = tx.send(map(parsed));
        ctx.request_repaint();
    });
}

impl Api {
    pub fn new(tx: Sender<ApiEvent>, ctx: Context) -> Self {
        Self {
            base: detect_base(),
            tx,
            ctx,
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    fn get<T, F>(&self, path: &str, map: F)
    where
        T: serde::de::DeserializeOwned + Send + 'static,
        F: FnOnce(Result<T, String>) -> ApiEvent + Send + 'static,
    {
        fetch_json(
            ehttp::Request::get(self.url(path)),
            self.tx.clone(),
            self.ctx.clone(),
            map,
        );
    }

    fn post<T, B, F>(&self, path: &str, body: &B, map: F)
    where
        T: serde::de::DeserializeOwned + Send + 'static,
        B: Serialize,
        F: FnOnce(Result<T, String>) -> ApiEvent + Send + 'static,
    {
        match ehttp::Request::post_json(self.url(path), body) {
            Ok(req) => fetch_json(req, self.tx.clone(), self.ctx.clone(), map),
            Err(e) => {
                let _ = self.tx.send(map(Err(format!("encode error: {e}"))));
                self.ctx.request_repaint();
            }
        }
    }

    pub fn status(&self) {
        self.get("/api/status", ApiEvent::Status);
    }

    pub fn jobs(&self) {
        self.get("/api/jobs", |res: Result<JobsResponse, String>| {
            ApiEvent::Jobs(res.map(|r| r.jobs))
        });
    }

    pub fn detail(&self, id: &str) {
        let id = id.to_string();
        let ev = id.clone();
        self.get(&format!("/api/jobs/{id}"), move |res| {
            ApiEvent::Detail(ev, res)
        });
    }

    pub fn waveform(&self, id: &str) {
        let ev = id.to_string();
        self.get(
            &format!("/api/jobs/{id}/waveform?buckets=700"),
            move |res: Result<Waveform, String>| ApiEvent::Waveform(ev, res),
        );
    }

    pub fn markers(&self, id: &str) {
        let ev = id.to_string();
        self.get(
            &format!("/api/jobs/{id}/markers"),
            move |res: Result<ClipMarkers, String>| ApiEvent::Markers(ev, res),
        );
    }

    pub fn queue(&self) {
        self.get("/api/queue", ApiEvent::Queue);
    }

    pub fn diagnostics(&self) {
        self.get("/api/diagnostics", ApiEvent::Diagnostics);
    }

    pub fn presets(&self) {
        self.get("/api/presets", |res: Result<PresetsResponse, String>| {
            ApiEvent::Presets(res.map(|r| r.presets))
        });
    }

    pub fn create(&self, req: &GenerateRequest) {
        self.post("/api/jobs", req, ApiEvent::Created);
    }

    pub fn rerender(&self, id: &str, req: &RerenderRequest) {
        self.post(
            &format!("/api/jobs/{id}/rerender"),
            req,
            ApiEvent::Rerendered,
        );
    }

    pub fn plan(&self, req: &PlanRequest) {
        self.post("/api/plan", req, ApiEvent::PlanCreated);
    }

    pub fn plan_result(&self, id: &str) {
        let ev = id.to_string();
        self.get(&format!("/api/jobs/{id}/plan"), move |res| {
            ApiEvent::PlanLoaded(ev, res)
        });
    }

    pub fn render_plan(&self, req: &RenderPlanRequest) {
        self.post("/api/plan/render", req, ApiEvent::PlanRendered);
    }

    pub fn save_preset(&self, req: &PresetRequest) {
        self.post(
            "/api/presets",
            req,
            |res: Result<PresetsResponse, String>| ApiEvent::Presets(res.map(|r| r.presets)),
        );
    }

    /// POST /api/models/:id/download: fetch the model weights (~15 GB).
    pub fn download_model(&self, id: &str) {
        #[derive(Deserialize)]
        struct DownloadResponse {
            #[serde(default)]
            model: String,
        }
        self.post(
            &format!("/api/models/{id}/download"),
            &(),
            |res: Result<DownloadResponse, String>| ApiEvent::DownloadAction(res.map(|r| r.model)),
        );
    }

    /// POST /api/models/:id/download/cancel: stop a running download.
    pub fn cancel_download(&self, id: &str) {
        #[derive(Deserialize)]
        struct DownloadResponse {
            #[serde(default)]
            model: String,
        }
        self.post(
            &format!("/api/models/{id}/download/cancel"),
            &(),
            |res: Result<DownloadResponse, String>| ApiEvent::DownloadAction(res.map(|r| r.model)),
        );
    }

    /// POST /api/jobs/:id/title: rename the display title.
    pub fn rename(&self, id: &str, title: &str) {
        #[derive(Serialize)]
        struct RenameRequest<'a> {
            title: &'a str,
        }
        #[derive(Deserialize)]
        struct JobRef {
            #[serde(default)]
            id: String,
        }
        self.post(
            &format!("/api/jobs/{id}/title"),
            &RenameRequest { title },
            |res: Result<JobRef, String>| ApiEvent::Renamed(res.map(|r| r.id)),
        );
    }

    /// POST /api/bulk-delete: delete all finished jobs in the given states.
    pub fn bulk_delete(&self, states: &[String]) {
        #[derive(Serialize)]
        struct BulkRequest<'a> {
            states: &'a [String],
        }
        #[derive(Deserialize)]
        struct BulkResponse {
            #[serde(default)]
            deleted: i64,
            #[serde(default)]
            failed: i64,
        }
        self.post(
            "/api/bulk-delete",
            &BulkRequest { states },
            |res: Result<BulkResponse, String>| {
                ApiEvent::BulkDeleted(res.map(|r| (r.deleted, r.failed)))
            },
        );
    }

    pub fn cancel(&self, id: &str) {
        self.cancel_mode(id, "", None);
    }

    pub fn cancel_mode(&self, id: &str, mode: &str, save_at_samples: Option<i64>) {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct CancelRequest<'a> {
            mode: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            save_at_samples: Option<i64>,
        }
        self.post(
            &format!("/api/jobs/{id}/cancel"),
            &CancelRequest {
                mode,
                save_at_samples,
            },
            |res: Result<JobDetail, String>| ApiEvent::Cancelled(res.map(|_| ())),
        );
    }

    pub fn save_point(&self, id: &str) {
        let id = id.to_string();
        self.post(
            &format!("/api/jobs/{id}/save-point"),
            &(),
            move |res: Result<SavePointResponse, String>| ApiEvent::SavePoint(id.clone(), res),
        );
    }

    /// POST /api/gpu: pause or resume GPU work; pausing can stop the active job.
    pub fn set_gpu(&self, paused: bool, cancel_active: bool) {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct GpuRequest {
            paused: bool,
            cancel_active: bool,
        }
        #[derive(Deserialize)]
        struct GpuResponse {
            #[serde(default)]
            paused: bool,
        }
        self.post(
            "/api/gpu",
            &GpuRequest {
                paused,
                cancel_active,
            },
            |res: Result<GpuResponse, String>| ApiEvent::GpuState(res.map(|r| r.paused)),
        );
    }

    /// DELETE /api/jobs/{id}: removes the song and its files from disk.
    pub fn delete(&self, id: &str) {
        let request = ehttp::Request::delete(&self.url(&format!("/api/jobs/{id}")));
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let id = id.to_string();
        ehttp::fetch(request, move |res| {
            #[derive(Deserialize)]
            struct FreedResponse {
                #[serde(default)]
                freed_bytes: i64,
            }
            let out = match res {
                Ok(resp) if (200..300).contains(&resp.status) => {
                    let freed = resp
                        .json::<FreedResponse>()
                        .map(|r| r.freed_bytes)
                        .unwrap_or(0);
                    Ok((id.clone(), freed))
                }
                Ok(resp) => Err(resp
                    .json::<ErrorResponse>()
                    .map(|e| e.error)
                    .unwrap_or_else(|_| format!("HTTP {}", resp.status))),
                Err(err) => Err(err.to_string()),
            };
            let _ = tx.send(ApiEvent::Deleted(out));
            ctx.request_repaint();
        });
    }

    pub fn retake(&self, id: &str, req: &RetakeRequest) {
        self.post(&format!("/api/jobs/{id}/retake"), req, ApiEvent::Retaken);
    }

    pub fn replace_segment(&self, id: &str, req: &ReplaceSegmentRequest) {
        self.post(
            &format!("/api/jobs/{id}/replace-segment"),
            req,
            ApiEvent::SegmentReplaced,
        );
    }

    pub fn undo_edit(&self, id: &str) {
        self.post(
            &format!("/api/jobs/{id}/undo-edit"),
            &(),
            ApiEvent::EditUndone,
        );
    }

    pub fn clean_checkpoint(&self, id: &str) {
        let request = ehttp::Request::delete(&self.url(&format!("/api/jobs/{id}/checkpoint")));
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let id = id.to_string();
        ehttp::fetch(request, move |res| {
            #[derive(Deserialize)]
            struct FreedResponse {
                #[serde(default)]
                freed_bytes: i64,
            }
            let out = match res {
                Ok(resp) if (200..300).contains(&resp.status) => {
                    let freed = resp
                        .json::<FreedResponse>()
                        .map(|r| r.freed_bytes)
                        .unwrap_or(0);
                    Ok((id.clone(), freed))
                }
                Ok(resp) => Err(resp
                    .json::<ErrorResponse>()
                    .map(|e| e.error)
                    .unwrap_or_else(|_| format!("HTTP {}", resp.status))),
                Err(err) => Err(err.to_string()),
            };
            let _ = tx.send(ApiEvent::CheckpointCleaned(out));
            ctx.request_repaint();
        });
    }

    pub fn clean_all_checkpoints(&self) {
        let request = ehttp::Request::post(self.url("/api/checkpoints/clean"), Vec::new());
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        ehttp::fetch(request, move |res| {
            let out: Result<BulkCleanResponse, String> = match res {
                Ok(resp) if (200..300).contains(&resp.status) => resp
                    .json::<BulkCleanResponse>()
                    .map_err(|e| format!("decode error: {e}")),
                Ok(resp) => Err(resp
                    .json::<ErrorResponse>()
                    .map(|e| e.error)
                    .unwrap_or_else(|_| format!("HTTP {}", resp.status))),
                Err(err) => Err(err.to_string()),
            };
            let _ = tx.send(ApiEvent::CheckpointsCleaned(out));
            ctx.request_repaint();
        });
    }

    pub fn disk(&self) {
        self.get("/api/disk", ApiEvent::Disk);
    }
}
