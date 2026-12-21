//! Shared JSON contracts with the Rust/egui WASM client.
//!
//! Mirrors the previous Go `types.go`: every field is lowerCamelCase on the
//! wire, unknown/missing fields fall back to defaults, and optional fields are
//! omitted when absent. Rust-only helper structs stay snake_case.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

macro_rules! camel_struct {
    ($(#[$meta:meta])* $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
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

// One stage's language-model sampling recipe.
camel_struct!(LMRecipe {
    temperature: f64,
    top_k: i32,
    top_p: f64,
    penalty: f64,
    window: i32,
});

// Per-stage overrides; absent stages keep the backend defaults.
camel_struct!(SamplingRequest {
    plan: Option<LMRecipe>,
    abc: Option<LMRecipe>,
    music: Option<LMRecipe>,
});

// The environment the inference process actually ran with.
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

// Immutable provenance: what the inference process really did, read from
// generation_manifest.json, never from the active draft form.
camel_struct!(ExecutedParams {
    model_path: String,
    lm_seed: i64,
    dit_seed: i64,
    sampler: String,
    steps: i32,
    max_duration_s: f64,
    actual_duration_s: f64,
    plan_source: String,
    tokens: i32,
    timings_ms: BTreeMap<String, f64>,
    gain: f64,
    lufs: Option<f64>,
    loudness_target: Option<f64>,
    gpu_mem_peak_mb: i32,
    warnings: Vec<String>,
    caption: String,
    planned_caption: String,
    bpm: Option<i32>,
    keyscale: String,
    timesignature: String,
    vocal_language: String,
    planned_duration_s: f64,
    guidance: f64,
    shift: Option<f64>,
    context: i32,
    max_music_tokens: i32,
    use_plan: bool,
    use_abc: bool,
    max_abc_tokens: i32,
    sampling: BTreeMap<String, LMRecipe>,
    runtime: RuntimeInfo,
    cached_tokens: bool,
    gdn_backend: String,
    conv_backend: String,
    nfe: i32,
    extra: Option<serde_json::Value>,
});

// The language model's planned metadata for a song.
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
    pub model_path: String,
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
    pub edit_request: Option<ReplaceSegmentRequest>,
    pub edits: Vec<EditRecordView>,
    pub edit_backup_bytes: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct JobDetail {
    #[serde(flatten)]
    pub job: Job,
    pub log_tail: Vec<String>,
}

camel_struct!(GPUStatus {
    ok: bool,
    name: String,
    util_pct: i32,
    mem_used_mb: i32,
    mem_total_mb: i32,
});

// One selectable model directory served by this studio.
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

camel_struct!(BackendWarning {
    id: String,
    level: String,
    title: String,
    detail: String,
});

// What this machine's inference stack can actually do.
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

camel_struct!(Status {
    model_ready: bool,
    model_dir: String,
    python_path: String,
    python_ok: bool,
    gpu: GPUStatus,
    busy: bool,
    active_job_id: String,
    queue_depth: i32,
    concurrency: i32,
    gpu_paused: bool,
    models: Vec<ModelInfo>,
    default_model: String,
    defaults: Defaults,
    warnings: Vec<BackendWarning>,
    runtime: RuntimeCaps,
    experimental_score_edit: bool,
});

camel_struct!(JobsResponse {
    jobs: Vec<Job>,
});

camel_struct!(QueueResponse {
    active: Option<Job>,
    pending: Vec<Job>,
    concurrency: i32,
});

camel_struct!(GenerateRequest {
    caption: String,
    lyrics: String,
    seed: Option<i64>,
    dit_seed: Option<i64>,
    sampling: Option<SamplingRequest>,
    dit_steps: Option<i32>,
    dit_sampler: String,
    dit_shift: Option<f64>,
    guidance: Option<f64>,
    negative_caption: String,
    reference_audio: String,
    loudness_target: Option<f64>,
    context: Option<i32>,
    max_duration: Option<f64>,
    max_music_tokens: Option<i32>,
    max_abc_tokens: Option<i32>,
    use_plan: Option<bool>,
    use_abc: Option<bool>,
    music_temperature: Option<f64>,
    precision: String,
    attention: String,
    kernel_flags: String,
    offload_mode: String,
    model: String,
    streaming: Option<bool>,
    checkpoint_interval_seconds: Option<f64>,
    score: String,
    score_semitones: Option<i32>,
    score_octaves: Option<i32>,
});

camel_struct!(RerenderRequest {
    dit_steps: Option<i32>,
    dit_sampler: String,
    dit_seed: Option<i64>,
    dit_shift: Option<f64>,
    loudness_target: Option<f64>,
    streaming: Option<bool>,
});

camel_struct!(RetakeRequest {
    cut_seconds: Option<f64>,
    seed: Option<i64>,
    abc_prefix: String,
});

camel_struct!(ReplaceSegmentRequest {
    start_seconds: f64,
    end_seconds: f64,
    repaint_latent_crossfade_frames: Option<i32>,
    repaint_wav_crossfade: Option<f64>,
    regenerate_tokens: Option<bool>,
    seed: Option<i64>,
    steps: Option<i32>,
    sampler: Option<String>,
});

camel_struct!(EditRecordView {
    edit_id: String,
    created_at: String,
    engine: String,
    start_seconds: f64,
    end_seconds: f64,
    start_frame: i32,
    end_frame: i32,
    feather_frames: i32,
    wav_crossfade_seconds: f64,
    regenerated_tokens: bool,
    undone: bool,
});

camel_struct!(BulkCleanResponse {
    count: i32,
    freed_bytes: i64,
});

camel_struct!(DiskCategories {
    audio: i64,
    checkpoints: i64,
    tokens_manifests: i64,
    edit_backups: i64,
    logs: i64,
    presets_other: i64,
});

camel_struct!(DiskModel {
    id: String,
    bytes: i64,
});

camel_struct!(DiskJob {
    id: String,
    caption: String,
    bytes: i64,
    checkpoint_bytes: i64,
    state: String,
    has_audio: bool,
});

camel_struct!(CancelRequest {
    mode: String,
    save_at_samples: Option<i64>,
});

camel_struct!(SavePointResponse {
    samples: i64,
    committed_seconds: f64,
});

camel_struct!(DiskUsage {
    path: String,
    total_bytes: i64,
    free_bytes: i64,
    runs_bytes: i64,
    categories: DiskCategories,
    models: Vec<DiskModel>,
    largest_jobs: Vec<DiskJob>,
});

// Starts a plan-only (CoT) job.
camel_struct!(PlanRequest {
    caption: String,
    lyrics: String,
    seed: Option<i64>,
    sampling: Option<SamplingRequest>,
    max_duration: Option<f64>,
    use_plan: Option<bool>,
    context: Option<i32>,
    model: String,
});

// The editable plan returned by GET /api/jobs/{id}/plan.
camel_struct!(PlanResult {
    job_id: String,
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

// Renders audio from an edited plan without re-running the LM.
camel_struct!(RenderPlanRequest {
    plan: Option<PlanResult>,
    dit_steps: Option<i32>,
    dit_sampler: String,
    dit_seed: Option<i64>,
    dit_shift: Option<f64>,
    loudness_target: Option<f64>,
    model: String,
    streaming: Option<bool>,
    score: String,
    score_semitones: Option<i32>,
    score_octaves: Option<i32>,
});

camel_struct!(Waveform {
    sample_rate: i32,
    duration_seconds: f64,
    peaks: Vec<f32>,
});

// Sample offsets of clipped runs and silent regions.
camel_struct!(ClipMarkers {
    sample_rate: i32,
    clips: Vec<f64>,
    silences: Vec<[f64; 2]>,
});

camel_struct!(Preset {
    name: String,
    request: GenerateRequest,
});

camel_struct!(PresetsResponse {
    presets: Vec<Preset>,
});

camel_struct!(PresetRequest {
    name: String,
    request: GenerateRequest,
});

camel_struct!(ErrorResponse { error: String });

// RenameRequest changes the display title of a song without touching provenance.
camel_struct!(RenameRequest { title: String });

// BulkDeleteRequest removes every finished job in the named states.
camel_struct!(BulkDeleteRequest {
    states: Vec<String>,
});

camel_struct!(BulkDeleteResponse {
    deleted: i64,
    failed: i64,
});
