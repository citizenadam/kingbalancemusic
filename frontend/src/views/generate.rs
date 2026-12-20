use egui::{RichText, Ui};

use super::{fmt_bytes, fmt_clock, stepper, COL_ACCENT, COL_GREEN, COL_MUTED, COL_RED, THEME};
use crate::api::{
    Defaults, GenerateRequest, Job, JobDetail, LMRecipe, PlanRequest, PlanResult, RenderPlanRequest, SamplingRequest,
    Status,
};
use crate::lyrics::{self, LyricsDraft};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SeedMode {
    Fixed,
    Increment,
    Random,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AdvTab {
    LmSampling,
    DiTScheduler,
    Conditioning,
    Runtime,
}

pub enum GenerateAction {
    Generate(GenerateRequest),
    Plan(PlanRequest),
    RenderPlan(RenderPlanRequest),
    Download(String),
    CancelDownload(String),
}

#[derive(Clone, Default)]
pub struct PlanEdit {
    pub bpm: i32,
    pub keyscale: String,
    pub timesignature: String,
    pub planned_caption: String,
    pub duration: f64,
    pub vocal_language: String,
}

pub struct GenerateView {
    // Draft parameters (mutable form state, never bound to displayed song metadata).
    pub model: String,
    pub caption: String,
    pub lyrics: LyricsDraft,
    pub seed: i64,
    pub seed_mode: SeedMode,
    pub seed_locked: bool,
    pub max_duration: f64,
    pub dit_steps: i32,
    pub dit_sampler: String,
    pub use_plan: bool,
    pub use_abc: bool,
    pub max_abc_tokens: i32,
    pub temp_enabled: bool,
    pub music_temperature: f64,
    pub plan_recipe: LMRecipe,
    pub abc_recipe: LMRecipe,
    pub music_recipe: LMRecipe,
    pub context: i32,
    pub dit_seed: i64,
    pub dit_seed_follow: bool,
    pub shift_enabled: bool,
    pub dit_shift: f64,
    pub guidance: f64,
    pub negative_caption: String,
    pub reference_audio: String,
    pub loudness_enabled: bool,
    pub loudness_target: f64,
    pub precision: String,
    pub attention: String,
    pub kernel_flags: String,
    pub offload_mode: String,
    pub streaming: bool,
    pub checkpoint_interval: f64,
    pub score: String,
    pub score_semitones: i32,
    pub score_octaves: i32,
    // Workflow state.
    pub plan_mode: bool,
    pub plan_job: Option<String>,
    pub plan: Option<PlanResult>,
    pub plan_edit: PlanEdit,
    pub adv_open: bool,
    pub adv_tab: AdvTab,
    pub submitting: bool,
    pub message: Option<(bool, String)>,
}

impl GenerateView {
    pub fn new() -> Self {
        let recipe = |t: f64, k: i32, p: f64, pen: f64, w: i32| LMRecipe {
            temperature: t,
            top_k: k,
            top_p: p,
            penalty: pen,
            window: w,
        };
        Self {
            model: String::new(),
            caption: String::new(),
            lyrics: LyricsDraft::default(),
            seed: 42,
            seed_mode: SeedMode::Fixed,
            seed_locked: false,
            max_duration: 340.0,
            dit_steps: 15,
            dit_sampler: "ab3".to_string(),
            use_plan: true,
            use_abc: false,
            max_abc_tokens: 8192,
            temp_enabled: false,
            music_temperature: 1.0,
            plan_recipe: recipe(1.0, 30, 0.9, 1.0, 0),
            abc_recipe: recipe(0.7, 30, 0.9, 1.005, 100),
            music_recipe: recipe(1.0, 100, 0.95, 1.2, 50),
            context: 10240,
            dit_seed: 42,
            dit_seed_follow: true,
            shift_enabled: false,
            dit_shift: 1.0,
            guidance: 1.0,
            negative_caption: String::new(),
            reference_audio: String::new(),
            loudness_enabled: false,
            loudness_target: -16.0,
            precision: String::new(),
            attention: String::new(),
            kernel_flags: String::new(),
            offload_mode: String::new(),
            streaming: true,
            checkpoint_interval: 5.0,
            score: String::new(),
            score_semitones: 0,
            score_octaves: 0,
            plan_mode: false,
            plan_job: None,
            plan: None,
            plan_edit: PlanEdit::default(),
            adv_open: false,
            adv_tab: AdvTab::LmSampling,
            submitting: false,
            message: None,
        }
    }

    pub fn apply_defaults(&mut self, d: &Defaults) {
        if !d.model.is_empty() {
            self.model = d.model.clone();
        }
        self.seed = d.seed;
        self.dit_seed = d.dit_seed;
        self.max_duration = d.max_duration;
        self.dit_steps = d.dit_steps;
        if (1024..=16384).contains(&d.context) {
            self.context = d.context;
        }
        if !d.dit_sampler.is_empty() {
            self.dit_sampler = d.dit_sampler.clone();
        }
        self.normalize_sampler();
        self.use_plan = d.use_plan;
        self.use_abc = d.use_abc;
        if d.loudness_target != 0.0 {
            self.loudness_target = d.loudness_target;
        }
        if d.dit_shift != 0.0 {
            self.dit_shift = d.dit_shift;
        }
        if let Some(r) = d.sampling.get("plan") {
            self.plan_recipe = r.clone();
        }
        if let Some(r) = d.sampling.get("abc") {
            self.abc_recipe = r.clone();
        }
        if let Some(r) = d.sampling.get("music") {
            self.music_recipe = r.clone();
        }
    }

    /// Keep the selection inside the rendered options; anything else falls back to ab3.
    pub fn normalize_sampler(&mut self) {
        if !ALL_SAMPLERS.contains(&self.dit_sampler.as_str()) {
            self.dit_sampler = "ab3".to_string();
        }
    }

    /// Explicitly clone a song's requested parameters into the form.
    pub fn load_from_job(&mut self, job: &Job) {
        self.caption = if job.caption.is_empty() {
            job.condition.as_ref().map(|c| c.caption.clone()).unwrap_or_default()
        } else {
            job.caption.clone()
        };
        if !job.model_path.is_empty() {
            self.model = model_id(&job.model_path);
        }
        self.lyrics = LyricsDraft::from_prompt(&job.lyrics);
        self.seed = job.seed;
        self.dit_seed = job.dit_seed;
        self.dit_seed_follow = job.dit_seed == job.seed;
        self.max_duration = job.max_duration;
        self.dit_steps = job.dit_steps;
        if !job.dit_sampler.is_empty() {
            self.dit_sampler = job.dit_sampler.clone();
        }
        self.normalize_sampler();
        self.use_plan = job.use_plan;
        self.use_abc = job.use_abc;
        if job.max_abc_tokens > 0 {
            self.max_abc_tokens = job.max_abc_tokens;
        }
        if (1024..=16384).contains(&job.context) {
            self.context = job.context;
        }
        self.shift_enabled = job.dit_shift.is_some();
        if let Some(v) = job.dit_shift {
            self.dit_shift = v;
        }
        self.loudness_enabled = job.loudness_target.is_some();
        if let Some(v) = job.loudness_target {
            self.loudness_target = v;
        }
        self.streaming = job.streaming;
        if job.checkpoint_interval_seconds > 0.0 {
            self.checkpoint_interval = job.checkpoint_interval_seconds;
        }
        self.score = job.score.clone();
        self.score_semitones = job.score_semitones;
        self.score_octaves = job.score_octaves;
        if let Some(s) = &job.sampling {
            if let Some(r) = &s.plan {
                self.plan_recipe = r.clone();
            }
            if let Some(r) = &s.abc {
                self.abc_recipe = r.clone();
            }
            if let Some(r) = &s.music {
                self.music_recipe = r.clone();
            }
        }
        self.plan = job.plan.as_ref().map(|p| PlanResult {
            job_id: job.id.clone(),
            plan_text: p.plan_text.clone(),
            caption: p.caption.clone(),
            planned_caption: p.planned_caption.clone(),
            bpm: p.bpm,
            keyscale: p.keyscale.clone(),
            timesignature: p.timesignature.clone(),
            vocal_language: p.vocal_language.clone(),
            duration_seconds: p.duration_seconds,
            caption_source: p.caption_source.clone(),
            user_caption: p.user_caption.clone(),
            lyrics: p.lyrics.clone(),
            lm_seed: p.lm_seed,
            meta: p.meta.clone(),
        });
        if let Some(p) = self.plan.clone() {
            self.set_plan_edit(&p);
        }
        self.message = Some((true, format!("Loaded {} into the form", job.id)));
    }

    /// Explicitly clone a stored preset request into the form.
    pub fn load_from_request(&mut self, req: &GenerateRequest) {
        self.caption = req.caption.clone();
        self.lyrics = LyricsDraft::from_prompt(&req.lyrics);
        if let Some(v) = req.seed {
            self.seed = v;
        }
        if let Some(v) = req.dit_seed {
            self.dit_seed = v;
        }
        if let Some(v) = req.max_duration {
            self.max_duration = v;
        }
        if let Some(v) = req.dit_steps {
            self.dit_steps = v;
        }
        if !req.dit_sampler.is_empty() {
            self.dit_sampler = req.dit_sampler.clone();
        }
        self.normalize_sampler();
        if let Some(v) = req.use_plan {
            self.use_plan = v;
        }
        if let Some(v) = req.use_abc {
            self.use_abc = v;
        }
        if let Some(v) = req.context {
            if (1024..=16384).contains(&v) {
                self.context = v;
            }
        }
        self.shift_enabled = req.dit_shift.is_some();
        if let Some(v) = req.dit_shift {
            self.dit_shift = v;
        }
        self.loudness_enabled = req.loudness_target.is_some();
        if let Some(v) = req.loudness_target {
            self.loudness_target = v;
        }
        if let Some(s) = &req.sampling {
            if let Some(r) = &s.plan {
                self.plan_recipe = r.clone();
            }
            if let Some(r) = &s.abc {
                self.abc_recipe = r.clone();
            }
            if let Some(r) = &s.music {
                self.music_recipe = r.clone();
            }
        }
        if let Some(v) = req.streaming {
            self.streaming = v;
        }
        if let Some(v) = req.checkpoint_interval_seconds {
            self.checkpoint_interval = v;
        }
        self.score = req.score.clone();
        self.score_semitones = req.score_semitones.unwrap_or(0);
        self.score_octaves = req.score_octaves.unwrap_or(0);
        self.message = Some((true, "Preset loaded".to_string()));
    }

    fn set_plan_edit(&mut self, p: &PlanResult) {
        self.plan_edit = PlanEdit {
            bpm: p.bpm.unwrap_or(0),
            keyscale: p.keyscale.clone(),
            timesignature: p.timesignature.clone(),
            planned_caption: p.planned_caption.clone(),
            duration: p.duration_seconds,
            vocal_language: p.vocal_language.clone(),
        };
    }

    pub fn set_plan_result(&mut self, id: &str, res: Result<PlanResult, String>) {
        if self.plan_job.as_deref() != Some(id) {
            return;
        }
        self.submitting = false;
        match res {
            Ok(plan) => {
                self.set_plan_edit(&plan);
                self.plan = Some(plan);
                self.message = Some((true, "Plan ready; edit it and render audio".to_string()));
            }
            Err(err) => self.message = Some((false, err)),
        }
    }

    pub fn set_result(&mut self, result: Result<Job, String>) {
        self.submitting = false;
        match result {
            Ok(job) => self.message = Some((true, format!("Queued {}", job.id))),
            Err(err) => self.message = Some((false, err)),
        }
    }

    pub fn next_seed(&mut self) {
        if self.seed_locked {
            return;
        }
        self.seed = match self.seed_mode {
            SeedMode::Fixed => self.seed,
            SeedMode::Increment => self.seed.wrapping_add(1),
            SeedMode::Random => rand_seed(),
        };
    }

    fn sampling(&self) -> Option<SamplingRequest> {
        Some(SamplingRequest {
            plan: Some(self.plan_recipe.clone()),
            abc: Some(self.abc_recipe.clone()),
            music: Some(self.music_recipe.clone()),
        })
    }

    pub fn to_request(&self) -> GenerateRequest {
        GenerateRequest {
            caption: self.caption.trim().to_string(),
            lyrics: self.lyrics.to_prompt(),
            seed: Some(self.seed),
            dit_seed: Some(if self.dit_seed_follow { self.seed } else { self.dit_seed }),
            sampling: self.sampling(),
            dit_steps: Some(self.dit_steps),
            dit_sampler: self.dit_sampler.clone(),
            dit_shift: self.shift_enabled.then_some(self.dit_shift),
            guidance: Some(self.guidance),
            negative_caption: self.negative_caption.clone(),
            reference_audio: self.reference_audio.clone(),
            loudness_target: self.loudness_enabled.then_some(self.loudness_target),
            context: Some(self.context.clamp(1024, 16384)),
            max_duration: Some(self.max_duration),
            max_music_tokens: None,
            max_abc_tokens: Some(self.max_abc_tokens),
            use_plan: Some(self.use_plan),
            use_abc: Some(self.use_abc),
            music_temperature: self.temp_enabled.then_some(self.music_temperature),
            precision: self.precision.clone(),
            attention: self.attention.clone(),
            kernel_flags: self.kernel_flags.clone(),
            offload_mode: self.offload_mode.clone(),
            model: self.model.clone(),
            streaming: Some(self.streaming),
            checkpoint_interval_seconds: Some(self.checkpoint_interval),
            score: self.score.trim().to_string(),
            score_semitones: Some(self.score_semitones),
            score_octaves: Some(self.score_octaves),
        }
    }

    pub fn to_plan_request(&self) -> PlanRequest {
        PlanRequest {
            caption: self.caption.trim().to_string(),
            lyrics: self.lyrics.to_prompt(),
            seed: Some(self.seed),
            sampling: self.sampling(),
            max_duration: Some(self.max_duration),
            use_plan: Some(self.use_plan),
            context: Some(self.context.clamp(1024, 16384)),
            model: self.model.clone(),
        }
    }

    pub fn to_render_plan(&self) -> Option<RenderPlanRequest> {
        let mut plan = self.plan.clone()?;
        if self.plan_edit.bpm > 0 {
            plan.bpm = Some(self.plan_edit.bpm);
        }
        plan.keyscale = self.plan_edit.keyscale.clone();
        plan.timesignature = self.plan_edit.timesignature.clone();
        plan.planned_caption = self.plan_edit.planned_caption.clone();
        plan.caption = self.plan_edit.planned_caption.clone();
        plan.duration_seconds = self.plan_edit.duration;
        plan.vocal_language = self.plan_edit.vocal_language.clone();
        Some(RenderPlanRequest {
            plan: Some(plan),
            dit_steps: Some(self.dit_steps),
            dit_sampler: self.dit_sampler.clone(),
            dit_seed: Some(if self.dit_seed_follow { self.seed } else { self.dit_seed }),
            dit_shift: self.shift_enabled.then_some(self.dit_shift),
            loudness_target: self.loudness_enabled.then_some(self.loudness_target),
            model: self.model.clone(),
            streaming: Some(self.streaming),
            score: self.score.trim().to_string(),
            score_semitones: Some(self.score_semitones),
            score_octaves: Some(self.score_octaves),
        })
    }

    pub fn show(&mut self, ui: &mut Ui, status: Option<&Status>, active: Option<&JobDetail>) -> Option<GenerateAction> {
        let model_ready = status
            .map(|s| {
                s.models
                    .iter()
                    .find(|m| m.id == self.model)
                    .map(|m| m.ready)
                    .unwrap_or(s.model_ready)
            })
            .unwrap_or(false);
        let caps = status.map(|s| s.runtime.clone()).unwrap_or_default();
        let mut action: Option<GenerateAction> = None;

        ui.horizontal(|ui| {
            THEME.section_title(ui, "Generate");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if model_ready {
                    THEME.pill(ui, "model ready", COL_GREEN);
                } else {
                    THEME.pill(ui, "model missing", COL_RED);
                }
            });
        });
        THEME.hairline(ui);

        if let Some((ok, msg)) = &self.message {
            message_banner(ui, *ok, msg);
        }

        if let Some(s) = status {
            if s.models.len() > 1 {
                ui.label(THEME.muted(
                    "Switching model reloads the LM, DiT and decoder: 1-2m load.",
                ));
                ui.horizontal(|ui| {
                    ui.label(THEME.muted("Model"));
                    egui::ComboBox::from_id_salt("model_select")
                        .width(220.0)
                        .selected_text(if self.model.is_empty() {
                            "default".to_string()
                        } else {
                            self.model.clone()
                        })
                        .show_ui(ui, |ui| {
                            for model in &s.models {
                                let label = if model.ready {
                                    model.id.clone()
                                } else {
                                    format!("{} (not installed)", model.id)
                                };
                                ui.selectable_value(&mut self.model, model.id.clone(), label);
                            }
                        });
                });
            }
            let selected = s
                .models
                .iter()
                .find(|m| m.id == self.model)
                .or_else(|| s.models.first());
            if let Some(model) = selected {
                if !model.ready {
                    if model.download_state == "downloading" {
                        let frac = if model.expected_bytes > 0 {
                            (model.downloaded_bytes as f32 / model.expected_bytes as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .desired_width(f32::INFINITY)
                                .text(format!(
                                    "{} / ~{}",
                                    fmt_bytes(model.downloaded_bytes),
                                    fmt_bytes(model.expected_bytes)
                                )),
                        );
                        if ui.small_button("Cancel download").clicked() {
                            action = Some(GenerateAction::CancelDownload(model.id.clone()));
                        }
                    } else {
                        ui.label(
                            RichText::new(format!("{} is not installed: ~15 GB of weights are required.", model.id))
                                .small()
                                .color(THEME.status_warn),
                        );
                        if ui.button("Download now").clicked() {
                            action = Some(GenerateAction::Download(model.id.clone()));
                        }
                    }
                    if !model.download_message.is_empty() && model.download_state != "downloading" {
                        ui.label(THEME.muted(model.download_message.clone()));
                    }
                }
            }
        }

        ui.label(THEME.muted("Style caption"));
        ui.add(
            egui::TextEdit::multiline(&mut self.caption)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .hint_text("Slow-burning electric blues, singing lead guitar, soulful male vocals"),
        );

        ui.horizontal(|ui| {
            ui.label(THEME.muted("Lyrics"));
            lyrics::conventions_hint(ui);
        });
        lyrics::show(ui, &mut self.lyrics);

        ui.horizontal(|ui| {
            ui.label(THEME.muted("Seed"));
            ui.add_enabled(
                !self.seed_locked,
                egui::DragValue::new(&mut self.seed).speed(1).range(0..=u32::MAX as i64),
            );
            egui::ComboBox::from_id_salt("seed_mode")
                .width(88.0)
                .selected_text(match self.seed_mode {
                    SeedMode::Fixed => "fixed",
                    SeedMode::Increment => "increment",
                    SeedMode::Random => "random",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.seed_mode, SeedMode::Fixed, "fixed");
                    ui.selectable_value(&mut self.seed_mode, SeedMode::Random, "random");
                    ui.selectable_value(&mut self.seed_mode, SeedMode::Increment, "increment");
                });
            let lock = if self.seed_locked { "🔒" } else { "🔓" };
            if ui.small_button(lock).on_hover_text("Lock the seed across generations").clicked() {
                self.seed_locked = !self.seed_locked;
            }
            if ui.small_button("🎲").on_hover_text("Draw a new seed").clicked() {
                self.seed = rand_seed();
            }
        });

        ui.horizontal(|ui| {
            ui.label(THEME.muted("Duration"));
            ui.add(
                egui::DragValue::new(&mut self.max_duration)
                    .speed(5.0)
                    .range(5.0..=340.0)
                    .suffix(" s"),
            );
            ui.label(THEME.muted("cap; the plan decides the song length"));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.streaming, "Live Preview")
                .on_hover_text("Stream audio while it renders (default on). Uncheck to render the whole song at once.");
            ui.label(THEME.muted("checkpoint every"));
            ui.add(
                egui::DragValue::new(&mut self.checkpoint_interval)
                    .speed(0.5)
                    .range(0.05..=3600.0)
                    .suffix(" s"),
            );
            if self.checkpoint_interval < 1.0 {
                ui.label(RichText::new("sub-second saves cost disk/I/O").small().color(THEME.status_warn));
            }
        });

        ui.horizontal(|ui| {
            ui.checkbox(&mut self.use_plan, "Plan (CoT)");
            ui.checkbox(&mut self.plan_mode, "Two-stage")
                .on_hover_text("Generate the plan, edit it, then render audio");
        });
        if self.plan_mode {
            self.plan_workflow(ui, active);
        }

        ui.horizontal(|ui| {
            ui.checkbox(&mut self.use_abc, "ABC score");
            if self.use_abc {
                ui.label(THEME.muted("max tokens"));
                ui.add(egui::DragValue::new(&mut self.max_abc_tokens).speed(64).range(256..=8192));
            }
        });
        if status.map(|s| s.experimental_score_edit).unwrap_or(false) {
            ui.collapsing("Given score (experimental ABC condition)", |ui| {
                ui.label(THEME.muted("K: line + complete bars; requires full LM+CUDA validation"));
                ui.add(
                    egui::TextEdit::multiline(&mut self.score)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .hint_text("X:1\nT:Title\nM:4/4\nL:1/8\nK:C\nCDEF GABC |"),
                );
                ui.horizontal(|ui| {
                    ui.label(THEME.muted("semitones"));
                    ui.add(egui::DragValue::new(&mut self.score_semitones).speed(1).range(-12..=12));
                    ui.label(THEME.muted("octaves"));
                    ui.add(egui::DragValue::new(&mut self.score_octaves).speed(1).range(-2..=2));
                });
            });
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.temp_enabled, "Temp");
            if self.temp_enabled {
                ui.add(egui::Slider::new(&mut self.music_temperature, 0.1..=2.0).show_value(true));
            }
        });

        self.advanced(ui, &caps);

        let can_submit = model_ready
            && !self.caption.trim().is_empty()
            && !self.submitting
            && (!self.plan_mode || self.plan.is_some());
        let label = if self.submitting {
            "Submitting…"
        } else if self.plan_mode && self.plan.is_none() {
            "Generate Plan (CoT)"
        } else if self.plan_mode {
            "Render Audio"
        } else {
            "Generate song"
        };
        ui.add_space(2.0);
        if THEME.primary_button(ui, can_submit, label).clicked() {
            self.submitting = true;
            self.message = None;
            if self.plan_mode && self.plan.is_none() {
                action = Some(GenerateAction::Plan(self.to_plan_request()));
            } else if self.plan_mode {
                if let Some(req) = self.to_render_plan() {
                    action = Some(GenerateAction::RenderPlan(req));
                } else {
                    self.submitting = false;
                    self.message = Some((false, "Plan values are incomplete".to_string()));
                }
            } else {
                action = Some(GenerateAction::Generate(self.to_request()));
            }
        }
        if let Some((ok, msg)) = &self.message {
            message_banner(ui, *ok, msg);
        }

        self.live_panel(ui, status, active);
        action
    }

    fn plan_workflow(&mut self, ui: &mut Ui, active: Option<&JobDetail>) {
        match self.plan.clone() {
            None => {
                let running = self
                    .plan_job
                    .as_deref()
                    .map(|id| active.map(|d| d.job.id == id && d.job.state == "running").unwrap_or(false))
                    .unwrap_or(false);
                if running {
                    ui.label(THEME.muted("Writing the plan…"));
                } else {
                    ui.label(THEME.muted("Stage 1: the LM writes a plan you can edit before rendering."));
                }
            }
            Some(plan) => {
                THEME.card(ui, |ui| {
                    ui.horizontal(|ui| {
                        THEME.section_title(ui, "Plan");
                        ui.label(THEME.muted(format!("source: {}", plan.caption_source)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Discard").clicked() {
                                self.plan = None;
                                self.plan_job = None;
                            }
                        });
                    });
                    egui::Grid::new("plan_edit_grid").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
                        ui.label(THEME.muted("BPM"));
                        ui.add(egui::DragValue::new(&mut self.plan_edit.bpm).speed(1).range(0..=300));
                        ui.end_row();
                        ui.label(THEME.muted("Key"));
                        ui.add(egui::TextEdit::singleline(&mut self.plan_edit.keyscale).desired_width(120.0));
                        ui.end_row();
                        ui.label(THEME.muted("Meter"));
                        ui.add(egui::TextEdit::singleline(&mut self.plan_edit.timesignature).desired_width(120.0));
                        ui.end_row();
                        ui.label(THEME.muted("Language"));
                        ui.add(egui::TextEdit::singleline(&mut self.plan_edit.vocal_language).desired_width(120.0));
                        ui.end_row();
                        ui.label(THEME.muted("Duration"));
                        ui.add(egui::DragValue::new(&mut self.plan_edit.duration).speed(1.0).range(5.0..=600.0).suffix(" s"));
                        ui.end_row();
                    });
                    ui.label(THEME.muted("Planned caption"));
                    ui.add(
                        egui::TextEdit::multiline(&mut self.plan_edit.planned_caption)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY),
                    );
                    ui.collapsing("Raw plan", |ui| {
                        ui.add(egui::Label::new(THEME.mono(plan.plan_text.clone())).selectable(true).wrap());
                        ui.label(THEME.muted("Edit the structured fields above; they are applied to this plan on render."));
                    });
                });
            }
        }
    }

    fn advanced(&mut self, ui: &mut Ui, caps: &crate::api::RuntimeCaps) {
        egui::CollapsingHeader::new("Advanced / Technical")
            .default_open(self.adv_open)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (tab, label) in [
                        (AdvTab::LmSampling, "LM Sampling"),
                        (AdvTab::DiTScheduler, "DiT & Scheduler"),
                        (AdvTab::Conditioning, "Conditioning"),
                        (AdvTab::Runtime, "Runtime"),
                    ] {
                        ui.selectable_value(&mut self.adv_tab, tab, label);
                    }
                });
                THEME.hairline(ui);
                match self.adv_tab {
                    AdvTab::LmSampling => self.tab_lm(ui),
                    AdvTab::DiTScheduler => self.tab_dit(ui, caps),
                    AdvTab::Conditioning => self.tab_conditioning(ui, caps),
                    AdvTab::Runtime => self.tab_runtime(ui, caps),
                }
            });
    }

    fn recipe_group(ui: &mut Ui, name: &str, recipe: &mut LMRecipe) {
        ui.label(RichText::new(name).strong().small().color(COL_ACCENT));
        egui::Grid::new(format!("recipe_{name}")).num_columns(2).spacing([10.0, 3.0]).show(ui, |ui| {
            ui.label(THEME.muted("temp"));
            ui.add(egui::DragValue::new(&mut recipe.temperature).speed(0.01).range(0.05..=2.0));
            ui.end_row();
            ui.label(THEME.muted("top_k"));
            ui.add(egui::DragValue::new(&mut recipe.top_k).speed(1).range(1..=1000));
            ui.end_row();
            ui.label(THEME.muted("top_p"));
            ui.add(egui::DragValue::new(&mut recipe.top_p).speed(0.01).range(0.01..=1.0));
            ui.end_row();
            ui.label(THEME.muted("rep_penalty"));
            ui.add(egui::DragValue::new(&mut recipe.penalty).speed(0.005).range(1.0..=2.0));
            ui.end_row();
            ui.label(THEME.muted("rep_window"));
            ui.add(egui::DragValue::new(&mut recipe.window).speed(1).range(0..=100));
            ui.end_row();
        });
    }

    fn tab_lm(&mut self, ui: &mut Ui) {
        Self::recipe_group(ui, "Plan", &mut self.plan_recipe);
        Self::recipe_group(ui, "ABC", &mut self.abc_recipe);
        Self::recipe_group(ui, "Music", &mut self.music_recipe);
        ui.separator();
        egui::Grid::new("lm_extra").num_columns(2).spacing([10.0, 3.0]).show(ui, |ui| {
            ui.label(THEME.muted("context tokens"));
            ui.add(egui::DragValue::new(&mut self.context).speed(128).range(1024..=16384));
            ui.end_row();
            ui.label(THEME.muted("lm_seed"));
            ui.label(THEME.mono(format!("{} (the Seed field)", self.seed)));
            ui.end_row();
        });
    }

    fn tab_dit(&mut self, ui: &mut Ui, caps: &crate::api::RuntimeCaps) {
        egui::Grid::new("dit_grid").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            ui.label(THEME.muted("sampler"));
            egui::ComboBox::from_id_salt("dit_sampler")
                .width(220.0)
                .selected_text(sampler_label(&self.dit_sampler))
                .show_ui(ui, |ui| {
                    sampler_options(ui, &mut self.dit_sampler, &caps.supported_samplers);
                });
            ui.end_row();
            ui.label(THEME.muted("steps"));
            ui.add(egui::DragValue::new(&mut self.dit_steps).speed(1).range(1..=100));
            ui.end_row();
            ui.label(THEME.muted("guidance"));
            ui.horizontal(|ui| {
                ui.add_enabled(false, egui::DragValue::new(&mut self.guidance).speed(0.05).range(1.0..=20.0));
                ui.label(THEME.muted("fixed at 1 by the evaluated recipe"));
            });
            ui.end_row();
            ui.label(THEME.muted("shift"));
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.shift_enabled, "");
                ui.add_enabled(
                    self.shift_enabled,
                    egui::DragValue::new(&mut self.dit_shift).speed(0.02).range(0.05..=10.0),
                );
            });
            ui.end_row();
            ui.label(THEME.muted("dit_seed"));
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.dit_seed_follow, "follow Seed");
                ui.add_enabled(
                    !self.dit_seed_follow,
                    egui::DragValue::new(&mut self.dit_seed).speed(1).range(0..=u32::MAX as i64),
                );
            });
            ui.end_row();
            ui.label(THEME.muted("checkpoint cadence"));
            ui.horizontal(|ui| {
                if ui.small_button("5 s (default)").clicked() {
                    self.checkpoint_interval = 5.0;
                }
                if ui.small_button("30 s").clicked() {
                    self.checkpoint_interval = 30.0;
                }
                ui.add(
                    egui::DragValue::new(&mut self.checkpoint_interval)
                        .speed(0.25)
                        .range(0.05..=3600.0)
                        .suffix(" s"),
                );
                if self.checkpoint_interval < 1.0 {
                    ui.label(RichText::new("sub-second saves cost disk/I/O").small().color(THEME.status_warn));
                }
            });
            ui.end_row();
        });
    }

    fn tab_conditioning(&mut self, ui: &mut Ui, caps: &crate::api::RuntimeCaps) {
        let neg_ok = caps.negative_caption_supported;
        let ref_ok = caps.reference_audio_supported;
        ui.label(THEME.muted("negative caption"));
        ui.add_enabled(
            neg_ok,
            egui::TextEdit::singleline(&mut self.negative_caption).hint_text("not supported by this DiT"),
        );
        ui.label(THEME.muted("reference audio / stem path"));
        ui.add_enabled(
            ref_ok,
            egui::TextEdit::singleline(&mut self.reference_audio).hint_text("not supported by the whole-song renderer"),
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.loudness_enabled, "Loudness target");
            ui.add_enabled(
                self.loudness_enabled,
                egui::DragValue::new(&mut self.loudness_target).speed(0.5).range(-40.0..=-5.0).suffix(" LUFS"),
            );
        });
    }

    fn tab_runtime(&mut self, ui: &mut Ui, caps: &crate::api::RuntimeCaps) {
        egui::Grid::new("runtime_grid").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            ui.label(THEME.muted("decoder precision"));
            egui::ComboBox::from_id_salt("precision")
                .selected_text(if self.precision.is_empty() { "auto".to_string() } else { self.precision.clone() })
                .show_ui(ui, |ui| {
                    for (v, label) in [("", "auto"), ("fp16", "fp16"), ("fp32", "fp32")] {
                        ui.selectable_value(&mut self.precision, v.to_string(), label);
                    }
                });
            ui.end_row();
            ui.label(THEME.muted("attention / kernel"));
            egui::ComboBox::from_id_salt("attention")
                .selected_text(if self.attention.is_empty() { "auto".to_string() } else { self.attention.clone() })
                .show_ui(ui, |ui| {
                    for (v, label) in [("", "auto"), ("sdpa", "sdpa"), ("flash-attn", "flash-attn")] {
                        ui.selectable_value(&mut self.attention, v.to_string(), label);
                    }
                });
            ui.end_row();
            ui.label(THEME.muted("kernel flags"));
            ui.add(
                egui::TextEdit::singleline(&mut self.kernel_flags)
                    .hint_text("ACEMUSIC_COMPILE=1, ACEMUSIC_LOW_VRAM=1"),
            );
            ui.end_row();
            ui.label(THEME.muted("offload mode"));
            egui::ComboBox::from_id_salt("offload")
                .selected_text(if self.offload_mode.is_empty() { "auto".to_string() } else { self.offload_mode.clone() })
                .show_ui(ui, |ui| {
                    for (v, label) in [("", "auto"), ("resident", "resident"), ("low-vram", "low-vram")] {
                        ui.selectable_value(&mut self.offload_mode, v.to_string(), label);
                    }
                });
            ui.end_row();
        });
        ui.add_space(4.0);
        ui.label(THEME.muted(format!(
            "causal_conv1d: {} · flash_attn: {} · triton: {}",
            yes_no(caps.causal_conv1d),
            yes_no(caps.flash_attn),
            yes_no(caps.triton)
        )));
    }

    fn live_panel(&self, ui: &mut Ui, status: Option<&Status>, active: Option<&JobDetail>) {
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            THEME.section_title(ui, "Live");
            if let Some(s) = status {
                if s.busy {
                    THEME.pill(ui, "generating", COL_GREEN);
                } else {
                    THEME.pill(ui, "idle", COL_MUTED);
                }
                if s.queue_depth > 0 {
                    THEME.pill(ui, &format!("+{} queued", s.queue_depth), COL_ACCENT);
                }
            }
        });
        match active {
            Some(detail) if detail.job.state == "running" || detail.job.state == "queued" => {
                let job = &detail.job;
                ui.label(RichText::new(&job.caption).small().color(COL_MUTED));
                ui.add_space(2.0);
                stepper(ui, job);
                let frac = (job.stage_index as f32 / 4.0).clamp(0.0, 1.0);
                ui.add(
                    egui::ProgressBar::new(frac).animate(job.state == "running").text(
                        RichText::new(format!("{} · {:.0}s elapsed", job.stage_detail, job.elapsed_seconds)).small(),
                    ),
                );
                ui.label(
                    RichText::new(format!(
                        "{} · seed {} · started {}",
                        job.id,
                        job.seed,
                        if job.started_at.len() >= 19 { &job.started_at[11..19] } else { "—" }
                    ))
                    .small()
                    .color(COL_MUTED),
                );
                ui.add_space(2.0);
                super::job_log(ui, &detail.log_tail, 150.0);
            }
            Some(detail) => {
                let job = &detail.job;
                ui.label(
                    RichText::new(format!(
                        "Last: {} · {} · {}",
                        super::state_label(&job.state),
                        if job.duration_seconds > 0.0 { fmt_clock(job.duration_seconds) } else { "—".to_string() },
                        job.id
                    ))
                    .small()
                    .color(COL_MUTED),
                );
            }
            None => {
                ui.label(RichText::new("No active generation. Fill in the prompt and hit Generate.").small().color(COL_MUTED));
            }
        }
    }
}

pub const ALL_SAMPLERS: [&str; 3] = ["ab3", "euler", "midpoint"];

/// Human-readable label for a sampler key; the key itself stays the submitted value.
pub fn sampler_label(key: &str) -> &'static str {
    match key {
        "ab3" => "Balanced (Default - best flow)",
        "euler" => "Fast Draft (Quickest, rougher)",
        "rk4" => "Clean Vocals (Higher precision, slower)",
        "heun" => "Crisp (Cleaner edges)",
        "midpoint" => "Steady (Medium quality)",
        "dopri5" => "Max Detail (Slowest, adaptive)",
        _ => "Unknown sampler",
    }
}

/// Sampler options: human-readable labels, exact keys as values. Options the backend's
/// flow solver does not implement are shown disabled instead of failing on submit.
pub fn sampler_options(ui: &mut Ui, current: &mut String, supported: &[String]) {
    let is_supported = |key: &str| {
        if supported.is_empty() {
            matches!(key, "ab3" | "euler")
        } else {
            supported.iter().any(|s| s == key)
        }
    };
    for key in ALL_SAMPLERS {
        if is_supported(key) {
            ui.selectable_value(current, key.to_string(), sampler_label(key));
        } else {
            ui.add_enabled(
                false,
                egui::Button::new(RichText::new(format!("{} · unavailable", sampler_label(key))).weak()),
            )
            .on_disabled_hover_text("This backend's flow solver does not implement this sampler");
        }
    }
}

fn yes_no(v: bool) -> &'static str {
    if v {
        "yes"
    } else {
        "no"
    }
}

/// Directory name of a model path, e.g. /models/king-balance-preview -> king-balance-preview.
pub fn model_id(path: &str) -> String {
    path.trim_end_matches('/').rsplit('/').next().unwrap_or(path).to_string()
}

fn rand_seed() -> i64 {
    let mut buf = [0u8; 4];
    if getrandom(&mut buf) {
        u32::from_le_bytes(buf) as i64
    } else {
        (js_now_ms() & 0xffff_ffff) as i64
    }
}

fn getrandom(buf: &mut [u8; 4]) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(window) = web_sys::window() {
            if let Some(crypto) = window.crypto().ok() {
                return crypto.get_random_values_with_u8_array(buf).is_ok();
            }
        }
        return false;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        buf.copy_from_slice(&nanos.to_le_bytes());
        true
    }
}

fn js_now_ms() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        return js_sys::Date::now() as u64;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0
    }
}

/// Error/success banner shown at both ends of the rail so it is never missed.
fn message_banner(ui: &mut Ui, ok: bool, msg: &str) {
    let color = if ok { COL_GREEN } else { COL_RED };
    egui::Frame::new()
        .fill(if ok {
            egui::Color32::TRANSPARENT
        } else {
            egui::Color32::from_rgba_unmultiplied(0xd9, 0x53, 0x4f, 22)
        })
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.add(egui::Label::new(RichText::new(msg).small().color(color)).wrap());
        });
}
