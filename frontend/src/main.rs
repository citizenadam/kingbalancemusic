mod api;
mod audio;
mod lyrics;
mod theme;
mod views;

use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use egui::RichText;

use api::{Api, ApiEvent, BackendWarning, ClipMarkers, DiagnosticsResponse, Job, JobDetail, Preset, QueueResponse, Status, Waveform};
use audio::AudioPlayer;
use theme::THEME;
use views::detail::{DetailAction, DetailView};
use views::generate::{GenerateAction, GenerateView};
use views::jobs::LibraryView;
use views::queue::{QueueAction, QueueView};

struct Inflight {
    status: bool,
    jobs: bool,
    detail: bool,
    waveform: bool,
    markers: bool,
    plan: bool,
    queue: bool,
    presets: bool,
    diagnostics: bool,
}

pub struct App {
    rx: Receiver<ApiEvent>,
    api: Api,
    status: Option<Status>,
    connected: bool,
    last_poll: f64,
    last_detail_poll: f64,
    last_queue_poll: f64,
    jobs: Vec<Job>,
    selected: Option<String>,
    detail: Option<JobDetail>,
    waveform: Option<Waveform>,
    markers: Option<ClipMarkers>,
    waveform_for: String,
    defaults_applied: bool,
    gen: GenerateView,
    detail_view: DetailView,
    library: LibraryView,
    queue_view: QueueView,
    queue: Option<QueueResponse>,
    presets: Vec<Preset>,
    presets_loaded: bool,
    diag: Option<DiagnosticsResponse>,
    diag_open: bool,
    audio: AudioPlayer,
    inflight: Inflight,
    toast: Option<(bool, String)>,
    gpu_confirm: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        THEME.apply(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let api = Api::new(tx, cc.egui_ctx.clone());
        api.status();
        api.jobs();
        api.presets();
        Self {
            rx,
            api,
            status: None,
            connected: false,
            last_poll: 0.0,
            last_detail_poll: -100.0,
            last_queue_poll: -100.0,
            jobs: Vec::new(),
            selected: None,
            detail: None,
            waveform: None,
            markers: None,
            waveform_for: String::new(),
            defaults_applied: false,
            gen: GenerateView::new(),
            detail_view: DetailView::new(),
            library: LibraryView::new(),
            queue_view: QueueView::new(),
            queue: None,
            presets: Vec::new(),
            presets_loaded: false,
            diag: None,
            diag_open: false,
            audio: AudioPlayer::new(),
            inflight: Inflight {
                status: true,
                jobs: true,
                detail: false,
                waveform: false,
                markers: false,
                plan: false,
                queue: false,
                presets: true,
                diagnostics: false,
            },
            toast: None,
            gpu_confirm: false,
        }
    }

    fn select(&mut self, id: String) {
        if self.selected.as_deref() == Some(id.as_str()) {
            return;
        }
        self.selected = Some(id);
        self.detail = None;
        self.waveform = None;
        self.markers = None;
        self.waveform_for.clear();
        self.last_detail_poll = -100.0;
    }

    fn reset_poll(&mut self) {
        self.last_poll = -100.0;
        self.last_detail_poll = -100.0;
    }

    fn drain_events(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                ApiEvent::Status(res) => {
                    self.inflight.status = false;
                    match res {
                        Ok(s) => {
                            self.connected = true;
                            if !self.defaults_applied {
                                self.gen.apply_defaults(&s.defaults);
                                self.defaults_applied = true;
                            }
                            let active = s.active_job_id.clone();
                            self.status = Some(s);
                            if self.selected.is_none() && !active.is_empty() {
                                self.select(active);
                            }
                        }
                        Err(_) => self.connected = false,
                    }
                }
                ApiEvent::Jobs(res) => {
                    self.inflight.jobs = false;
                    match res {
                        Ok(jobs) => {
                            self.connected = true;
                            self.jobs = jobs;
                            if self.selected.is_none() {
                                let active = self
                                    .status
                                    .as_ref()
                                    .map(|s| s.active_job_id.clone())
                                    .unwrap_or_default();
                                if !active.is_empty() {
                                    self.select(active);
                                } else if let Some(first) = self.jobs.first() {
                                    self.select(first.id.clone());
                                }
                            }
                        }
                        Err(_) => self.connected = false,
                    }
                }
                ApiEvent::Detail(id, res) => {
                    self.inflight.detail = false;
                    if self.selected.as_deref() == Some(id.as_str()) {
                        match res {
                            Ok(d) => {
                                if d.job.id != self.waveform_for {
                                    self.waveform = None;
                                    self.markers = None;
                                }
                                self.detail_view.reset_for(&d.job);
                                self.detail = Some(d);
                            }
                            Err(err) => self.toast = Some((false, format!("detail: {err}"))),
                        }
                    }
                }
                ApiEvent::Waveform(id, res) => {
                    self.inflight.waveform = false;
                    match res {
                        Ok(w) => {
                            if self.detail.as_ref().map(|d| d.job.id.as_str()) == Some(id.as_str()) {
                                self.waveform = Some(w);
                                self.waveform_for = id;
                            }
                        }
                        Err(err) => self.toast = Some((false, format!("waveform: {err}"))),
                    }
                }
                ApiEvent::Markers(id, res) => {
                    self.inflight.markers = false;
                    match res {
                        Ok(m) => {
                            if self.detail.as_ref().map(|d| d.job.id.as_str()) == Some(id.as_str()) {
                                self.markers = Some(m);
                            }
                        }
                        Err(err) => self.toast = Some((false, format!("markers: {err}"))),
                    }
                }
                ApiEvent::Created(res) => {
                    if let Ok(job) = &res {
                        self.select(job.id.clone());
                        self.reset_poll();
                        self.gen.next_seed();
                    }
                    self.gen.set_result(res);
                }
                ApiEvent::Rerendered(res) => match res {
                    Ok(job) => {
                        self.toast = Some((true, format!("Re-render queued: {}", job.id)));
                        self.select(job.id);
                        self.reset_poll();
                    }
                    Err(err) => self.toast = Some((false, err)),
                },
                ApiEvent::Cancelled(res) => {
                    self.toast = Some(match res {
                        Ok(()) => (true, "Cancellation requested".to_string()),
                        Err(err) => (false, err),
                    });
                    self.reset_poll();
                }
                ApiEvent::Deleted(res) => {
                    match res {
                        Ok(id) => {
                            if self.selected.as_deref() == Some(id.as_str()) {
                                self.selected = None;
                                self.detail = None;
                                self.waveform = None;
                                self.markers = None;
                                self.waveform_for.clear();
                            }
                            self.toast = Some((true, format!("Deleted {id}")));
                        }
                        Err(err) => self.toast = Some((false, err)),
                    }
                    self.reset_poll();
                }
                ApiEvent::GpuState(res) => match res {
                    Ok(paused) => {
                        self.toast = Some((
                            true,
                            if paused {
                                "GPU paused: queued jobs will not start until resumed".to_string()
                            } else {
                                "GPU resumed".to_string()
                            },
                        ));
                        self.reset_poll();
                    }
                    Err(err) => self.toast = Some((false, err)),
                },
                ApiEvent::DownloadAction(res) => match res {
                    Ok(model) => {
                        self.toast = Some((true, format!("Download request sent for {model}")));
                        self.reset_poll();
                    }
                    Err(err) => self.toast = Some((false, err)),
                },
                ApiEvent::PlanCreated(res) => match res {
                    Ok(job) => {
                        self.gen.plan_job = Some(job.id.clone());
                        self.gen.message = Some((true, format!("Plan job queued: {}", job.id)));
                        self.select(job.id);
                        self.reset_poll();
                    }
                    Err(err) => {
                        self.gen.submitting = false;
                        self.gen.message = Some((false, err));
                    }
                },
                ApiEvent::PlanLoaded(id, res) => {
                    self.inflight.plan = false;
                    self.gen.set_plan_result(&id, res);
                }
                ApiEvent::PlanRendered(res) => match res {
                    Ok(job) => {
                        self.gen.submitting = false;
                        self.gen.message = Some((true, format!("Render queued: {}", job.id)));
                        self.select(job.id);
                        self.reset_poll();
                    }
                    Err(err) => {
                        self.gen.submitting = false;
                        self.gen.message = Some((false, err));
                    }
                },
                ApiEvent::Presets(res) => {
                    self.inflight.presets = false;
                    match res {
                        Ok(list) => {
                            self.presets = list;
                            self.presets_loaded = true;
                        }
                        Err(err) => self.toast = Some((false, format!("presets: {err}"))),
                    }
                }
                ApiEvent::Queue(res) => {
                    self.inflight.queue = false;
                    match res {
                        Ok(q) => self.queue = Some(q),
                        Err(err) => self.toast = Some((false, format!("queue: {err}"))),
                    }
                }
                ApiEvent::Diagnostics(res) => {
                    self.inflight.diagnostics = false;
                    match res {
                        Ok(d) => self.diag = Some(d),
                        Err(err) => self.toast = Some((false, format!("diagnostics: {err}"))),
                    }
                }
            }
        }
    }

    fn poll(&mut self, ctx: &egui::Context, now: f64) {
        if !self.inflight.status && now - self.last_poll >= 0.8 {
            self.inflight.status = true;
            self.api.status();
        }
        if !self.inflight.jobs && now - self.last_poll >= 0.8 {
            self.inflight.jobs = true;
            self.api.jobs();
            self.last_poll = now;
        }
        if let Some(id) = self.selected.clone() {
            let need_detail = self.detail.as_ref().map(|d| d.job.id.as_str()) != Some(id.as_str())
                || now - self.last_detail_poll >= 0.7;
            if !self.inflight.detail && need_detail {
                self.inflight.detail = true;
                self.api.detail(&id);
                self.last_detail_poll = now;
            }
            let complete = self
                .detail
                .as_ref()
                .map(|d| d.job.has_audio && d.job.state == "complete")
                .unwrap_or(false);
            if complete && self.waveform_for != id && !self.inflight.waveform {
                self.inflight.waveform = true;
                self.api.waveform(&id);
            }
            if complete && self.markers.is_none() && !self.inflight.markers {
                self.inflight.markers = true;
                self.api.markers(&id);
            }
            // Two-stage workflow: pull the editable plan once its job is done.
            if self.gen.plan_mode && self.gen.plan.is_none() && !self.inflight.plan {
                if let Some(plan_id) = self.gen.plan_job.clone() {
                    let job = self.jobs.iter().find(|j| j.id == plan_id);
                    let done = job.map(|j| j.state == "complete" && j.has_plan).unwrap_or(false);
                    if done {
                        self.inflight.plan = true;
                        self.api.plan_result(&plan_id);
                    } else if job.map(|j| j.state == "error" || j.state == "cancelled").unwrap_or(false) {
                        self.gen.submitting = false;
                        self.gen.plan_job = None;
                        self.gen.message = Some((false, "Plan job failed; check the run log".to_string()));
                    }
                }
            }
        }
        if self.queue_view.open && !self.inflight.queue && now - self.last_queue_poll >= 1.5 {
            self.inflight.queue = true;
            self.api.queue();
            self.last_queue_poll = now;
        }
        if !self.presets_loaded && !self.inflight.presets {
            self.inflight.presets = true;
            self.api.presets();
        }
        // Honour the A/B loop while playing.
        if let (Some(a), Some(b)) = (self.detail_view.loop_a, self.detail_view.loop_b) {
            if b > a {
                if let Some(id) = self.selected.clone() {
                    let pos = self.audio.position(&id);
                    if self.audio.is_playing(&id) && (pos >= b || pos < a - 1.0) {
                        self.audio.seek(&id, a);
                    }
                }
            }
        }
        ctx.request_repaint_after(Duration::from_millis(250));
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("King Balance Studio").strong().size(16.0).color(THEME.accent_primary));
            ui.separator();
            if self.connected {
                THEME.pill(ui, "live", THEME.status_ok);
            } else {
                THEME.pill(ui, "reconnecting…", THEME.status_error);
            }
            if let Some(s) = &self.status {
                if s.model_ready && s.python_ok {
                    THEME.pill(ui, "model ready", THEME.status_ok);
                } else if !s.model_ready {
                    THEME.pill(ui, "model missing", THEME.status_error);
                } else {
                    THEME.pill(ui, "runtime missing", THEME.status_error);
                }
                if s.gpu.ok {
                    let name = s.gpu.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
                    ui.label(
                        RichText::new(format!(
                            "{} · {}% · {:.1}/{:.1} GB",
                            name,
                            s.gpu.util_pct,
                            s.gpu.mem_used_mb as f32 / 1024.0,
                            s.gpu.mem_total_mb as f32 / 1024.0
                        ))
                        .small()
                        .color(THEME.text_muted),
                    );
                }
                if s.busy {
                    THEME.pill(ui, "generating", THEME.status_ok);
                    if s.queue_depth > 0 {
                        THEME.pill(ui, &format!("+{} queued", s.queue_depth), THEME.accent_primary);
                    }
                } else {
                    THEME.pill(ui, "idle", THEME.status_idle);
                }
                let paused = s.gpu_paused;
                let busy = s.busy;
                let label = if paused { "GPU paused" } else { "GPU on" };
                let color = if paused { THEME.status_warn } else { THEME.status_ok };
                if ui
                    .add(egui::Button::new(RichText::new(label).small().color(color)))
                    .on_hover_text(if paused {
                        "Click to resume GPU work"
                    } else {
                        "Stop using the GPU, unload the model and hold queued jobs"
                    })
                    .clicked()
                {
                    if paused {
                        self.api.set_gpu(false, false);
                        self.gpu_confirm = false;
                    } else if busy && !self.gpu_confirm {
                        self.gpu_confirm = true;
                        self.toast = Some((
                            false,
                            "A job is running: click the GPU button again to stop it and pause".to_string(),
                        ));
                    } else {
                        self.api.set_gpu(true, busy);
                        self.gpu_confirm = false;
                    }
                }
                let warn_count = s.warnings.len();
                if warn_count > 0 && ui.button(format!("⚠ {warn_count} diagnostics")).clicked() {
                    self.diag_open = !self.diag_open;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(self.queue_view.open, "Queue").clicked() {
                    self.queue_view.open = !self.queue_view.open;
                }
            });
        });
    }

    fn diagnostics_window(&mut self, ctx: &egui::Context) {
        let mut open = self.diag_open;
        egui::Window::new("Diagnostics")
            .open(&mut open)
            .default_width(420.0)
            .show(ctx, |ui| {
                match &self.diag {
                    Some(d) => {
                        THEME.section_title(ui, "Runtime");
                        ui.label(THEME.muted(format!(
                            "causal_conv1d {} · flash_attn {} · triton {} · shift {:.2}",
                            yn(d.runtime.causal_conv1d),
                            yn(d.runtime.flash_attn),
                            yn(d.runtime.triton),
                            d.runtime.default_shift
                        )));
                        ui.separator();
                        THEME.section_title(ui, "Warnings");
                        warnings_list(ui, &d.warnings);
                    }
                    None => {
                        ui.label(THEME.muted("Loading diagnostics…"));
                        if !self.inflight.diagnostics {
                            self.inflight.diagnostics = true;
                            self.api.diagnostics();
                        }
                    }
                }
            });
        self.diag_open = open;
    }

    fn queue_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if !self.queue_view.open {
            return;
        }
        egui::Panel::bottom("queue_drawer")
            .resizable(true)
            .default_size(210.0)
            .frame(
                egui::Frame::new()
                    .fill(THEME.bg_panel)
                    .stroke(egui::Stroke::new(1.0, THEME.border_subtle))
                    .inner_margin(egui::Margin::symmetric(10, 8)),
            )
            .show(ui, |ui| {
                let draft = self.gen.to_request();
                if let Some(action) = self.queue_view.show(ui, self.queue.as_ref(), &self.presets, &draft) {
                    match action {
                        QueueAction::Cancel(id) => self.api.cancel(&id),
                        QueueAction::LoadPreset(req) => {
                            self.gen.load_from_request(&req);
                            self.toast = Some((true, "Preset loaded into the form".to_string()));
                        }
                        QueueAction::SavePreset(name, req) => {
                            self.api.save_preset(&api::PresetRequest { name, request: req });
                        }
                        QueueAction::CopyRequest(req) => {
                            match serde_json::to_string_pretty(&req) {
                                Ok(text) => ctx.copy_text(text),
                                Err(err) => self.toast = Some((false, format!("encode: {err}"))),
                            }
                        }
                    }
                }
            });
    }
}

fn yn(v: bool) -> &'static str {
    if v { "yes" } else { "no" }
}

fn warnings_list(ui: &mut egui::Ui, warnings: &[BackendWarning]) {
    if warnings.is_empty() {
        ui.label(THEME.muted("No backend fallbacks reported."));
        return;
    }
    for w in warnings {
        let color = match w.level.as_str() {
            "warning" => THEME.status_warn,
            "error" => THEME.status_error,
            _ => THEME.status_idle,
        };
        ui.label(RichText::new(format!("{}: {}", w.title, w.detail)).small().color(color));
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = ctx.input(|i| i.time);
        self.drain_events();
        self.poll(ctx, now);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let active_id = self.status.as_ref().map(|s| s.active_job_id.clone()).unwrap_or_default();
        let live: Option<JobDetail> = if !active_id.is_empty() {
            match &self.detail {
                Some(d) if d.job.id == active_id => Some(d.clone()),
                _ => self.jobs.iter().find(|j| j.id == active_id).map(|j| JobDetail {
                    job: j.clone(),
                    log_tail: Vec::new(),
                }),
            }
        } else {
            self.detail.clone()
        };

        egui::Panel::top("top")
            .frame(
                egui::Frame::new()
                    .fill(THEME.bg_panel)
                    .inner_margin(egui::Margin::symmetric(12, 6)),
            )
            .show(ui, |ui| self.top_bar(ui));

        self.queue_panel(ui, &ctx);

        egui::Panel::left("left")
            .resizable(true)
            .default_size(400.0)
            .min_size(340.0)
            .max_size(560.0)
            .frame(
                egui::Frame::new()
                    .fill(THEME.bg_panel)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    if let Some(action) = self.gen.show(ui, self.status.as_ref(), live.as_ref()) {
                        match action {
                            GenerateAction::Generate(req) => self.api.create(&req),
                            GenerateAction::Plan(req) => self.api.plan(&req),
                            GenerateAction::RenderPlan(req) => self.api.render_plan(&req),
                            GenerateAction::Download(id) => self.api.download_model(&id),
                            GenerateAction::CancelDownload(id) => self.api.cancel_download(&id),
                        }
                    }
                });
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(THEME.bg_canvas)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    THEME.section_title(ui, "Songs");
                    ui.label(THEME.muted(format!("{}", self.jobs.len())));
                    if let Some((ok, msg)) = self.toast.clone() {
                        ui.separator();
                        ui.label(
                            RichText::new(msg)
                                .small()
                                .color(if ok { THEME.status_ok } else { THEME.status_error }),
                        );
                    }
                });
                ui.add_space(2.0);
                if self.library.show(ui, &self.jobs, &mut self.selected) {
                    self.detail = None;
                    self.waveform = None;
                    self.markers = None;
                    self.waveform_for.clear();
                    self.last_detail_poll = -100.0;
                }
                ui.add_space(6.0);
                THEME.hairline(ui);
                let mut action: Option<DetailAction> = None;
                if let Some(detail) = &self.detail {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        action = self.detail_view.show(
                            ui,
                            detail,
                            self.waveform.as_ref(),
                            self.markers.as_ref(),
                            &mut self.audio,
                            &self.api.base,
                        );
                    });
                } else {
                    ui.label(THEME.muted("Select a song above to inspect its provenance, plan, audio and log."));
                }
                if let Some(act) = action {
                    match act {
                        DetailAction::Rerender(req) => {
                            if let Some(id) = self.selected.clone() {
                                self.api.rerender(&id, &req);
                            }
                        }
                        DetailAction::Cancel => {
                            if let Some(id) = self.selected.clone() {
                                self.api.cancel(&id);
                            }
                        }
                        DetailAction::Delete => {
                            if let Some(id) = self.selected.clone() {
                                self.api.delete(&id);
                            }
                        }
                        DetailAction::LoadIntoForm(job) => self.gen.load_from_job(&job),
                    }
                }
            });

        self.diagnostics_window(&ctx);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!("kingbalance-ui is built for wasm32 via trunk; run the Go server and open http://127.0.0.1:8080");
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast as _;
    eframe::WebLogger::init(log::LevelFilter::Info).ok();
    let web_options = eframe::WebOptions::default();
    wasm_bindgen_futures::spawn_local(async {
        let window = web_sys::window().expect("no browser window");
        let document = window.document().expect("no document");
        let canvas = document
            .get_element_by_id("the_canvas_id")
            .expect("missing #the_canvas_id canvas");
        let canvas = canvas
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#the_canvas_id is not a canvas element");
        // Size the raw canvas to the viewport at runtime; no CSS files or markup are used.
        let style = canvas.style();
        let _ = style.set_property("position", "fixed");
        let _ = style.set_property("left", "0");
        let _ = style.set_property("top", "0");
        let _ = style.set_property("width", "100vw");
        let _ = style.set_property("height", "100vh");
        let _ = style.set_property("display", "block");
        let runner = eframe::WebRunner::new();
        if let Err(err) = runner
            .start(canvas, web_options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
            .await
        {
            log::error!("failed to start egui app: {err:?}");
        }
    });
}

/// Triggers a browser download for url instead of opening a new tab.
#[cfg(target_arch = "wasm32")]
pub fn download_url(url: &str, filename: &str) {
    use wasm_bindgen::JsCast;
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let Ok(el) = doc.create_element("a") else { return };
    let Ok(anchor) = el.dyn_into::<web_sys::HtmlAnchorElement>() else {
        return;
    };
    anchor.set_href(url);
    anchor.set_download(filename);
    if let Some(body) = doc.body() {
        let _ = body.append_child(anchor.as_ref());
        anchor.click();
        let _ = body.remove_child(anchor.as_ref());
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn download_url(_url: &str, _filename: &str) {}
