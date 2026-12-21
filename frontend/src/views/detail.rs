use egui::{pos2, Align2, Color32, FontId, Rect, RichText, Stroke, Ui};

use super::jobs::{ellipsis, plan_diff_rows};
use super::{
    fmt_bytes, fmt_bytes_exact, fmt_clock, state_color, state_label, COL_ACCENT, COL_GREEN,
    COL_RED, THEME,
};
use crate::api::{
    ClipMarkers, Job, JobDetail, ReplaceSegmentRequest, RerenderRequest, RetakeRequest, Waveform,
};
use crate::audio::AudioPlayer;

pub enum DetailAction {
    Rerender(RerenderRequest),
    Retake(RetakeRequest),
    ReplaceSegment(ReplaceSegmentRequest),
    UndoEdit,
    Cancel,
    RequestSavePoint,
    CancelDiscard,
    ConfirmCancelSave(u64),
    Delete,
    CleanCheckpoint,
    SelectJob(String),
    LoadIntoForm(Job),
    Rename(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AbSlot {
    None,
    A,
    B,
}

pub struct DetailView {
    pub log_open: bool,
    pub loop_a: Option<f64>,
    pub loop_b: Option<f64>,
    pub ab_setting: AbSlot,
    pub rerender_steps: i32,
    pub rerender_sampler: String,
    pub rerender_seed: i64,
    pub rerender_shift_enabled: bool,
    pub rerender_shift: f64,
    pub rerender_loudness_enabled: bool,
    pub rerender_loudness: f64,
    pub values_loaded_for: String,
    pub confirm_delete: bool,
    pub confirm_clean: bool,
    pub cut_marker: Option<f64>,
    pub retake_seed_enabled: bool,
    pub retake_seed: i64,
    pub abc_prefix: String,
    pub title_edit: String,
    pub save_point_pending: bool,
    pub save_point_confirm: Option<(String, f64, u64)>,
    pub discard_confirm: bool,
    pub replace_feather_frames: i32,
    pub replace_wav_crossfade: f64,
    pub replace_regenerate_tokens: bool,
    pub replace_seed_synced: bool,
    pub replace_seed: i64,
    pub generate_seed: i64,
    pub confirm_undo: bool,
}

impl DetailView {
    pub fn new() -> Self {
        Self {
            log_open: false,
            loop_a: None,
            loop_b: None,
            ab_setting: AbSlot::None,
            rerender_steps: 15,
            rerender_sampler: "ab3".to_string(),
            rerender_seed: 42,
            rerender_shift_enabled: false,
            rerender_shift: 1.0,
            rerender_loudness_enabled: false,
            rerender_loudness: -16.0,
            values_loaded_for: String::new(),
            confirm_delete: false,
            confirm_clean: false,
            cut_marker: None,
            retake_seed_enabled: false,
            retake_seed: 42,
            abc_prefix: String::new(),
            title_edit: String::new(),
            save_point_pending: false,
            save_point_confirm: None,
            discard_confirm: false,
            replace_feather_frames: 10,
            replace_wav_crossfade: 0.02,
            replace_regenerate_tokens: true,
            replace_seed_synced: true,
            replace_seed: 42,
            generate_seed: 42,
            confirm_undo: false,
        }
    }

    pub fn reset_for(&mut self, job: &Job) {
        if self.values_loaded_for == job.id {
            return;
        }
        self.values_loaded_for = job.id.clone();
        self.rerender_steps = job.dit_steps;
        self.rerender_sampler = job.dit_sampler.clone();
        if !super::generate::ALL_SAMPLERS.contains(&self.rerender_sampler.as_str()) {
            self.rerender_sampler = "ab3".to_string();
        }
        self.rerender_seed = job.dit_seed;
        self.rerender_shift_enabled = job.dit_shift.is_some();
        if let Some(v) = job.dit_shift {
            self.rerender_shift = v;
        }
        self.rerender_loudness_enabled = job.loudness_target.is_some();
        if let Some(v) = job.loudness_target {
            self.rerender_loudness = v;
        }
        self.loop_a = None;
        self.loop_b = None;
        self.ab_setting = AbSlot::None;
        self.confirm_delete = false;
        self.confirm_clean = false;
        self.cut_marker = None;
        self.retake_seed_enabled = false;
        self.retake_seed = job.seed.wrapping_add(1);
        self.abc_prefix.clear();
        self.save_point_pending = false;
        self.save_point_confirm = None;
        self.discard_confirm = false;
        self.confirm_undo = false;
        if !self.replace_seed_synced {
            self.replace_seed = job.seed.wrapping_add(1);
        }
        self.title_edit = if job.title.is_empty() {
            job.caption.clone()
        } else {
            job.title.clone()
        };
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        detail: &JobDetail,
        waveform: Option<&Waveform>,
        markers: Option<&ClipMarkers>,
        audio: &mut AudioPlayer,
        base: &str,
        children: &[Job],
        experimental_score_edit: bool,
    ) -> Option<DetailAction> {
        let job = &detail.job;
        let mut action = None;

        ui.horizontal_wrapped(|ui| {
            let color = state_color(&job.state);
            THEME.pill(ui, state_label(&job.state), color);
            let editable = job.state != "running";
            let resp = ui
                .add_enabled(
                    editable,
                    egui::TextEdit::singleline(&mut self.title_edit)
                        .desired_width(360.0)
                        .hint_text("Song title"),
                )
                .on_hover_text("Edit the title and press Enter to rename");
            let current = if job.title.is_empty() {
                &job.caption
            } else {
                &job.title
            };
            let dirty =
                !self.title_edit.trim().is_empty() && self.title_edit.trim() != current.trim();
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if dirty && editable && enter {
                action = Some(DetailAction::Rename(self.title_edit.trim().to_string()));
            }
            if job.streaming {
                THEME.pill(ui, "streaming", COL_ACCENT);
            }
            if job.experimental {
                THEME.pill(ui, "experimental", THEME.status_warn);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(THEME.mono(job.id.clone()));
            if !job.rerender_of.is_empty() {
                ui.label(THEME.muted(format!("rerender of {}", job.rerender_of)));
            }
            if !job.retake_of.is_empty() {
                ui.label(THEME.muted(format!(
                    "retake ({} ) of {} at {:.2}s · frame {}",
                    if job.retake_kind.is_empty() { "audio" } else { &job.retake_kind },
                    job.retake_of,
                    job.cut_seconds,
                    job.cut_frame
                )));
            }
            if !children.is_empty() {
                ui.label(THEME.muted("retakes:"));
                for child in children {
                    let label = format!("{} {}", &child.id[child.id.len().saturating_sub(9)..], child.state);
                    if ui.small_button(label).clicked() {
                        action = Some(DetailAction::SelectJob(child.id.clone()));
                    }
                }
            }
            if let Some(e) = &job.executed {
                if e.cached_tokens {
                    THEME.pill(ui, "cached LM tokens", COL_ACCENT);
                }
            }
            if ui.button("Load into form").on_hover_text("Clone the requested parameters into the generate form").clicked() {
                action = Some(DetailAction::LoadIntoForm(job.clone()));
            }
            if job.state == "queued" {
                if ui.button("Cancel").clicked() {
                    action = Some(DetailAction::Cancel);
                }
            } else if job.state == "running" {
                if job.streaming {
                    let confirm = self
                        .save_point_confirm
                        .clone()
                        .filter(|(sid, _, _)| sid == &job.id);
                    if self.discard_confirm {
                        ui.label(
                            RichText::new("Discard this live generation? Committed audio and checkpoint are deleted.")
                                .small()
                                .color(THEME.status_warn),
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Confirm cancel & discard").color(THEME.status_error),
                                ),
                            )
                            .clicked()
                        {
                            action = Some(DetailAction::CancelDiscard);
                        }
                        if ui.small_button("Keep generating").clicked() {
                            self.discard_confirm = false;
                        }
                    } else if let Some((_, seconds, samples)) = confirm {
                        ui.label(
                            RichText::new(format!(
                                "Save point captured at click: {seconds:.2}s. Audio generated while you confirm will be discarded."
                            ))
                            .small()
                            .color(THEME.status_warn),
                        );
                        if ui
                            .add(egui::Button::new(format!("Confirm cancel & save {seconds:.2}s")))
                            .clicked()
                        {
                            action = Some(DetailAction::ConfirmCancelSave(samples));
                        }
                        if ui.small_button("Keep generating").clicked() {
                            self.save_point_confirm = None;
                        }
                    } else {
                        if ui
                            .add_enabled(!self.save_point_pending && job.committed_seconds > 0.0, egui::Button::new("Cancel & save here"))
                            .on_hover_text("Capture a save point now, then confirm; audio after the click is discarded")
                            .clicked()
                        {
                            action = Some(DetailAction::RequestSavePoint);
                        }
                        if self.save_point_pending {
                            ui.label(THEME.muted("Capturing save point…"));
                        }
                        if ui.button("Cancel & discard").clicked() {
                            self.discard_confirm = true;
                        }
                    }
                } else if ui.button("Cancel").clicked() {
                    action = Some(DetailAction::Cancel);
                }
            }
            if job.has_audio {
                let range = match (self.loop_a, self.loop_b) {
                    (Some(a), Some(b)) if b > a => Some(format!("?range={a:.3}-{b:.3}")),
                    _ => None,
                };
                let suffix = range.clone().unwrap_or_default();
                let wav_url = format!("{base}/api/jobs/{}/export/wav{suffix}", job.id);
                let mp3_url = format!("{base}/api/jobs/{}/export/mp3{suffix}", job.id);
                let stem = match (&self.loop_a, &self.loop_b) {
                    (Some(a), Some(b)) if b > a => format!("{}_{a:.3}-{b:.3}", job.id),
                    _ => job.id.clone(),
                };
                if ui
                    .add(egui::Button::new(RichText::new("Save WAV").strong()).fill(THEME.accent_primary))
                    .on_hover_text("Download the mastered 24-bit WAV (primary)")
                    .clicked()
                {
                    crate::download_url(&wav_url, &format!("{stem}.wav"));
                }
                if ui.button("Save MP3").on_hover_text("Download a 320 kbps MP3 conversion").clicked() {
                    crate::download_url(&mp3_url, &format!("{stem}.mp3"));
                }
                if range.is_some() {
                    ui.label(THEME.muted("A/B loop range applied"));
                }
            }
        });

        if job.state == "running" || job.state == "queued" {
            ui.add_space(4.0);
            super::stepper(ui, job);
            let frac = (job.stage_index as f32 / 4.0).clamp(0.0, 1.0);
            ui.add(
                egui::ProgressBar::new(frac)
                    .animate(job.state == "running")
                    .text(
                        RichText::new(format!(
                            "{} · {:.0}s elapsed",
                            job.stage_detail, job.elapsed_seconds
                        ))
                        .small(),
                    ),
            );
        }
        if job.streaming || job.state == "running" {
            let avg_window = if job.windows_rendered > 0 {
                job.dit_seconds / job.windows_rendered as f64
            } else {
                0.0
            };
            let buffer_lead = (job.committed_seconds - audio.position(&job.id)).max(0.0);
            let first = if job.first_audio_seconds > 0.0 {
                format!("{:.1}s to first audio", job.first_audio_seconds)
            } else {
                "first audio pending".to_string()
            };
            ui.label(THEME.mono(format!(
                "committed {:.1}s · {} windows · avg {:.2}s/window · buffered lead {:.1}s · {}",
                job.committed_seconds, job.windows_rendered, avg_window, buffer_lead, first
            )));
        }
        if !job.error.is_empty() {
            ui.label(RichText::new(&job.error).small().color(COL_RED));
        }

        ui.add_space(6.0);
        self.warnings(ui, job);
        ui.add_space(4.0);

        // Waveform sits directly under the Songs table, before the metadata.
        THEME.header(ui, "Waveform");
        self.waveform_section(ui, job, waveform, markers, audio, base);
        if job.state != "running" && job.state != "queued" {
            self.retake_controls(ui, job, audio, experimental_score_edit, &mut action);
            self.storage_controls(ui, job, &mut action);
        }

        ui.add_space(6.0);
        egui::CollapsingHeader::new("Provenance")
            .default_open(true)
            .show(ui, |ui| self.provenance(ui, job));

        if job.plan.is_some() || job.has_plan {
            ui.add_space(6.0);
            self.plan_card(ui, job);
        }

        if job.has_tokens
            && (job.state == "complete" || job.state == "error" || job.state == "cancelled")
        {
            ui.add_space(6.0);
            self.rerender_controls(ui, job, &mut action);
        }

        ui.add_space(6.0);
        self.log_section(ui, detail, base);

        action
    }

    fn warnings(&self, ui: &mut Ui, job: &Job) {
        let mut lines: Vec<String> = Vec::new();
        if let Some(e) = &job.executed {
            lines.extend(e.warnings.iter().cloned());
            if !e.runtime.causal_conv1d {
                lines.push("causal_conv1d is not installed: PyTorch reference kernels ran instead (slower, same output)".to_string());
            }
        }
        if lines.is_empty() {
            return;
        }
        egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(0xe0, 0xb4, 0x5e, 20))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                for line in lines {
                    ui.label(
                        RichText::new(format!("⚠ {line}"))
                            .small()
                            .color(THEME.status_warn),
                    );
                }
            });
    }

    fn provenance(&self, ui: &mut Ui, job: &Job) {
        const COLS: usize = 4;
        let done = job.executed.is_some();
        let rows: Vec<(&str, String)> = vec![
            ("state", job.state.clone()),
            (
                "model",
                if job.model_path.is_empty() {
                    "default".to_string()
                } else {
                    super::generate::model_id(&job.model_path)
                },
            ),
            ("lm_seed", job.seed.to_string()),
            ("dit_seed", job.dit_seed.to_string()),
            ("sampler", format!("{}·{}", job.dit_sampler, job.dit_steps)),
            ("max_duration", format!("{:.0}s", job.max_duration)),
            (
                "actual_duration",
                if job.duration_seconds > 0.0 {
                    fmt_clock(job.duration_seconds)
                } else {
                    "pending".to_string()
                },
            ),
            (
                "plan_source",
                job.plan
                    .as_ref()
                    .map(|p| p.caption_source.clone())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| "default".to_string()),
            ),
            (
                "tokens",
                if job.music_tokens > 0 {
                    job.music_tokens.to_string()
                } else {
                    "pending".to_string()
                },
            ),
            (
                "lm/dit/total",
                format!(
                    "{:.0}/{:.0}/{:.0}s",
                    job.lm_seconds, job.dit_seconds, job.total_seconds
                ),
            ),
            (
                "gain/lufs",
                job.lufs
                    .map(|v| format!("{:.3}·{v:.1}", job.wav_gain))
                    .unwrap_or_else(|| "auto".to_string()),
            ),
            (
                "gpu_peak",
                job.executed
                    .as_ref()
                    .map(|e| format!("{} MB", e.gpu_mem_peak_mb))
                    .unwrap_or_else(|| "—".to_string()),
            ),
            (
                "shift",
                job.dit_shift
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "default".to_string()),
            ),
            ("context", job.context.to_string()),
            (
                "runtime",
                format!("{} {}", job.precision, job.offload_mode)
                    .trim()
                    .to_string(),
            ),
            (
                "kernels",
                job.executed
                    .as_ref()
                    .map(|e| {
                        format!(
                            "gdn {} · conv {}",
                            if e.gdn_backend.is_empty() {
                                "?"
                            } else {
                                &e.gdn_backend
                            },
                            if e.conv_backend.is_empty() {
                                "?"
                            } else {
                                &e.conv_backend
                            }
                        )
                    })
                    .unwrap_or_else(|| "auto".to_string()),
            ),
        ];
        egui::Grid::new("prov_grid")
            .num_columns(COLS * 2)
            .min_col_width(90.0)
            .spacing([16.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                for chunk in rows.chunks(COLS) {
                    for (name, value) in chunk {
                        ui.horizontal(|ui| {
                            ui.label(THEME.muted(*name));
                            if done {
                                ui.label(RichText::new("✓").small().color(COL_GREEN));
                            }
                        });
                        ui.add(egui::Label::new(THEME.mono(value.clone())).wrap());
                    }
                    for _ in chunk.len()..COLS {
                        ui.label("");
                        ui.label("");
                    }
                    ui.end_row();
                }
            });
    }

    fn plan_card(&self, ui: &mut Ui, job: &Job) {
        THEME.card(ui, |ui| {
            ui.horizontal(|ui| {
                THEME.section_title(ui, "Plan");
                if let Some(p) = &job.plan {
                    if !p.caption_source.is_empty() {
                        THEME.pill(ui, &format!("source {}", p.caption_source), COL_ACCENT);
                    }
                }
            });
            if let Some(p) = &job.plan {
                egui::Grid::new("plan_values")
                    .num_columns(2)
                    .spacing([12.0, 3.0])
                    .show(ui, |ui| {
                        super::kv_row(
                            ui,
                            "bpm",
                            p.bpm
                                .map(|b| b.to_string())
                                .unwrap_or_else(|| "auto".into()),
                        );
                        super::kv_row(
                            ui,
                            "key",
                            if p.keyscale.is_empty() {
                                "auto".into()
                            } else {
                                p.keyscale.clone()
                            },
                        );
                        super::kv_row(
                            ui,
                            "meter",
                            if p.timesignature.is_empty() {
                                "auto".into()
                            } else {
                                p.timesignature.clone()
                            },
                        );
                        super::kv_row(
                            ui,
                            "language",
                            if p.vocal_language.is_empty() {
                                "auto".into()
                            } else {
                                p.vocal_language.clone()
                            },
                        );
                        super::kv_row(ui, "duration", format!("{:.1}s", p.duration_seconds));
                        super::kv_row(ui, "planned caption", ellipsis(&p.planned_caption, 90));
                    });
                let diff = plan_diff_rows(job);
                if !diff.is_empty() {
                    ui.add_space(2.0);
                    ui.label(THEME.muted("Plan diff (requested → plan)"));
                    egui::Grid::new("plan_diff")
                        .num_columns(3)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            for (field, req, planned) in diff {
                                ui.label(THEME.muted(field));
                                ui.label(THEME.mono(req));
                                ui.label(THEME.mono(format!("→ {planned}")));
                                ui.end_row();
                            }
                        });
                }
                ui.collapsing("Raw plan", |ui| {
                    ui.add(
                        egui::Label::new(THEME.mono(p.plan_text.clone()))
                            .selectable(true)
                            .wrap(),
                    );
                });
            } else {
                ui.label(THEME.muted("Plan file not loaded for this job."));
            }
        });
    }

    fn waveform_section(
        &mut self,
        ui: &mut Ui,
        job: &Job,
        waveform: Option<&Waveform>,
        markers: Option<&ClipMarkers>,
        audio: &mut AudioPlayer,
        base: &str,
    ) {
        let has_audio = job.has_audio || job.committed_seconds > 0.0;
        let duration = waveform
            .map(|w| w.duration_seconds)
            .filter(|d| *d > 0.0)
            .unwrap_or(if job.state == "running" {
                job.committed_seconds
            } else {
                job.duration_seconds
            });
        if let Some(wf) = waveform {
            self.draw_waveform(
                ui,
                wf,
                markers,
                audio,
                &job.id,
                duration,
                base,
                job.state == "complete",
            );
        } else if has_audio {
            ui.label(THEME.muted("Loading waveform…"));
        } else {
            ui.label(THEME.muted("No audio yet."));
        }
        if has_audio {
            ui.horizontal_wrapped(|ui| {
                if ui.button("-10s").clicked() {
                    audio.seek_by(&job.id, -10.0, duration);
                }
                let playing = audio.is_playing(&job.id);
                if ui.button(if playing { "Pause" } else { "Play" }).clicked() {
                    audio.toggle(&job.id, base);
                    audio.set_stream_info(&job.id, job.committed_seconds, job.state == "complete");
                }
                if ui.button("+10s").clicked() {
                    audio.seek_by(&job.id, 10.0, duration);
                }
                if ui.button("Stop").clicked() {
                    audio.pause(&job.id);
                    audio.seek(&job.id, 0.0);
                }
                ui.label(THEME.mono(format!(
                    "{} / {}",
                    fmt_clock(audio.position(&job.id)),
                    fmt_clock(duration)
                )));
                if job.state == "running" {
                    let pos = audio.position(&job.id);
                    let label = if playing && pos >= (duration - 0.15).max(0.0) {
                        format!("buffering… ({:.1}s committed)", job.committed_seconds)
                    } else {
                        format!("live stream · {:.1}s committed", job.committed_seconds)
                    };
                    ui.label(RichText::new(label).small().color(THEME.status_warn));
                }
            });
            ui.horizontal_wrapped(|ui| {
                let pos = audio.position(&job.id);
                if ui.small_button("Set A").clicked() {
                    self.loop_a = Some(pos);
                    self.ab_setting = AbSlot::A;
                }
                if ui.small_button("Set B").clicked() {
                    self.loop_b = Some(pos);
                    self.ab_setting = AbSlot::B;
                }
                if ui.small_button("Clear loop").clicked() {
                    self.loop_a = None;
                    self.loop_b = None;
                    self.ab_setting = AbSlot::None;
                }
                ui.label(THEME.mono(format!(
                    "A {} · B {} · playhead {}",
                    self.loop_a.map(fmt_clock).unwrap_or_else(|| "—".into()),
                    self.loop_b.map(fmt_clock).unwrap_or_else(|| "—".into()),
                    fmt_clock(pos)
                )));
            });
            if (job.state == "complete" || job.state == "error" || job.state == "cancelled")
                && job.has_checkpoint
            {
                let max_cut = if job.committed_seconds > 0.0 {
                    job.committed_seconds
                } else {
                    job.duration_seconds
                };
                let pos = audio.position(&job.id);
                let mut cut = self.cut_marker.unwrap_or_else(|| {
                    let base = if pos > 0.05 {
                        pos
                    } else {
                        self.loop_a.unwrap_or(pos)
                    };
                    base.clamp(0.0, max_cut)
                });
                self.cut_marker = Some(cut);
                let frame = (cut * 25.0).floor() as i32;
                let even = frame - (frame % 2);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Cut marker: {:.2}s · frame {} (0.08s grid)",
                            even as f64 / 25.0,
                            even
                        ))
                        .small()
                        .color(COL_GREEN),
                    );
                    if ui
                        .small_button("Set cut at playhead")
                        .on_hover_text("Move the green cut marker to the playhead (or loop A)")
                        .clicked()
                    {
                        let base = if pos > 0.05 {
                            pos
                        } else {
                            self.loop_a.unwrap_or(pos)
                        };
                        cut = base.clamp(0.0, max_cut);
                        self.cut_marker = Some(cut);
                    }
                });
            }
            if let Some(m) = markers {
                ui.label(THEME.muted(format!(
                    "{} clip markers · {} silent regions",
                    m.clips.len(),
                    m.silences.len()
                )));
            }
        }
    }

    fn draw_waveform(
        &mut self,
        ui: &mut Ui,
        wf: &Waveform,
        markers: Option<&ClipMarkers>,
        audio: &mut AudioPlayer,
        job_id: &str,
        duration: f64,
        base: &str,
        is_complete: bool,
    ) {
        let width = ui.available_width().max(120.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 70.0), egui::Sense::click());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, THEME.bg_elevated);
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, THEME.border_subtle),
            egui::StrokeKind::Inside,
        );
        let center = rect.center().y;
        painter.hline(
            rect.x_range(),
            center,
            Stroke::new(1.0, THEME.border_subtle),
        );
        let x_of = |t: f64| rect.left() + (t / duration.max(0.001)) as f32 * rect.width();

        if let Some(m) = markers {
            for [s, e] in &m.silences {
                let r =
                    Rect::from_min_max(pos2(x_of(*s), rect.top()), pos2(x_of(*e), rect.bottom()));
                painter.rect_filled(
                    r,
                    0.0,
                    Color32::from_rgba_unmultiplied(0x20, 0x24, 0x2c, 60),
                );
            }
            for c in &m.clips {
                painter.vline(x_of(*c), rect.y_range(), Stroke::new(1.0, COL_RED));
            }
        }

        let n = wf.peaks.len().max(1);
        let half = rect.height() * 0.45;
        for (i, peak) in wf.peaks.iter().enumerate() {
            let x = rect.left() + (i as f32 + 0.5) / n as f32 * rect.width();
            let h = (peak.clamp(0.0, 1.0)) * half;
            if h > 0.25 {
                painter.vline(
                    x,
                    egui::Rangef::new(center - h, center + h),
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xd8, 0xa8, 0x55, 150)),
                );
            }
        }

        if let (Some(a), Some(b)) = (self.loop_a, self.loop_b) {
            if b > a {
                let r = Rect::from_min_max(pos2(x_of(a), rect.top()), pos2(x_of(b), rect.bottom()));
                painter.rect_filled(
                    r,
                    0.0,
                    Color32::from_rgba_unmultiplied(0xd8, 0xa8, 0x55, 26),
                );
                painter.vline(x_of(a), rect.y_range(), Stroke::new(1.0, COL_ACCENT));
                painter.vline(x_of(b), rect.y_range(), Stroke::new(1.0, COL_ACCENT));
            }
        }

        if let Some(cut) = self.cut_marker {
            if cut >= 0.0 && cut <= duration {
                let cx = x_of(cut).clamp(rect.left() + 1.0, rect.right() - 1.0);
                painter.vline(cx, rect.y_range(), Stroke::new(2.0, COL_GREEN));
                let label_x = (cx + 4.0).min(rect.right() - 74.0);
                painter.text(
                    pos2(label_x, rect.top() + 3.0),
                    Align2::LEFT_TOP,
                    format!("cut {:.2}s", cut),
                    FontId::monospace(10.0),
                    COL_GREEN,
                );
            }
        }

        let progress = audio.progress(job_id, duration);
        let px = rect.left() + progress * rect.width();
        painter.vline(
            px,
            rect.y_range(),
            Stroke::new(1.0, Color32::from_rgb(0xf0, 0xf2, 0xf6)),
        );

        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64 * duration;
                match self.ab_setting {
                    AbSlot::A => self.loop_a = Some(t),
                    AbSlot::B => self.loop_b = Some(t),
                    AbSlot::None => {
                        // Clicking the waveform plays from that point, loading the song first.
                        if !audio.loaded(job_id) {
                            audio.toggle(job_id, base);
                        }
                        audio.set_stream_info(job_id, duration, is_complete);
                        audio.seek(job_id, t);
                    }
                }
            }
        }
    }

    fn rerender_controls(&mut self, ui: &mut Ui, job: &Job, action: &mut Option<DetailAction>) {
        THEME.header(ui, "Re-render from cached LM tokens");
        egui::Grid::new("rerender_grid")
            .num_columns(2)
            .spacing([10.0, 4.0])
            .show(ui, |ui| {
                ui.label(THEME.muted("steps"));
                ui.add(
                    egui::DragValue::new(&mut self.rerender_steps)
                        .speed(1)
                        .range(1..=100),
                );
                ui.end_row();
                ui.label(THEME.muted("sampler"));
                egui::ComboBox::from_id_salt("rerender_sampler")
                    .width(200.0)
                    .selected_text(super::generate::sampler_label(&self.rerender_sampler))
                    .show_ui(ui, |ui| {
                        super::generate::sampler_options(ui, &mut self.rerender_sampler, &[]);
                    });
                ui.end_row();
                ui.label(THEME.muted("dit_seed"));
                ui.add(
                    egui::DragValue::new(&mut self.rerender_seed)
                        .speed(1)
                        .range(0..=u32::MAX as i64),
                );
                ui.end_row();
                ui.label(THEME.muted("shift"));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.rerender_shift_enabled, "");
                    ui.add_enabled(
                        self.rerender_shift_enabled,
                        egui::DragValue::new(&mut self.rerender_shift)
                            .speed(0.02)
                            .range(0.05..=10.0),
                    );
                });
                ui.end_row();
                ui.label(THEME.muted("loudness"));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.rerender_loudness_enabled, "");
                    ui.add_enabled(
                        self.rerender_loudness_enabled,
                        egui::DragValue::new(&mut self.rerender_loudness)
                            .speed(0.5)
                            .range(-40.0..=-5.0)
                            .suffix(" LUFS"),
                    );
                });
                ui.end_row();
            });
        if ui.button("Re-render audio").clicked() {
            *action = Some(DetailAction::Rerender(RerenderRequest {
                dit_steps: Some(self.rerender_steps),
                dit_sampler: self.rerender_sampler.clone(),
                dit_seed: Some(self.rerender_seed),
                dit_shift: self.rerender_shift_enabled.then_some(self.rerender_shift),
                loudness_target: self
                    .rerender_loudness_enabled
                    .then_some(self.rerender_loudness),
                streaming: None,
            }));
        }
        let _ = job;
    }

    fn retake_controls(
        &mut self,
        ui: &mut Ui,
        job: &Job,
        audio: &AudioPlayer,
        experimental_score_edit: bool,
        action: &mut Option<DetailAction>,
    ) {
        THEME.header(ui, "Replace selection in this song");
        if !job.has_checkpoint {
            ui.label(THEME.muted(
                "No checkpoint stored for this song (cleaned or legacy): replacement unavailable.",
            ));
            return;
        }
        if job.committed_seconds <= 0.0 && job.duration_seconds <= 0.0 {
            ui.label(THEME.muted("No committed audio to edit."));
            return;
        }
        let max_time = if job.committed_seconds > 0.0 {
            job.committed_seconds
        } else {
            job.duration_seconds
        };
        let playhead = audio.position(&job.id).clamp(0.0, max_time);
        if self.loop_a.is_none() {
            self.loop_a = Some(playhead);
        }
        if self.loop_b.is_none() {
            self.loop_b = Some((playhead + 3.0).min(max_time));
        }
        let mut start = self.loop_a.unwrap_or(0.0).clamp(0.0, max_time);
        let mut end = self
            .loop_b
            .unwrap_or((start + 3.0).min(max_time))
            .clamp(0.0, max_time);
        ui.horizontal_wrapped(|ui| {
            ui.label(THEME.muted("A"));
            if ui
                .add(
                    egui::DragValue::new(&mut start)
                        .speed(0.08)
                        .range(0.0..=max_time)
                        .suffix(" s"),
                )
                .changed()
            {
                self.loop_a = Some(start);
            }
            ui.label(THEME.muted("B"));
            if ui
                .add(
                    egui::DragValue::new(&mut end)
                        .speed(0.08)
                        .range(0.0..=max_time)
                        .suffix(" s"),
                )
                .changed()
            {
                self.loop_b = Some(end);
            }
            if ui.small_button("A = playhead").clicked() {
                self.loop_a = Some(playhead);
                start = playhead;
            }
            if ui.small_button("B = playhead").clicked() {
                self.loop_b = Some(playhead);
                end = playhead;
            }
        });
        let a_frame = (start.max(0.0) * 25.0).floor() as i32;
        let b_frame = (end.max(0.0) * 25.0).floor() as i32;
        if b_frame <= a_frame {
            ui.label(
                RichText::new("B must be after A.")
                    .small()
                    .color(THEME.status_warn),
            );
        } else {
            ui.label(THEME.mono(format!(
                "snapped frames {a_frame}..{b_frame} = {:.2}s..{:.2}s ({} frames, {:.2}s)",
                a_frame as f64 / 25.0,
                b_frame as f64 / 25.0,
                b_frame - a_frame,
                (b_frame - a_frame) as f64 / 25.0
            )));
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(THEME.muted("feather"));
            ui.add(
                egui::DragValue::new(&mut self.replace_feather_frames)
                    .speed(1)
                    .range(0..=100)
                    .suffix(" frames"),
            );
            ui.label(THEME.muted("crossfade"));
            ui.add(
                egui::DragValue::new(&mut self.replace_wav_crossfade)
                    .speed(0.001)
                    .range(0.0..=0.2)
                    .suffix(" s"),
            );
            ui.checkbox(&mut self.replace_regenerate_tokens, "new LM tokens").on_hover_text(
                "Regenerate the music tokens for the selection first; off re-renders the existing tokens",
            );
            ui.checkbox(&mut self.replace_seed_synced, "sync seed").on_hover_text(
                "Use the Generate panel seed; unlock to pick a separate seed for this edit",
            );
            let mut seed_value = if self.replace_seed_synced {
                self.generate_seed
            } else {
                self.replace_seed
            };
            if ui
                .add_enabled(
                    !self.replace_seed_synced,
                    egui::DragValue::new(&mut seed_value)
                        .speed(1)
                        .range(0..=u32::MAX as i64),
                )
                .changed()
            {
                self.replace_seed = seed_value;
            }
        });
        if self.replace_wav_crossfade > 0.03 {
            ui.label(
                RichText::new(
                    "long crossfade: smooth on sustained material, may soften sharp transients",
                )
                .small()
                .color(THEME.status_warn),
            );
        }
        let can_replace = b_frame > a_frame
            && job.edit_state.is_empty()
            && job.state != "running"
            && job.state != "queued";
        if ui
            .add_enabled(
                can_replace,
                egui::Button::new(RichText::new("Replace selection in this song").strong())
                    .fill(THEME.accent_primary),
            )
            .on_hover_text(
                "Repaint only A-B and splice it back into this song; no child song is created",
            )
            .clicked()
        {
            *action = Some(DetailAction::ReplaceSegment(ReplaceSegmentRequest {
                start_seconds: a_frame as f64 / 25.0,
                end_seconds: b_frame as f64 / 25.0,
                repaint_latent_crossfade_frames: Some(self.replace_feather_frames),
                repaint_wav_crossfade: Some(self.replace_wav_crossfade),
                regenerate_tokens: Some(self.replace_regenerate_tokens),
                seed: Some(if self.replace_seed_synced {
                    self.generate_seed
                } else {
                    self.replace_seed
                }),
                steps: None,
                sampler: None,
            }));
        }
        if !job.edit_state.is_empty() {
            let color = if job.edit_state == "failed" {
                THEME.status_error
            } else {
                THEME.status_warn
            };
            ui.label(
                RichText::new(format!("edit {} {}", job.edit_state, job.edit_id))
                    .small()
                    .color(color),
            );
        }
        if !job.edit_error.is_empty() {
            ui.label(
                RichText::new(&job.edit_error)
                    .small()
                    .color(THEME.status_error),
            );
        }
        if !job.edits.is_empty() {
            ui.collapsing(
                format!(
                    "Edit history ({}, backups {})",
                    job.edits.len(),
                    fmt_bytes(job.edit_backup_bytes)
                ),
                |ui| {
                    for record in job.edits.iter().rev().take(8) {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(THEME.mono(format!(
                                "{} {:.2}-{:.2}s",
                                record.edit_id, record.start_seconds, record.end_seconds
                            )));
                            if record.undone {
                                ui.label(THEME.muted("undone"));
                            } else if self.confirm_undo {
                                if ui.small_button("Confirm undo").clicked() {
                                    *action = Some(DetailAction::UndoEdit);
                                    self.confirm_undo = false;
                                }
                                if ui.small_button("Keep").clicked() {
                                    self.confirm_undo = false;
                                }
                            } else if ui.small_button("Undo").clicked() {
                                self.confirm_undo = true;
                            }
                        });
                    }
                },
            );
        }
        if experimental_score_edit && job.use_abc {
            ui.collapsing("Score retake (experimental ABC)", |ui| {
                ui.label(THEME.muted(
                    "Paste the parent's ABC score up to a complete bar boundary; the LM continues from there in a new child job.",
                ));
                ui.add(
                    egui::TextEdit::multiline(&mut self.abc_prefix)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .hint_text("X:1\n...\nK:C\nCDEF GABC |"),
                );
                let prefix = self.abc_prefix.trim();
                let boundary = prefix.ends_with('|') || prefix.ends_with(']') || prefix.ends_with(':');
                if !prefix.is_empty() && !boundary {
                    ui.label(RichText::new("prefix must end at a bar boundary (|, ], : or K: line)").small().color(THEME.status_warn));
                }
                if ui
                    .add_enabled(!prefix.is_empty() && boundary, egui::Button::new("Retake score past prefix"))
                    .clicked()
                {
                    *action = Some(DetailAction::Retake(RetakeRequest {
                        cut_seconds: None,
                        seed: self.retake_seed_enabled.then_some(self.retake_seed),
                        abc_prefix: prefix.to_string(),
                    }));
                }
            });
        }
    }

    fn storage_controls(&mut self, ui: &mut Ui, job: &Job, action: &mut Option<DetailAction>) {
        THEME.header(ui, "Storage & cleanup");
        let checkpoint = if job.has_checkpoint {
            format!("checkpoint {}", fmt_bytes(job.checkpoint_bytes))
        } else {
            "no checkpoint".to_string()
        };
        ui.label(THEME.muted(format!(
            "Song folder {} · {}",
            fmt_bytes(job.dir_bytes),
            checkpoint
        )))
        .on_hover_text(format!(
            "Folder {} · checkpoint {}",
            fmt_bytes_exact(job.dir_bytes),
            fmt_bytes_exact(job.checkpoint_bytes)
        ));
        ui.horizontal_wrapped(|ui| {
            if job.has_checkpoint {
                if self.confirm_clean {
                    if ui
                        .add(egui::Button::new(RichText::new(format!(
                            "Confirm clean checkpoint (free {})",
                            fmt_bytes_exact(job.checkpoint_bytes)
                        ))
                        .color(THEME.status_error)))
                        .on_hover_text("Remove checkpoint.npz; audio and exports stay, retake becomes unavailable")
                        .clicked()
                    {
                        *action = Some(DetailAction::CleanCheckpoint);
                        self.confirm_clean = false;
                    }
                    if ui.small_button("Keep").clicked() {
                        self.confirm_clean = false;
                    }
                } else if ui
                    .button(format!("Clean checkpoint (free {})", fmt_bytes(job.checkpoint_bytes)))
                    .clicked()
                {
                    self.confirm_clean = true;
                }
            }
            if self.confirm_delete {
                if ui
                    .add(egui::Button::new(RichText::new(format!(
                        "Confirm delete song (free {})",
                        fmt_bytes_exact(job.dir_bytes)
                    ))
                    .color(THEME.status_error)))
                    .on_hover_text("Delete the song and all of its files from disk")
                    .clicked()
                {
                    *action = Some(DetailAction::Delete);
                    self.confirm_delete = false;
                }
                if ui.small_button("Keep").clicked() {
                    self.confirm_delete = false;
                }
            } else if ui
                .button(format!("Delete song (free {})", fmt_bytes(job.dir_bytes)))
                .clicked()
            {
                self.confirm_delete = true;
            }
        });
    }

    fn log_section(&mut self, ui: &mut Ui, detail: &JobDetail, base: &str) {
        let job = &detail.job;
        ui.horizontal(|ui| {
            egui::CollapsingHeader::new("Run log")
                .default_open(self.log_open)
                .show(ui, |ui| {
                    super::job_log(ui, &detail.log_tail, 220.0);
                });
            if super::copy_button(ui, &detail.log_tail.join("\n")) {
                self.log_open = true;
            }
            ui.hyperlink_to("Open full log", format!("{base}/api/jobs/{}/log", job.id));
        });
    }
}
