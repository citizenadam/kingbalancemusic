use egui::Ui;

use super::{fmt_clock, state_color, state_label, THEME};
use crate::api::{GenerateRequest, Job, Preset, QueueResponse};

pub enum QueueAction {
    Cancel(String),
    LoadPreset(GenerateRequest),
    SavePreset(String, GenerateRequest),
    CopyRequest(GenerateRequest),
}

pub struct QueueView {
    pub open: bool,
    pub preset_name: String,
}

impl QueueView {
    pub fn new() -> Self {
        Self { open: false, preset_name: String::new() }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        queue: Option<&QueueResponse>,
        presets: &[Preset],
        draft: &GenerateRequest,
    ) -> Option<QueueAction> {
        let mut action = None;
        ui.horizontal(|ui| {
            THEME.section_title(ui, "Queue");
            if let Some(q) = queue {
                THEME.pill(ui, &format!("concurrency {}", q.concurrency), THEME.status_idle);
                THEME.pill(ui, &format!("{} pending", q.pending.len()), THEME.accent_primary);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("✕").clicked() {
                    self.open = false;
                }
            });
        });
        THEME.hairline(ui);
        egui::ScrollArea::vertical().max_height(190.0).auto_shrink([false, false]).show(ui, |ui| {
            match queue {
                Some(q) => {
                    if let Some(active) = &q.active {
                        queue_row(ui, active, true, &mut action);
                    }
                    for job in &q.pending {
                        queue_row(ui, job, false, &mut action);
                    }
                    if q.active.is_none() && q.pending.is_empty() {
                        ui.label(THEME.muted("Nothing queued."));
                    }
                }
                None => {
                    ui.label(THEME.muted("Queue not loaded yet."));
                }
            }
        });
        THEME.hairline(ui);
        ui.horizontal_wrapped(|ui| {
            ui.label(THEME.muted("Preset"));
            ui.add(egui::TextEdit::singleline(&mut self.preset_name).desired_width(140.0).hint_text("name"));
            if ui.button("Save preset").clicked() && !self.preset_name.trim().is_empty() {
                action = Some(QueueAction::SavePreset(self.preset_name.trim().to_string(), draft.clone()));
            }
            if ui.button("Copy request JSON").clicked() {
                action = Some(QueueAction::CopyRequest(draft.clone()));
            }
        });
        ui.horizontal_wrapped(|ui| {
            for preset in presets {
                if ui.button(&preset.name).on_hover_text("Load preset into the form").clicked() {
                    action = Some(QueueAction::LoadPreset(preset.request.clone()));
                }
            }
        });
        action
    }
}

fn queue_row(ui: &mut Ui, job: &Job, active: bool, action: &mut Option<QueueAction>) {
    ui.horizontal(|ui| {
        let color = state_color(&job.state);
        THEME.pill(ui, if active { "active" } else { state_label(&job.state) }, color);
        ui.label(THEME.mono(job.id.clone()));
        ui.add(egui::Label::new(THEME.muted(super::jobs::ellipsis(&job.caption, 44))).truncate());
        if job.duration_seconds > 0.0 {
            ui.label(THEME.mono(fmt_clock(job.duration_seconds)));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Cancel").clicked() {
                *action = Some(QueueAction::Cancel(job.id.clone()));
            }
        });
    });
}
