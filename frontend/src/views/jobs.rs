use egui::{RichText, Ui};
use egui_extras::{Column, TableBuilder};

use super::{fmt_bytes, fmt_clock, state_color, state_label, COL_MUTED, THEME};
use crate::api::Job;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SortCol {
    Status,
    Title,
    Seed,
    Meta,
    Length,
    Steps,
    Timing,
    Tokens,
    Time,
}

pub struct LibraryView {
    pub sort: SortCol,
    pub desc: bool,
    pub filter: String,
    pub pending_bulk: Option<Vec<String>>,
    pub bulk_request: Option<Vec<String>>,
}

impl LibraryView {
    pub fn new() -> Self {
        Self {
            sort: SortCol::Time,
            desc: true,
            filter: String::new(),
            pending_bulk: None,
            bulk_request: None,
        }
    }

    fn sort_value(job: &Job, col: SortCol) -> f64 {
        match col {
            SortCol::Status => stage_rank(&job.state) as f64,
            SortCol::Title => 0.0,
            SortCol::Seed => job.seed as f64,
            SortCol::Meta => job.plan.as_ref().and_then(|p| p.bpm).unwrap_or(0) as f64,
            SortCol::Length => job.duration_seconds,
            SortCol::Steps => job.dit_steps as f64,
            SortCol::Timing => job.total_seconds,
            SortCol::Tokens => job.music_tokens as f64,
            SortCol::Time => 0.0,
        }
    }

    /// Returns true when the selection changed.
    pub fn show(&mut self, ui: &mut Ui, jobs: &[Job], selected: &mut Option<String>) -> bool {
        ui.horizontal(|ui| {
            ui.label(THEME.muted("Filter"));
            ui.add(egui::TextEdit::singleline(&mut self.filter).desired_width(180.0).hint_text("caption, id, state"));
            ui.label(THEME.muted("Sort"));
            egui::ComboBox::from_id_salt("lib_sort")
                .selected_text(match self.sort {
                    SortCol::Status => "status",
                    SortCol::Title => "title",
                    SortCol::Seed => "seed",
                    SortCol::Meta => "bpm/key",
                    SortCol::Length => "length",
                    SortCol::Steps => "steps",
                    SortCol::Timing => "timing",
                    SortCol::Tokens => "tokens",
                    SortCol::Time => "created",
                })
                .show_ui(ui, |ui| {
                    for (col, label) in [
                        (SortCol::Time, "created"),
                        (SortCol::Status, "status"),
                        (SortCol::Title, "title"),
                        (SortCol::Seed, "seed"),
                        (SortCol::Meta, "bpm/key"),
                        (SortCol::Length, "length"),
                        (SortCol::Steps, "steps"),
                        (SortCol::Timing, "timing"),
                        (SortCol::Tokens, "tokens"),
                    ] {
                        ui.selectable_value(&mut self.sort, col, label);
                    }
                });
            if ui.small_button(if self.desc { "↓" } else { "↑" }).clicked() {
                self.desc = !self.desc;
            }
            ui.separator();
            egui::ComboBox::from_id_salt("bulk_ops")
                .selected_text("Bulk")
                .show_ui(ui, |ui| {
                    for (label, states) in [
                        ("Delete cancelled", vec!["cancelled".to_string()]),
                        ("Delete failed", vec!["error".to_string()]),
                        (
                            "Delete cancelled + failed",
                            vec!["cancelled".to_string(), "error".to_string()],
                        ),
                    ] {
                        if ui.button(label).clicked() {
                            self.pending_bulk = Some(states);
                        }
                    }
                });
            if let Some(states) = self.pending_bulk.clone() {
                let count = jobs
                    .iter()
                    .filter(|j| states.iter().any(|s| s == &j.state))
                    .count();
                ui.label(
                    RichText::new(format!("Delete {count} songs?"))
                        .small()
                        .color(THEME.status_warn),
                );
                if ui.small_button("Confirm").clicked() {
                    self.bulk_request = Some(states);
                    self.pending_bulk = None;
                }
                if ui.small_button("Keep").clicked() {
                    self.pending_bulk = None;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(THEME.muted(format!("{} songs", jobs.len())));
            });
        });

        let needle = self.filter.trim().to_ascii_lowercase();
        let mut rows: Vec<&Job> = jobs
            .iter()
            .filter(|j| {
                needle.is_empty()
                    || j.title.to_ascii_lowercase().contains(&needle)
                    || j.caption.to_ascii_lowercase().contains(&needle)
                    || j.id.contains(&needle)
                    || j.state.contains(&needle)
            })
            .collect();
        rows.sort_by(|a, b| {
            let ord = match self.sort {
                SortCol::Title => a.title.to_lowercase().cmp(&b.title.to_lowercase()),
                SortCol::Time => a.created_at.cmp(&b.created_at).then_with(|| a.id.cmp(&b.id)),
                _ => Self::sort_value(a, self.sort)
                    .partial_cmp(&Self::sort_value(b, self.sort))
                    .unwrap_or(std::cmp::Ordering::Equal),
            };
            if self.desc {
                ord.reverse()
            } else {
                ord
            }
        });

        let mut clicked: Option<String> = None;
        let selected_id = selected.clone();
        TableBuilder::new(ui)
            .striped(false)
            .resizable(true)
            .sense(egui::Sense::click())
            .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
            .column(Column::exact(64.0))
            .column(Column::remainder().at_least(140.0))
            .column(Column::exact(70.0))
            .column(Column::exact(96.0))
            .column(Column::exact(62.0))
            .column(Column::exact(86.0))
            .column(Column::exact(110.0))
            .column(Column::exact(58.0))
            .column(Column::exact(72.0))
            .column(Column::exact(62.0))
            .column(Column::exact(52.0))
            .header(20.0, |mut header| {
                for label in [
                    "Status", "Title", "Seed", "BPM/Key", "Length", "Steps", "LM/DiT/Total", "Tokens", "Checkpoint", "Edits", "Time",
                ] {
                    header.col(|ui| {
                        ui.label(RichText::new(label).small().strong().color(COL_MUTED));
                    });
                }
            })
            .body(|body| {
                body.rows(22.0, rows.len(), |mut row| {
                    let job = rows[row.index()];
                    row.set_selected(selected_id.as_deref() == Some(job.id.as_str()));
                    row.col(|ui| {
                        let color = state_color(&job.state);
                        ui.label(RichText::new(state_label(&job.state)).small().color(color));
                    });
                    row.col(|ui| {
                        let title = if job.title.is_empty() { &job.caption } else { &job.title };
                        ui.add(
                            egui::Label::new(RichText::new(ellipsis(title, 60)).small())
                                .truncate(),
                        )
                        .on_hover_text(title);
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(job.seed.to_string()).monospace().small());
                    });
                    row.col(|ui| {
                        let (bpm, key) = meta_of(job);
                        ui.label(RichText::new(format!("{bpm} · {key}")).monospace().small());
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(if job.duration_seconds > 0.0 {
                                fmt_clock(job.duration_seconds)
                            } else {
                                "—".to_string()
                            })
                            .monospace()
                            .small(),
                        );
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(format!("{} {}", job.dit_steps, job.dit_sampler))
                                .monospace()
                                .small(),
                        );
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{:.0}/{:.0}/{:.0}",
                                job.lm_seconds, job.dit_seconds, job.total_seconds
                            ))
                            .monospace()
                            .small(),
                        );
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(job.music_tokens.to_string()).monospace().small());
                    });
                    row.col(|ui| {
                        let text = if job.has_checkpoint {
                            fmt_bytes(job.checkpoint_bytes)
                        } else {
                            "—".to_string()
                        };
                        ui.label(RichText::new(text).monospace().small());
                    });
                    row.col(|ui| {
                        let active = job.edits.iter().filter(|e| !e.undone).count();
                        let text = if job.edits.is_empty() {
                            "—".to_string()
                        } else {
                            format!("{active}/{}", job.edits.len())
                        };
                        ui.label(RichText::new(text).monospace().small()).on_hover_text(format!(
                            "{} edit backups · {}",
                            job.edits.len(),
                            fmt_bytes(job.edit_backup_bytes)
                        ));
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(if job.created_at.len() >= 16 {
                                &job.created_at[11..16]
                            } else if job.id.len() >= 13 {
                                &job.id[9..13]
                            } else {
                                "—"
                            })
                            .monospace()
                            .small(),
                        );
                    });
                    if row.response().clicked() {
                        clicked = Some(job.id.clone());
                    }
                });
            });
        if let Some(id) = clicked {
            *selected = Some(id);
            return true;
        }
        false
    }
}

pub fn meta_of(job: &Job) -> (String, String) {
    if let Some(plan) = &job.plan {
        let bpm = plan.bpm.map(|b| b.to_string()).unwrap_or_else(|| "?".to_string());
        let key = if plan.keyscale.is_empty() { "?".to_string() } else { plan.keyscale.clone() };
        return (bpm, key);
    }
    if let Some(cond) = &job.condition {
        let bpm = if cond.bpm > 0 { cond.bpm.to_string() } else { "?".to_string() };
        let key = if cond.keyscale.is_empty() { "?".to_string() } else { cond.keyscale.clone() };
        return (bpm, key);
    }
    ("?".to_string(), "?".to_string())
}

fn stage_rank(state: &str) -> i32 {
    match state {
        "running" => 4,
        "queued" => 3,
        "error" => 2,
        "complete" => 1,
        _ => 0,
    }
}

pub fn ellipsis(text: &str, max: usize) -> String {
    let mut out: String = text.chars().take(max).collect();
    if text.chars().count() > max {
        out.push('…');
    }
    if out.is_empty() {
        "untitled".to_string()
    } else {
        out
    }
}

pub fn plan_diff_rows(job: &Job) -> Vec<(String, String, String)> {
    let Some(plan) = &job.plan else { return Vec::new() };
    let bpm_req = job.condition.as_ref().map(|c| c.bpm).unwrap_or(0);
    let key_req = job.condition.as_ref().map(|c| c.keyscale.clone()).unwrap_or_default();
    let meter_req = job.condition.as_ref().map(|c| c.timesignature.clone()).unwrap_or_default();
    vec![
        (
            "bpm".to_string(),
            if bpm_req > 0 { bpm_req.to_string() } else { "auto".to_string() },
            plan.bpm.map(|b| b.to_string()).unwrap_or_else(|| "auto".to_string()),
        ),
        ("key".to_string(), if key_req.is_empty() { "auto".to_string() } else { key_req }, plan.keyscale.clone()),
        (
            "meter".to_string(),
            if meter_req.is_empty() { "auto".to_string() } else { meter_req },
            plan.timesignature.clone(),
        ),
        (
            "caption".to_string(),
            ellipsis(&job.caption, 48),
            ellipsis(&plan.planned_caption, 48),
        ),
    ]
}
