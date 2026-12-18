pub mod detail;
pub mod generate;
pub mod jobs;
pub mod queue;

use egui::{Color32, RichText, Ui};

pub use crate::theme::{fmt_clock, THEME};

pub const COL_ACCENT: Color32 = THEME.accent_primary;
pub const COL_GREEN: Color32 = THEME.status_ok;
pub const COL_RED: Color32 = THEME.status_error;
pub const COL_MUTED: Color32 = THEME.text_muted;

pub fn state_color(state: &str) -> Color32 {
    THEME.state_color(state)
}

pub fn state_label(state: &str) -> &'static str {
    THEME.state_label(state)
}

/// Human-readable byte count for download sizes (binary units).
pub fn fmt_bytes(n: i64) -> String {
    let n = n.max(0) as f64;
    const GB: f64 = 1073741824.0;
    const MB: f64 = 1048576.0;
    if n >= GB {
        format!("{:.1} GB", n / GB)
    } else {
        format!("{:.0} MB", n / MB)
    }
}

pub fn stepper(ui: &mut Ui, stage_index: i32, running: bool) {
    let steps = ["Load", "Tokens", "Audio", "Done"];
    ui.horizontal_wrapped(|ui| {
        for (i, name) in steps.iter().enumerate() {
            let idx = i as i32 + 1;
            let text = if idx <= stage_index {
                RichText::new(format!("● {name}")).small().color(COL_ACCENT)
            } else if idx == stage_index + 1 && running {
                RichText::new(format!("◐ {name}")).small().color(COL_GREEN)
            } else {
                RichText::new(format!("○ {name}")).small().color(COL_MUTED)
            };
            ui.label(text);
            if i + 1 < steps.len() {
                ui.label(RichText::new("→").small().color(COL_MUTED));
            }
        }
    });
}

fn log_line_color(line: &str) -> Color32 {
    let lower = line.to_ascii_lowercase();
    if lower.contains("error") || lower.contains("traceback") || lower.contains("failed") {
        COL_RED
    } else if lower.contains("warn") {
        THEME.status_warn
    } else if lower.contains("stage 1") || lower.contains("stage 2") || lower.contains("initialized") {
        COL_GREEN
    } else {
        THEME.text_primary
    }
}

pub fn job_log(ui: &mut Ui, lines: &[String], max_height: f32) {
    if lines.is_empty() {
        ui.label(THEME.muted("waiting for output…"));
        return;
    }
    egui::Frame::new()
        .fill(THEME.bg_recessed)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .max_height(max_height)
                .show(ui, |ui| {
                    for line in lines {
                        ui.add(
                            egui::Label::new(
                                RichText::new(line).monospace().size(10.5).color(log_line_color(line)),
                            )
                            .wrap(),
                        );
                    }
                });
        });
}

pub fn copy_button(ui: &mut Ui, text: &str) -> bool {
    if ui.small_button("Copy").clicked() {
        ui.ctx().copy_text(text.to_string());
        return true;
    }
    false
}

pub fn kv_row(ui: &mut Ui, key: &str, value: impl Into<String>) {
    ui.label(THEME.muted(key));
    ui.label(THEME.mono(value.into()));
    ui.end_row();
}
