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

/// Human-readable approximate byte count: whole units, binary prefixes.
pub fn fmt_bytes(n: i64) -> String {
    let n = n.max(0);
    const KB: i64 = 1024;
    const MB: i64 = KB * 1024;
    const GB: i64 = MB * 1024;
    const TB: i64 = GB * 1024;
    if n >= TB {
        format!("{} TB", n / TB)
    } else if n >= GB {
        format!("{} GB", n / GB)
    } else if n >= MB {
        format!("{} MB", n / MB)
    } else if n >= KB {
        format!("{} KB", n / KB)
    } else {
        format!("{n} B")
    }
}

/// Exact byte count with thousands separators for confirmations.
pub fn fmt_bytes_exact(n: i64) -> String {
    let n = n.max(0);
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    format!("{out} bytes")
}

pub fn stepper(ui: &mut Ui, job: &crate::api::Job) {
    let running = job.state == "running";
    let finished = job.state != "queued" && job.state != "running";
    let elapsed = job.elapsed_seconds;
    let completed = job.load_seconds + job.lm_seconds + job.dit_seconds;
    let active_live = (elapsed - completed).max(0.0);
    let items: [(&str, f64); 3] = [
        ("Load", job.load_seconds),
        ("Tokens", job.lm_seconds),
        ("Audio", job.dit_seconds),
    ];
    ui.horizontal_wrapped(|ui| {
        for (i, (name, secs)) in items.iter().enumerate() {
            let idx = i as i32 + 1;
            let is_active = running && job.stage_index == idx;
            let value = if is_active { secs + active_live } else { *secs };
            let shown = if idx <= job.stage_index || is_active {
                format!("{name} {}", fmt_secs(value))
            } else {
                format!("{name} -")
            };
            let color = if idx <= job.stage_index {
                COL_ACCENT
            } else {
                COL_MUTED
            };
            ui.label(RichText::new(shown).small().color(color));
            ui.label(RichText::new("→").small().color(COL_MUTED));
        }
        // Live clock: ticks while the job runs, settles on the final total.
        let clock = if job.total_seconds > 0.0 {
            job.total_seconds
        } else {
            elapsed
        };
        let color = if finished { COL_GREEN } else { COL_ACCENT };
        ui.label(
            RichText::new(format!("⏱ {}", fmt_secs(clock)))
                .small()
                .color(color),
        );
    });
}

fn fmt_secs(v: f64) -> String {
    if v >= 60.0 {
        fmt_clock(v)
    } else {
        format!("{v:.0}s")
    }
}

fn log_line_color(line: &str) -> Color32 {
    let lower = line.to_ascii_lowercase();
    if lower.contains("error") || lower.contains("traceback") || lower.contains("failed") {
        COL_RED
    } else if lower.contains("warn") {
        THEME.status_warn
    } else if lower.contains("stage 1")
        || lower.contains("stage 2")
        || lower.contains("initialized")
    {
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
                                RichText::new(line)
                                    .monospace()
                                    .size(10.5)
                                    .color(log_line_color(line)),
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
