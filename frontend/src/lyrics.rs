use egui::{RichText, Ui};

use crate::theme::THEME;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Verse,
    Chorus,
    Bridge,
    PreChorus,
    Outro,
    Other,
}

impl SectionKind {
    pub const ALL: [SectionKind; 6] = [
        SectionKind::Verse,
        SectionKind::Chorus,
        SectionKind::Bridge,
        SectionKind::PreChorus,
        SectionKind::Outro,
        SectionKind::Other,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SectionKind::Verse => "Verse",
            SectionKind::Chorus => "Chorus",
            SectionKind::Bridge => "Bridge",
            SectionKind::PreChorus => "Pre-Chorus",
            SectionKind::Outro => "Outro",
            SectionKind::Other => "Section",
        }
    }
}

#[derive(Clone)]
pub struct LyricSection {
    pub kind: SectionKind,
    pub custom_name: String,
    pub text: String,
}

impl LyricSection {
    fn new(kind: SectionKind) -> Self {
        Self { kind, custom_name: String::new(), text: String::new() }
    }
}

/// Structured lyrics draft: sections with typed headers, serialized to the
/// `[Verse 1] ...` prompt format the model was trained on.
#[derive(Clone, Default)]
pub struct LyricsDraft {
    pub sections: Vec<LyricSection>,
    pub instrumental: bool,
    pub raw_mode: bool,
    pub raw: String,
    pub confirm_clear: bool,
}

impl LyricsDraft {
    pub fn from_prompt(text: &str) -> Self {
        let mut draft = Self::default();
        if text.trim().is_empty() {
            return draft;
        }
        let mut current: Option<LyricSection> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                if let Some(sec) = current.take() {
                    draft.sections.push(sec);
                }
                let inner = &trimmed[1..trimmed.len() - 1];
                let base = inner.trim_end_matches(|c: char| c.is_ascii_digit() || c == ' ').trim();
                let kind = match base.to_ascii_lowercase().as_str() {
                    x if x.starts_with("verse") => SectionKind::Verse,
                    x if x.starts_with("chorus") => SectionKind::Chorus,
                    x if x.starts_with("bridge") => SectionKind::Bridge,
                    x if x.starts_with("pre") => SectionKind::PreChorus,
                    x if x.starts_with("outro") => SectionKind::Outro,
                    _ => SectionKind::Other,
                };
                let mut sec = LyricSection::new(kind);
                if kind == SectionKind::Other {
                    sec.custom_name = base.to_string();
                }
                current = Some(sec);
            } else if let Some(sec) = current.as_mut() {
                sec.text.push_str(line);
                sec.text.push('\n');
            } else {
                let sec = current.get_or_insert_with(|| LyricSection::new(SectionKind::Other));
                sec.text.push_str(line);
                sec.text.push('\n');
            }
        }
        if let Some(sec) = current.take() {
            draft.sections.push(sec);
        }
        for sec in &mut draft.sections {
            sec.text = sec.text.trim_end().to_string();
        }
        draft
    }

    /// Serialize to the prompt format; empty means instrumental.
    pub fn to_prompt(&self) -> String {
        if self.instrumental {
            return String::new();
        }
        if self.raw_mode {
            return self.raw.clone();
        }
        let mut counts = [0usize; 6];
        let mut out = String::new();
        for sec in &self.sections {
            if sec.text.trim().is_empty() {
                continue;
            }
            let header = match sec.kind {
                SectionKind::Other => {
                    if sec.custom_name.trim().is_empty() {
                        "Section".to_string()
                    } else {
                        sec.custom_name.trim().to_string()
                    }
                }
                k => {
                    let idx = SectionKind::ALL.iter().position(|x| *x == k).unwrap_or(0);
                    counts[idx] += 1;
                    if k == SectionKind::Chorus && counts[idx] == 1 {
                        k.name().to_string()
                    } else {
                        format!("{} {}", k.name(), counts[idx])
                    }
                }
            };
            out.push_str(&format!("[{header}]\n{}\n\n", sec.text.trim_end()));
        }
        out.trim_end().to_string()
    }
}

/// Hover "i" circle listing the lyric conventions the model accepts.
pub fn conventions_hint(ui: &mut Ui) {
    ui.label(RichText::new("ⓘ").small().color(THEME.text_muted)).on_hover_ui(|ui| {
        ui.set_max_width(340.0);
        ui.label(RichText::new("Lyric conventions accepted by the model").strong());
        ui.label(RichText::new(
            "[Verse 1], [Chorus], [Bridge], [Pre-Chorus], [Outro]… structure tags, numbered per kind.\n\
             [Instrumental] or [*] or empty lyrics → instrumental.\n\
             Optional timestamps: [00:12][Verse 2] line.\n\
             Plain lines without tags are treated as one unstructured lyric block.\n\
             Each line is stripped; \\n escapes become real line breaks.\n\
             Caption + lyrics must fit 4096 characters of model prompt (3950 in the inference bridge).",
        ).small());
    });
}

pub fn show(ui: &mut Ui, draft: &mut LyricsDraft) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if ui.selectable_label(draft.instrumental, "Instrumental").clicked() {
            draft.instrumental = !draft.instrumental;
            changed = true;
        }
        if ui.selectable_label(draft.raw_mode, "Raw text").clicked() {
            draft.raw_mode = !draft.raw_mode;
            changed = true;
        }
    });
    if draft.instrumental {
        ui.label(THEME.muted("No lyrics: the model writes an instrumental."));
        return changed;
    }
    if draft.raw_mode {
        changed |= ui
            .add(
                egui::TextEdit::multiline(&mut draft.raw)
                    .desired_rows(6)
                    .desired_width(f32::INFINITY)
                    .hint_text("[Verse 1]\nline one\n[Chorus]\nline two"),
            )
            .changed();
        return changed;
    }

    let mut remove: Option<usize> = None;
    let mut move_up: Option<usize> = None;
    let mut move_down: Option<usize> = None;
    let count = draft.sections.len();
    for (i, sec) in draft.sections.iter_mut().enumerate() {
        egui::Frame::new()
            .fill(THEME.bg_elevated)
            .stroke(egui::Stroke::new(1.0, THEME.border_subtle))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt(format!("sec_kind_{i}"))
                        .width(96.0)
                        .selected_text(sec.kind.name())
                        .show_ui(ui, |ui| {
                            for k in SectionKind::ALL {
                                changed |= ui
                                    .selectable_value(&mut sec.kind, k, k.name())
                                    .changed();
                            }
                        });
                    if sec.kind == SectionKind::Other {
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut sec.custom_name)
                                    .desired_width(110.0)
                                    .hint_text("header"),
                            )
                            .changed();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("✕").clicked() {
                            remove = Some(i);
                        }
                        if ui.small_button("↓").clicked() && i + 1 < count {
                            move_down = Some(i);
                        }
                        if ui.small_button("↑").clicked() && i > 0 {
                            move_up = Some(i);
                        }
                    });
                });
                changed |= ui
                    .add(
                        egui::TextEdit::multiline(&mut sec.text)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("lines…"),
                    )
                    .changed();
            });
    }
    if let Some(i) = remove {
        draft.sections.remove(i);
        changed = true;
    }
    if let Some(i) = move_up {
        draft.sections.swap(i, i - 1);
        changed = true;
    }
    if let Some(i) = move_down {
        draft.sections.swap(i, i + 1);
        changed = true;
    }
    ui.horizontal_wrapped(|ui| {
        for kind in SectionKind::ALL {
            if ui.button(format!("+ {}", kind.name())).clicked() {
                draft.sections.push(LyricSection::new(kind));
                changed = true;
            }
        }
        if draft.confirm_clear {
            ui.label(RichText::new("Delete all lyrics?").small().color(THEME.status_warn));
            if ui.button("Yes, clear").clicked() {
                draft.sections.clear();
                draft.confirm_clear = false;
                changed = true;
            }
            if ui.button("Keep").clicked() {
                draft.confirm_clear = false;
            }
        } else if ui.button("Clear").clicked() {
            draft.confirm_clear = true;
        }
    });
    let preview = draft.to_prompt();
    if !preview.is_empty() {
        ui.label(THEME.muted(format!("Prompt: {}", preview.chars().take(90).collect::<String>())));
    } else {
        ui.label(THEME.muted("Empty lyrics render an instrumental."));
    }
    changed
}
