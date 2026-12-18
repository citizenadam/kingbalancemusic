use egui::Color32;

/// Centralised design tokens. Surfaces step through four dark luminance tiers;
/// corners and spacing stay small so the layout keeps its dense, utilitarian feel.
#[derive(Clone, Copy)]
pub struct Theme {
    pub bg_canvas: Color32,
    pub bg_panel: Color32,
    pub bg_elevated: Color32,
    pub bg_hover: Color32,
    pub bg_recessed: Color32,
    pub border_subtle: Color32,
    pub accent_primary: Color32,
    pub accent_hover: Color32,
    pub accent_active: Color32,
    pub accent_focus: Color32,
    pub on_accent: Color32,
    pub status_ok: Color32,
    pub status_idle: Color32,
    pub status_warn: Color32,
    pub status_error: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub radius: f32,
}

impl Theme {
    pub const fn dark() -> Self {
        Self {
            bg_canvas: Color32::from_rgb(0x0e, 0x0f, 0x12),
            bg_panel: Color32::from_rgb(0x14, 0x16, 0x1a),
            bg_elevated: Color32::from_rgb(0x1a, 0x1d, 0x23),
            bg_hover: Color32::from_rgb(0x20, 0x24, 0x2c),
            bg_recessed: Color32::from_rgb(0x0b, 0x0c, 0x0f),
            border_subtle: Color32::from_rgb(0x26, 0x2a, 0x33),
            accent_primary: Color32::from_rgb(0xd8, 0xa8, 0x55),
            accent_hover: Color32::from_rgb(0xe6, 0xb9, 0x6a),
            accent_active: Color32::from_rgb(0xc2, 0x93, 0x44),
            accent_focus: Color32::from_rgb(0xf0, 0xcc, 0x8a),
            on_accent: Color32::from_rgb(0x14, 0x11, 0x0a),
            status_ok: Color32::from_rgb(0x76, 0xcd, 0x8a),
            status_idle: Color32::from_rgb(0x91, 0x95, 0xa0),
            status_warn: Color32::from_rgb(0xe0, 0xb4, 0x5e),
            status_error: Color32::from_rgb(0xee, 0x70, 0x70),
            text_primary: Color32::from_rgb(0xd2, 0xd5, 0xdc),
            text_muted: Color32::from_rgb(0x8c, 0x91, 0x9d),
            radius: 5.0,
        }
    }
}

pub const THEME: Theme = Theme::dark();

impl Theme {
    /// Install the tokens into egui's global style.
    pub fn apply(&self, ctx: &egui::Context) {
        ctx.set_theme(egui::ThemePreference::Dark);
        ctx.all_styles_mut(|style| {
            style.spacing.item_spacing = egui::vec2(7.0, 5.0);
            style.spacing.button_padding = egui::vec2(10.0, 6.0);
            style.spacing.interact_size.y = 24.0;
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = self.bg_canvas;
            visuals.window_fill = self.bg_panel;
            visuals.extreme_bg_color = self.bg_recessed;
            visuals.faint_bg_color = self.bg_elevated;
            visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0xd8, 0xa8, 0x55, 48);
            visuals.selection.stroke = egui::Stroke::new(1.0, self.accent_primary);
            visuals.widgets.noninteractive.bg_fill = self.bg_panel;
            visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, self.border_subtle);
            visuals.widgets.inactive.bg_fill = self.bg_elevated;
            visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, self.border_subtle);
            visuals.widgets.inactive.weak_bg_fill = self.bg_elevated;
            visuals.widgets.hovered.bg_fill = self.bg_hover;
            visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, self.border_subtle);
            visuals.widgets.hovered.weak_bg_fill = self.bg_hover;
            visuals.widgets.active.bg_fill = Color32::from_rgb(0x40, 0x3a, 0x2a);
            visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, self.accent_primary);
            visuals.widgets.active.weak_bg_fill = Color32::from_rgb(0x40, 0x3a, 0x2a);
            visuals.widgets.open.bg_fill = self.bg_hover;
            visuals.window_corner_radius = egui::CornerRadius::same(self.radius as u8);
            visuals.menu_corner_radius = egui::CornerRadius::same(self.radius as u8);
            visuals.hyperlink_color = self.accent_primary;
            visuals.override_text_color = Some(self.text_primary);
            style.visuals = visuals;
            style.text_styles.insert(egui::TextStyle::Body, egui::FontId::proportional(13.0));
            style.text_styles.insert(egui::TextStyle::Button, egui::FontId::proportional(13.0));
            style.text_styles.insert(egui::TextStyle::Small, egui::FontId::proportional(11.5));
            style.text_styles.insert(egui::TextStyle::Heading, egui::FontId::proportional(17.0));
            style.text_styles.insert(egui::TextStyle::Monospace, egui::FontId::monospace(11.5));
        });
    }

    /// A rounded pill with a faint tinted background, used for statuses.
    pub fn pill(&self, ui: &mut egui::Ui, text: &str, color: Color32) {
        let tint = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 26);
        egui::Frame::new()
            .fill(tint)
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(7, 2))
            .show(ui, |ui| {
                ui.label(egui::RichText::new(text).small().color(color));
            });
    }

    pub fn card<'a>(&self, ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
        egui::Frame::new()
            .fill(self.bg_elevated)
            .stroke(egui::Stroke::new(1.0, self.border_subtle))
            .corner_radius(self.radius)
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, add);
    }

    pub fn hairline(&self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let y = rect.top() + ui.spacing().item_spacing.y * 0.5;
        ui.painter()
            .hline(rect.x_range(), y, egui::Stroke::new(1.0, self.border_subtle));
        ui.add_space(ui.spacing().item_spacing.y);
    }

    pub fn section_title(&self, ui: &mut egui::Ui, text: &str) {
        ui.label(egui::RichText::new(text).strong().size(13.5).color(self.accent_primary));
    }

    pub fn muted(&self, text: impl Into<String>) -> egui::RichText {
        egui::RichText::new(text.into()).small().color(self.text_muted)
    }

    pub fn mono(&self, text: impl Into<String>) -> egui::RichText {
        egui::RichText::new(text.into()).monospace().color(self.text_primary)
    }

    pub fn state_color(&self, state: &str) -> Color32 {
        match state {
            "complete" => self.status_ok,
            "running" | "queued" => self.accent_primary,
            "error" => self.status_error,
            _ => self.status_idle,
        }
    }

    pub fn state_label(&self, state: &str) -> &'static str {
        match state {
            "complete" => "done",
            "running" => "generating",
            "queued" => "queued",
            "error" => "error",
            "cancelled" => "cancelled",
            _ => "idle",
        }
    }

    /// Section header with a hairline underneath.
    pub fn header(&self, ui: &mut egui::Ui, text: &str) {
        self.section_title(ui, text);
        self.hairline(ui);
    }

    /// Primary action button: filled accent with hover lift and a visible focus ring.
    pub fn primary_button(&self, ui: &mut egui::Ui, enabled: bool, text: &str) -> egui::Response {
        let mut style = (**ui.style()).clone();
        style.visuals.widgets.inactive.weak_bg_fill = self.accent_primary;
        style.visuals.widgets.hovered.weak_bg_fill = self.accent_hover;
        style.visuals.widgets.active.weak_bg_fill = self.accent_active;
        style.visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, self.accent_focus);
        style.visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, self.accent_focus);
        let resp = ui
            .scope(|ui| {
                ui.set_style(style);
                ui.add_enabled(
                    enabled,
                    egui::Button::new(egui::RichText::new(text).strong().color(self.on_accent))
                        .corner_radius(self.radius)
                        .min_size(egui::vec2(ui.available_width(), 30.0)),
                )
            })
            .inner;
        if resp.has_focus() {
            ui.painter().rect_stroke(
                resp.rect.expand(1.5),
                self.radius,
                egui::Stroke::new(1.0, self.accent_focus),
                egui::StrokeKind::Outside,
            );
        }
        resp
    }
}

pub fn fmt_clock(seconds: f64) -> String {
    let s = if seconds.is_finite() && seconds > 0.0 { seconds as u64 } else { 0 };
    format!("{}:{:02}", s / 60, s % 60)
}

