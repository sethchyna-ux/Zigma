//! Shared Zigma Studio UI Kit (`eframe 0.37`).
//!
//! Provides cohesive obsidian/neon studio primitives reused across all 13 surfaces:
//! `draw_brand_emblem`, `status_pill`, `nav_tab`, `surface_header`, `section_card`,
//! `console_well`, `metric_tile`, `toggle_switch`, and `labeled_toggle_row`.

use crate::theme::palette;
use eframe::egui::{self, Color32, CornerRadius, Margin, Pos2, RichText, Sense, Stroke, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardTone {
    Neutral,
    CyanNode,
    VioletProgram,
    EmeraldSecure,
    AmberWarn,
    CoralDanger,
}

impl CardTone {
    pub fn border_color(self) -> Color32 {
        match self {
            Self::Neutral => palette::BORDER_SUBTLE,
            Self::CyanNode => Color32::from_rgba_unmultiplied(39, 225, 242, 165),
            Self::VioletProgram => Color32::from_rgba_unmultiplied(147, 102, 249, 165),
            Self::EmeraldSecure => Color32::from_rgba_unmultiplied(45, 212, 134, 165),
            Self::AmberWarn => Color32::from_rgba_unmultiplied(245, 166, 35, 175),
            Self::CoralDanger => Color32::from_rgba_unmultiplied(242, 85, 96, 185),
        }
    }

    pub fn header_tint(self) -> Color32 {
        match self {
            Self::Neutral => palette::TEXT_SECONDARY,
            Self::CyanNode => palette::CYAN,
            Self::VioletProgram => palette::VIOLET,
            Self::EmeraldSecure => palette::EMERALD,
            Self::AmberWarn => palette::AMBER,
            Self::CoralDanger => palette::CORAL,
        }
    }

    pub fn fill_color(self) -> Color32 {
        match self {
            Self::Neutral | Self::CyanNode | Self::VioletProgram => palette::BG_CARD,
            Self::EmeraldSecure => palette::EMERALD_FILL,
            Self::AmberWarn => palette::AMBER_FILL,
            Self::CoralDanger => palette::CORAL_FILL,
        }
    }
}

fn fill_width(ui: &mut egui::Ui) {
    let w = ui.available_width();
    if w.is_finite() && w > 0.0 {
        ui.set_width(w);
    }
}

/// Vector dual-tone Zigma "Z" geometric brand emblem (Violet top -> Cyan base).
pub fn draw_brand_emblem(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(6), palette::BG_CARD_RAISED);
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, palette::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
    let pad = size * 0.22;
    let left = rect.left() + pad;
    let right = rect.right() - pad;
    let top = rect.top() + pad;
    let bottom = rect.bottom() - pad;
    let mid = rect.center();

    p.line_segment(
        [Pos2::new(left, top), Pos2::new(right, top)],
        Stroke::new(2.4, palette::VIOLET),
    );
    p.line_segment(
        [Pos2::new(right, top), mid],
        Stroke::new(2.4, palette::VIOLET),
    );
    p.line_segment(
        [mid, Pos2::new(left, bottom)],
        Stroke::new(2.4, palette::CYAN),
    );
    p.line_segment(
        [Pos2::new(left, bottom), Pos2::new(right, bottom)],
        Stroke::new(2.4, palette::CYAN),
    );
}

/// Outlined capsule telemetry pill (`TUNNEL: ACTIVE`, `LATENCY: 1.8 ms`, `SECURE mTLS`).
pub fn status_pill(ui: &mut egui::Ui, label: &str, tone: CardTone) -> egui::Response {
    let (bg, border, fg) = match tone {
        CardTone::Neutral => (
            palette::BG_CARD_RAISED,
            palette::BORDER_STRONG,
            palette::TEXT_SECONDARY,
        ),
        CardTone::CyanNode => (palette::CYAN_FILL, palette::CYAN_DIM, palette::CYAN),
        CardTone::VioletProgram => (palette::VIOLET_FILL, palette::VIOLET_DIM, palette::VIOLET),
        CardTone::EmeraldSecure => (
            palette::EMERALD_FILL,
            Color32::from_rgb(26, 115, 76),
            palette::EMERALD,
        ),
        CardTone::AmberWarn => (
            palette::AMBER_FILL,
            Color32::from_rgb(130, 88, 22),
            palette::AMBER,
        ),
        CardTone::CoralDanger => (
            palette::CORAL_FILL,
            Color32::from_rgb(140, 44, 52),
            palette::CORAL,
        ),
    };

    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(
                RichText::new(label)
                    .monospace()
                    .size(11.0)
                    .strong()
                    .color(fg),
            );
        })
        .response
}

/// Horizontal studio tab button with illuminated cyan bottom indicator bar.
#[allow(dead_code)]
pub fn nav_tab(ui: &mut egui::Ui, selected: bool, icon: &str, label: &str) -> egui::Response {
    nav_tab_with_badge(ui, selected, icon, label, None, 0.0)
}

/// Horizontal studio tab button with an optional pulsing per-tab notification indicator.
pub fn nav_tab_with_badge(
    ui: &mut egui::Ui,
    selected: bool,
    icon: &str,
    label: &str,
    badge_rgb: Option<[u8; 3]>,
    pulse: f32,
) -> egui::Response {
    let text = if badge_rgb.is_some() {
        format!("{icon}  {label}  ●")
    } else {
        format!("{icon}  {label}")
    };
    let fg = if selected {
        Color32::WHITE
    } else if badge_rgb.is_some() {
        palette::TEXT_PRIMARY
    } else {
        palette::TEXT_SECONDARY
    };
    let fill = if selected {
        palette::BG_CARD_RAISED
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if let Some([r, g, b]) = badge_rgb {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 150))
    } else {
        Stroke::NONE
    };

    let btn = egui::Button::new(RichText::new(text).size(12.5).strong().color(fg))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(6));

    let resp = ui.add(btn);
    if let Some([r, g, b]) = badge_rgb {
        let dot_center = Pos2::new(resp.rect.right() - 9.0, resp.rect.top() + 8.0);
        let halo_alpha = (75.0 + pulse * 130.0).clamp(0.0, 255.0) as u8;
        ui.painter().circle_filled(
            dot_center,
            6.5,
            Color32::from_rgba_unmultiplied(r, g, b, halo_alpha),
        );
        ui.painter()
            .circle_filled(dot_center, 3.8, Color32::from_rgb(r, g, b));
    }
    if selected || resp.hovered() {
        let line_color = if selected {
            palette::CYAN
        } else {
            palette::BORDER_STRONG
        };
        let y = resp.rect.bottom() + 2.0;
        ui.painter().line_segment(
            [
                Pos2::new(resp.rect.left() + 6.0, y),
                Pos2::new(resp.rect.right() - 6.0, y),
            ],
            Stroke::new(if selected { 2.4 } else { 1.2 }, line_color),
        );
    }
    resp
}

/// Standard Studio Surface Top Banner (eyebrow + title + subtitle + right action pills).
pub fn surface_header(
    ui: &mut egui::Ui,
    eyebrow: &str,
    title: &str,
    subtitle: &str,
    tone: CardTone,
    right_controls: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::new()
        .fill(palette::BG_CARD)
        .stroke(Stroke::new(1.0, tone.border_color()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            fill_width(ui);
            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new(eyebrow.to_uppercase())
                            .size(10.5)
                            .strong()
                            .color(tone.header_tint()),
                    );
                    ui.label(
                        RichText::new(title)
                            .size(17.0)
                            .strong()
                            .color(palette::TEXT_PRIMARY),
                    );
                    if !subtitle.is_empty() {
                        ui.label(
                            RichText::new(subtitle)
                                .size(11.5)
                                .color(palette::TEXT_SECONDARY),
                        );
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    right_controls(ui);
                });
            });
        });
    ui.add_space(8.0);
}

/// Elevated rounded studio card with optional uppercase header label.
pub fn section_card<R>(
    ui: &mut egui::Ui,
    title: &str,
    tone: CardTone,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    egui::Frame::new()
        .fill(tone.fill_color())
        .stroke(Stroke::new(1.0, tone.border_color()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            fill_width(ui);
            if !title.is_empty() {
                ui.label(
                    RichText::new(title.to_uppercase())
                        .size(11.0)
                        .strong()
                        .color(tone.header_tint()),
                );
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);
            }
            add_contents(ui)
        })
        .inner
}

/// Recessed `#080B10` console/log well for telemetry streams, CLI prompts, and code blocks.
pub fn console_well<R>(
    ui: &mut egui::Ui,
    accent_border: Option<Color32>,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let stroke_color = accent_border.unwrap_or(palette::BORDER_SUBTLE);
    egui::Frame::new()
        .fill(palette::BG_WELL)
        .stroke(Stroke::new(1.0, stroke_color))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            fill_width(ui);
            add_contents(ui)
        })
        .inner
}

/// Compact KPI metric tile (`Address`, `Core Runtime`, `VRAM`, `Forward Latency`).
pub fn metric_tile(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    accent: Color32,
    min_width: f32,
) {
    egui::Frame::new()
        .fill(palette::BG_WELL)
        .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(min_width);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(label).size(10.5).color(palette::TEXT_MUTED));
                ui.label(
                    RichText::new(value)
                        .monospace()
                        .size(13.0)
                        .strong()
                        .color(accent),
                );
            });
        });
}

/// Animated pill toggle switch matching the Node Tunnel control switches.
pub fn toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let desired_size = Vec2::new(34.0, 18.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::CheckBox, ui.is_enabled(), *on, "")
    });

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
        let bg = if *on {
            palette::CYAN_DIM
        } else {
            palette::BG_WELL
        };
        let border = if *on {
            palette::CYAN
        } else {
            palette::BORDER_STRONG
        };
        let radius = 0.5 * rect.height();
        ui.painter()
            .rect_filled(rect, CornerRadius::same(radius as u8), bg);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(radius as u8),
            Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );
        let circle_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        let center = Pos2::new(circle_x, rect.center().y);
        let knob_color = if *on {
            Color32::WHITE
        } else {
            palette::TEXT_MUTED
        };
        ui.painter().circle_filled(center, radius - 3.0, knob_color);
    }
    response
}

/// Full-width row with a label on the left and a `toggle_switch` on the right.
pub fn labeled_toggle_row(
    ui: &mut egui::Ui,
    label: &str,
    on: &mut bool,
    hover_hint: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let lbl = ui.label(RichText::new(label).size(12.5).color(palette::TEXT_PRIMARY));
        if !hover_hint.is_empty() {
            lbl.on_hover_text(hover_hint);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let sw = toggle_switch(ui, on);
            let sw = if hover_hint.is_empty() {
                sw
            } else {
                sw.on_hover_text(hover_hint)
            };
            if sw.changed() {
                changed = true;
            }
        });
    });
    changed
}
