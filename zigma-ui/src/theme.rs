use eframe::egui;

/// Shared Zigma visual language: quiet charcoal surfaces with a cool cyan action
/// color and a warm amber warning color. Keeping this in one place prevents each
/// studio from inventing a separate palette.
pub fn apply(ctx: &egui::Context) {
    ctx.options_mut(|options| options.zoom_with_keyboard = true);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 6.0);
    style.spacing.window_margin = egui::Margin::same(14);
    style.spacing.menu_margin = egui::Margin::same(8);
    style.visuals = egui::Visuals::dark();

    let bg = egui::Color32::from_rgb(15, 19, 27);
    let panel = egui::Color32::from_rgb(20, 25, 35);
    let raised = egui::Color32::from_rgb(28, 35, 47);
    let accent = egui::Color32::from_rgb(87, 205, 235);
    let accent_dim = egui::Color32::from_rgb(35, 86, 104);
    let text = egui::Color32::from_rgb(231, 238, 246);
    let weak_text = egui::Color32::from_rgb(151, 166, 184);

    style.visuals.panel_fill = bg;
    style.visuals.window_fill = panel;
    style.visuals.extreme_bg_color = egui::Color32::from_rgb(10, 14, 20);
    style.visuals.faint_bg_color = egui::Color32::from_rgb(24, 30, 41);
    style.visuals.code_bg_color = egui::Color32::from_rgb(11, 16, 23);
    style.visuals.text_edit_bg_color = Some(egui::Color32::from_rgb(12, 17, 24));
    style.visuals.override_text_color = Some(text);
    style.visuals.weak_text_color = Some(weak_text);
    style.visuals.hyperlink_color = accent;
    style.visuals.selection.bg_fill = accent_dim;
    style.visuals.selection.stroke = egui::Stroke::new(1.0, accent);
    style.visuals.window_corner_radius = egui::CornerRadius::same(10);
    style.visuals.menu_corner_radius = egui::CornerRadius::same(8);
    style.visuals.window_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(48, 61, 78));
    style.visuals.button_frame = true;
    style.visuals.collapsing_header_frame = true;
    style.visuals.striped = true;

    style.visuals.widgets.noninteractive.bg_fill = panel;
    style.visuals.widgets.noninteractive.fg_stroke.color = weak_text;
    style.visuals.widgets.inactive.bg_fill = raised;
    style.visuals.widgets.inactive.weak_bg_fill = raised;
    style.visuals.widgets.inactive.fg_stroke.color = text;
    style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(42, 55, 70);
    style.visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(42, 55, 70);
    style.visuals.widgets.hovered.fg_stroke.color = egui::Color32::WHITE;
    style.visuals.widgets.active.bg_fill = accent_dim;
    style.visuals.widgets.active.weak_bg_fill = accent_dim;
    style.visuals.widgets.active.fg_stroke.color = egui::Color32::WHITE;
    for widget in [
        &mut style.visuals.widgets.noninteractive,
        &mut style.visuals.widgets.inactive,
        &mut style.visuals.widgets.hovered,
        &mut style.visuals.widgets.active,
    ] {
        widget.corner_radius = egui::CornerRadius::same(6);
    }

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}
