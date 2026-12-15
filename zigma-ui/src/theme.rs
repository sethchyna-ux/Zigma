use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Visuals};

/// Canonical Zigma Studio palette: Obsidian `#0B0E14` surfaces with dual-neon
/// Cyan (`#27E1F2` Compute Node) and Violet (`#9366F9` Program / Agent) accents.
pub mod palette {
    use eframe::egui::Color32;

    // Core obsidian surfaces
    pub const BG_ABYSS: Color32 = Color32::from_rgb(11, 14, 20);        // #0B0E14
    pub const BG_HEADER: Color32 = Color32::from_rgb(14, 18, 26);       // #0E121A
    pub const BG_CARD: Color32 = Color32::from_rgb(17, 22, 34);         // #111622
    pub const BG_CARD_RAISED: Color32 = Color32::from_rgb(23, 30, 45);  // #171E2D
    pub const BG_WELL: Color32 = Color32::from_rgb(8, 11, 16);          // #080B10
    pub const BG_WIDGET: Color32 = Color32::from_rgb(25, 33, 49);       // #192131
    pub const BG_WIDGET_HOVER: Color32 = Color32::from_rgb(35, 46, 68); // #232E44

    // Hairline borders
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 44, 61);   // #222C3D
    pub const BORDER_STRONG: Color32 = Color32::from_rgb(52, 67, 92);   // #34435C

    // Dual brand neon accents (Cyan = Compute Node, Violet = Program / Agent)
    pub const CYAN: Color32 = Color32::from_rgb(39, 225, 242);          // #27E1F2
    pub const CYAN_DIM: Color32 = Color32::from_rgb(19, 78, 94);        // #134E5E
    pub const CYAN_FILL: Color32 = Color32::from_rgb(14, 38, 50);       // #0E2632

    pub const VIOLET: Color32 = Color32::from_rgb(147, 102, 249);       // #9366F9
    pub const VIOLET_DIM: Color32 = Color32::from_rgb(64, 43, 117);     // #402B75
    pub const VIOLET_FILL: Color32 = Color32::from_rgb(25, 20, 48);     // #191430

    // Semantic telemetry tones
    pub const EMERALD: Color32 = Color32::from_rgb(45, 212, 134);       // #2DD486
    pub const EMERALD_FILL: Color32 = Color32::from_rgb(14, 46, 34);    // #0E2E22
    pub const AMBER: Color32 = Color32::from_rgb(245, 166, 35);         // #F5A623
    pub const AMBER_FILL: Color32 = Color32::from_rgb(52, 36, 14);      // #34240E
    pub const CORAL: Color32 = Color32::from_rgb(242, 85, 96);          // #F25560
    pub const CORAL_FILL: Color32 = Color32::from_rgb(58, 20, 26);      // #3A141A

    // Text hierarchy
    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 242, 250);   // #ECF2FA
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(162, 177, 198); // #A2B1C6
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(108, 123, 145);     // #6C7B91
}

/// Applies the shared Zigma Studio Obsidian + Cyan/Violet visual theme.
pub fn apply(ctx: &egui::Context) {
    ctx.options_mut(|options| options.zoom_with_keyboard = true);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();

    style.spacing.item_spacing = egui::vec2(8.0, 7.0);
    style.spacing.button_padding = egui::vec2(11.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.menu_margin = Margin::same(8);
    style.spacing.indent = 16.0;

    let mut visuals = Visuals::dark();
    visuals.panel_fill = palette::BG_ABYSS;
    visuals.window_fill = palette::BG_CARD;
    visuals.extreme_bg_color = palette::BG_WELL;
    visuals.faint_bg_color = palette::BG_CARD_RAISED;
    visuals.code_bg_color = palette::BG_WELL;
    visuals.text_edit_bg_color = Some(palette::BG_WELL);
    visuals.override_text_color = Some(palette::TEXT_PRIMARY);
    visuals.weak_text_color = Some(palette::TEXT_SECONDARY);
    visuals.hyperlink_color = palette::CYAN;
    visuals.warn_fg_color = palette::AMBER;
    visuals.error_fg_color = palette::CORAL;

    visuals.selection.bg_fill = palette::CYAN_DIM;
    visuals.selection.stroke = Stroke::new(1.0, palette::CYAN);

    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0, palette::BORDER_SUBTLE);
    visuals.button_frame = true;
    visuals.collapsing_header_frame = true;
    visuals.striped = false;

    visuals.widgets.noninteractive.bg_fill = palette::BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = palette::BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, palette::BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, palette::TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    visuals.widgets.inactive.bg_fill = palette::BG_WIDGET;
    visuals.widgets.inactive.weak_bg_fill = palette::BG_WIDGET;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, palette::BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, palette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = palette::BG_WIDGET_HOVER;
    visuals.widgets.hovered.weak_bg_fill = palette::BG_WIDGET_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, palette::CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = palette::CYAN_DIM;
    visuals.widgets.active.weak_bg_fill = palette::CYAN_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, palette::CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.widgets.open.bg_fill = palette::BG_CARD_RAISED;
    visuals.widgets.open.weak_bg_fill = palette::BG_CARD_RAISED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, palette::CYAN);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(6);

    style.visuals = visuals;
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}
