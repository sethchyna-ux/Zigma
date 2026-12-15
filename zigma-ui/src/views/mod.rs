pub mod agent;
pub mod checkpoints;
pub mod datasets;
pub mod image_studio;
pub mod inference;
pub mod model_export;
pub mod nodes;
pub mod planner;
pub mod security;
pub mod terminal;
pub mod tokenizers;
pub mod training;
pub mod tunnel;
pub mod voice;

use eframe::egui;

/// Keep a view's child content as wide as the space allocated by its parent.
/// Egui containers otherwise tend to size content to its intrinsic width,
/// which leaves large unused areas on maximized windows.
pub fn fill_available_width(ui: &mut egui::Ui) {
    let width = ui.available_width();
    if width.is_finite() && width > 0.0 {
        ui.set_width(width);
    }
}

/// Grow flexible fields with their current panel while preserving a compact
/// minimum width at the smallest supported window size.
pub fn responsive_field_width(ui: &egui::Ui, minimum: f32, reserved: f32) -> f32 {
    (ui.available_width() - reserved).max(minimum)
}

/// Single-line `TextEdit` with an explicit minimum width so `egui::Grid` columns never collapse to ~40px.
pub fn grid_text_edit(
    ui: &mut egui::Ui,
    value: &mut String,
    min_width: f32,
    desired_width: f32,
    hint: &str,
) -> egui::Response {
    let h = ui.spacing().interact_size.y;
    ui.add(
        egui::TextEdit::singleline(value)
            .min_size(egui::vec2(min_width, h))
            .desired_width(desired_width.max(min_width))
            .hint_text(hint),
    )
}

/// Renders a compact numeric control with step decrement (-) and increment (+) buttons and an editable `DragValue`.
pub fn drag_num<T>(
    ui: &mut egui::Ui,
    value_str: &mut String,
    range: std::ops::RangeInclusive<T>,
    speed: f64,
    decimals: Option<usize>,
    prefix: Option<&str>,
) where
    T: egui::emath::Numeric + std::str::FromStr + std::fmt::Display,
{
    let min_val = range.start().to_f64();
    let max_val = range.end().to_f64();
    let mut num = value_str.trim().parse::<T>().unwrap_or(*range.start());
    let step = if speed > 0.0 { speed } else { 1.0 };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;

        let minus_enabled = num.to_f64() > min_val;
        if ui
            .add_enabled(
                minus_enabled,
                egui::Button::new("-").min_size(egui::vec2(16.0, 16.0)),
            )
            .clicked()
        {
            let next = (num.to_f64() - step).max(min_val).min(max_val);
            num = T::from_f64(next);
            *value_str = if let Some(d) = decimals {
                format!("{:.*}", d, next)
            } else {
                num.to_string()
            };
        }

        // Keep enough room for the current digits (plus any prefix) so large values
        // such as vocab_size 256000 are never clipped by the compact +/- controls.
        let digit_width = format!("{}{}", prefix.unwrap_or_default(), num)
            .len()
            .max(3) as f32
            * 8.0
            + 22.0;
        let mut drag = egui::DragValue::new(&mut num)
            .range(range)
            .speed(speed)
            .min_size(egui::vec2(
                digit_width.clamp(52.0, 132.0),
                ui.spacing().interact_size.y,
            ));
        if let Some(d) = decimals {
            drag = drag.fixed_decimals(d);
        }
        if let Some(p) = prefix {
            drag = drag.prefix(p);
        }
        if ui.add(drag).changed() {
            *value_str = if let Some(d) = decimals {
                format!("{:.*}", d, num.to_f64())
            } else {
                num.to_string()
            };
        }

        let plus_enabled = num.to_f64() < max_val;
        if ui
            .add_enabled(
                plus_enabled,
                egui::Button::new("+").min_size(egui::vec2(16.0, 16.0)),
            )
            .clicked()
        {
            let next = (num.to_f64() + step).max(min_val).min(max_val);
            num = T::from_f64(next);
            *value_str = if let Some(d) = decimals {
                format!("{:.*}", d, next)
            } else {
                num.to_string()
            };
        }
    });
}
