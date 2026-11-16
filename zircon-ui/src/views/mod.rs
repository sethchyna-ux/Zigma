pub mod checkpoints;
pub mod inference;
pub mod planner;
pub mod security;
pub mod training;

use eframe::egui;

/// Renders a compact `DragValue` backed by a string-stored numeric field.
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
    let mut num = value_str.trim().parse::<T>().unwrap_or(*range.start());
    let mut drag = egui::DragValue::new(&mut num).range(range).speed(speed);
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
}
