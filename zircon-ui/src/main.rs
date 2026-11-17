mod app;
mod bridge;
mod state;
mod views;

fn main() -> Result<(), eframe::Error> {
    let icon_data = image::load_from_memory(include_bytes!("../assets/zigma_icon.png"))
        .ok()
        .map(|img| {
            let rgba = img.to_rgba8();
            let (width, height) = rgba.dimensions();
            eframe::egui::IconData {
                rgba: rgba.into_raw(),
                width,
                height,
            }
        });

    let mut viewport = eframe::egui::ViewportBuilder::default().with_inner_size([1440.0, 920.0]);
    if let Some(icon) = icon_data {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Zircon / Zigma",
        options,
        Box::new(|_cc| Ok(Box::new(app::ZirconApp::new()))),
    )
}
