mod app;
mod bridge;
mod state;
mod views;

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1440.0, 920.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Zircon / Zigma",
        options,
        Box::new(|_cc| Ok(Box::new(app::ZirconApp::new()))),
    )
}
