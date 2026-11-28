mod app;
mod bridge;
mod file_dialog;
mod image_graph;
mod profiles;
mod state;
mod views;

fn ensure_writable_workspace_cwd() {
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    let is_root_or_ro =
        cwd == std::path::Path::new("/") || std::fs::create_dir_all(cwd.join(".zigma")).is_err();
    if !is_root_or_ro {
        return;
    }
    let mut candidates = Vec::new();
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        candidates.push(std::path::PathBuf::from(ws));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["../../..", "../../../.."] {
                let ws = dir.join(rel);
                if ws.join("Cargo.toml").is_file() {
                    if let Ok(canon) = std::fs::canonicalize(&ws) {
                        candidates.push(canon);
                    }
                }
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let h = std::path::PathBuf::from(home);
        candidates.push(h.join("Zigma"));
        candidates.push(h);
    }
    for dir in candidates {
        if dir.is_dir() && std::fs::create_dir_all(dir.join(".zigma")).is_ok() {
            let _ = std::env::set_current_dir(&dir);
            return;
        }
    }
}

fn main() -> Result<(), eframe::Error> {
    ensure_writable_workspace_cwd();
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
        "Zigma",
        options,
        Box::new(|_cc| Ok(Box::new(app::ZigmaApp::new()))),
    )
}
