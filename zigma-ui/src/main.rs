mod agent_scheduler;
mod agent_skills;
mod agent_state;
mod app;
mod bridge;
mod file_dialog;
mod image_graph;
#[cfg(target_os = "macos")]
mod macos_menu;
mod node_gui;
mod profiles;
mod rpc_token;
mod state;
mod sysmon;
mod theme;
mod tokenizer_registry;
mod ui_kit;
mod views;
mod voice_state;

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
    rpc_token::init();

    if let Some(node_cfg) = node_gui::parse_node_gui_args(std::env::args()) {
        return node_gui::run_node_gui(node_cfg);
    }

    let icon_data = image::load_from_memory(include_bytes!("../assets/zigma_icon.png"))
        .ok()
        .map(|img| {
            // Downscale from 1024x1024 (4 MiB RGBA) to 256x256 (256 KiB RGBA) for window icon.
            let resized = if img.width() > 256 || img.height() > 256 {
                img.resize_exact(256, 256, image::imageops::FilterType::Lanczos3)
            } else {
                img
            };
            let rgba = resized.to_rgba8();
            let (width, height) = rgba.dimensions();
            eframe::egui::IconData {
                rgba: rgba.into_raw(),
                width,
                height,
            }
        });

    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_inner_size([1680.0, 1040.0])
        .with_min_inner_size([1120.0, 720.0])
        .with_maximized(true)
        .with_resizable(true);
    if let Some(icon) = icon_data {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    let window_title = format!(
        "Zigma Studio v{} ({})",
        env!("CARGO_PKG_VERSION"),
        env!("ZIGMA_GIT_SHA")
    );
    eframe::run_native(
        &window_title,
        options,
        Box::new(|_cc| {
            #[cfg(target_os = "macos")]
            macos_menu::install();
            Ok(Box::new(app::ZigmaApp::new()))
        }),
    )
}
