mod agent_skills;
mod agent_state;
mod app;
mod bridge;
mod file_dialog;
mod image_graph;
#[cfg(target_os = "macos")]
mod macos_menu;
mod profiles;
mod state;
mod sysmon;
mod theme;
mod tokenizer_registry;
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

fn load_rpc_token_environment() {
    if std::env::var("ZIGMA_RPC_TOKEN")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
    {
        return;
    }
    // 1. Check primary user token file: ~/.zigma/rpc_token
    if let Some(home) = std::env::var_os("HOME") {
        let primary = std::path::PathBuf::from(&home).join(".zigma/rpc_token");
        if let Ok(token) = std::fs::read_to_string(&primary) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                std::env::set_var("ZIGMA_RPC_TOKEN", trimmed);
                return;
            }
        }
    }
    // 2. Check app bundle Resources: <exe>/../Resources/rpc_token
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            let bundle_token = macos_dir.join("../Resources/rpc_token");
            if let Ok(token) = std::fs::read_to_string(&bundle_token) {
                let trimmed = token.trim();
                if !trimmed.is_empty() {
                    std::env::set_var("ZIGMA_RPC_TOKEN", trimmed);
                    return;
                }
            }
        }
    }
    // 3. Check workspace metadata directory: .zigma/rpc_token or .zigma/token
    for candidate in [".zigma/rpc_token", ".zigma/token"] {
        if let Ok(token) = std::fs::read_to_string(candidate) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                std::env::set_var("ZIGMA_RPC_TOKEN", trimmed);
                return;
            }
        }
    }
    // 4. Check user configuration directory: ~/.config/zigma/rpc_token
    if let Some(home) = std::env::var_os("HOME") {
        let user_token = std::path::PathBuf::from(home).join(".config/zigma/rpc_token");
        if let Ok(token) = std::fs::read_to_string(user_token) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                std::env::set_var("ZIGMA_RPC_TOKEN", trimmed);
            }
        }
    }
}

fn main() -> Result<(), eframe::Error> {
    ensure_writable_workspace_cwd();
    load_rpc_token_environment();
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
        "Zigma v{} ({})",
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
