use eframe::egui;
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Mutex, MutexGuard, OnceLock};

#[derive(Clone, Copy)]
enum DialogKind {
    PickFile,
    PickFolder,
    SaveFile,
}

#[derive(Default)]
struct FileDialogState {
    in_flight: bool,
    results: HashMap<String, PathBuf>,
}

impl FileDialogState {
    fn record_result(&mut self, key: String, chosen: Option<PathBuf>) {
        self.in_flight = false;
        if let Some(path) = chosen {
            self.results.insert(key, path);
        }
    }

    fn take(&mut self, key: &str) -> Option<PathBuf> {
        self.results.remove(key)
    }
}

static DIALOG_STATE: OnceLock<Mutex<FileDialogState>> = OnceLock::new();

fn lock_state() -> MutexGuard<'static, FileDialogState> {
    DIALOG_STATE
        .get_or_init(|| Mutex::new(FileDialogState::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn build_async_dialog(
    title: Option<&str>,
    filters: &[(String, Vec<String>)],
) -> rfd::AsyncFileDialog {
    let mut dialog = rfd::AsyncFileDialog::new();
    if let Some(title) = title {
        dialog = dialog.set_title(title);
    }
    for (name, extensions) in filters {
        let ext_refs: Vec<&str> = extensions.iter().map(String::as_str).collect();
        dialog = dialog.add_filter(name, &ext_refs);
    }
    dialog
}

fn start_async_dialog(
    dialog: rfd::AsyncFileDialog,
    kind: DialogKind,
) -> Pin<Box<dyn Future<Output = Option<rfd::FileHandle>> + Send>> {
    match kind {
        DialogKind::PickFile => Box::pin(dialog.pick_file()),
        DialogKind::PickFolder => Box::pin(dialog.pick_folder()),
        DialogKind::SaveFile => Box::pin(dialog.save_file()),
    }
}

fn finish_dialog(key: String, chosen: Option<PathBuf>, repaint_ctx: egui::Context) {
    lock_state().record_result(key, chosen);
    repaint_ctx.request_repaint();
}

fn launch(
    ctx: &egui::Context,
    key: String,
    kind: DialogKind,
    title: Option<&str>,
    filters: &[(&str, &[&str])],
) {
    {
        let mut state = lock_state();
        if state.in_flight {
            return;
        }
        state.in_flight = true;
    }

    let title_owned = title.map(str::to_string);
    let filters_owned: Vec<(String, Vec<String>)> = filters
        .iter()
        .map(|(name, exts)| {
            (
                (*name).to_string(),
                exts.iter().map(|ext| (*ext).to_string()).collect(),
            )
        })
        .collect();
    let repaint_ctx = ctx.clone();

    #[cfg(target_os = "macos")]
    dispatch2::DispatchQueue::main().exec_async(move || {
        // Defer past the active winit event handler so NSWindow sheet presentation cannot re-enter it.
        let dialog = build_async_dialog(title_owned.as_deref(), &filters_owned);
        let future = start_async_dialog(dialog, kind);
        let fallback_ctx = repaint_ctx.clone();
        if std::thread::Builder::new()
            .name("zigma-file-dialog".into())
            .spawn(move || {
                let chosen = pollster::block_on(future).map(|handle| handle.path().to_path_buf());
                finish_dialog(key, chosen, repaint_ctx);
            })
            .is_err()
        {
            lock_state().in_flight = false;
            fallback_ctx.request_repaint();
        }
    });

    #[cfg(not(target_os = "macos"))]
    {
        let fallback_ctx = repaint_ctx.clone();
        if std::thread::Builder::new()
            .name("zigma-file-dialog".into())
            .spawn(move || {
                let dialog = build_async_dialog(title_owned.as_deref(), &filters_owned);
                let future = start_async_dialog(dialog, kind);
                let chosen = pollster::block_on(future).map(|handle| handle.path().to_path_buf());
                finish_dialog(key, chosen, repaint_ctx);
            })
            .is_err()
        {
            lock_state().in_flight = false;
            fallback_ctx.request_repaint();
        }
    }
}

/// Requests an asynchronous file picker dialog keyed by `key`.
pub fn pick_file(
    ctx: &egui::Context,
    key: impl Into<String>,
    title: Option<&str>,
    filters: &[(&str, &[&str])],
) {
    launch(ctx, key.into(), DialogKind::PickFile, title, filters);
}

/// Requests an asynchronous folder picker dialog keyed by `key`.
pub fn pick_folder(ctx: &egui::Context, key: impl Into<String>, title: Option<&str>) {
    launch(ctx, key.into(), DialogKind::PickFolder, title, &[]);
}

/// Requests an asynchronous save-file dialog keyed by `key`.
pub fn save_file(
    ctx: &egui::Context,
    key: impl Into<String>,
    title: Option<&str>,
    filters: &[(&str, &[&str])],
) {
    launch(ctx, key.into(), DialogKind::SaveFile, title, filters);
}

/// Consumes a completed dialog selection for `key`, returning it at most once.
pub fn take(key: &str) -> Option<PathBuf> {
    lock_state().take(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_records_clears_in_flight_and_consumes_once() {
        let mut state = FileDialogState {
            in_flight: true,
            results: HashMap::new(),
        };
        assert_eq!(state.take("missing"), None);

        let expected = PathBuf::from("/tmp/example.safetensors");
        state.record_result("test.pick".into(), Some(expected.clone()));
        assert!(!state.in_flight);
        assert_eq!(state.take("test.pick"), Some(expected));
        assert_eq!(state.take("test.pick"), None);
    }

    #[test]
    fn cancelled_dialog_clears_in_flight_without_inserting_result() {
        let mut state = FileDialogState {
            in_flight: true,
            results: HashMap::new(),
        };
        state.record_result("test.cancel".into(), None);
        assert!(!state.in_flight);
        assert_eq!(state.take("test.cancel"), None);
    }
}
