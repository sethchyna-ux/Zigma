use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{OnceLock, RwLock};

static RPC_TOKEN_STORE: OnceLock<RpcTokenStore> = OnceLock::new();

#[derive(Debug, Default)]
struct RpcTokenStore {
    token: RwLock<Option<String>>,
}

impl RpcTokenStore {
    fn new(initial: Option<String>) -> Self {
        Self {
            token: RwLock::new(normalize_token(initial.as_deref())),
        }
    }

    fn get(&self) -> Option<String> {
        let guard = self.token.read().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    }

    fn set(&self, value: &str) {
        let mut guard = self.token.write().unwrap_or_else(|e| e.into_inner());
        *guard = normalize_token(Some(value));
    }

    fn clear(&self) {
        let mut guard = self.token.write().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    fn apply_to_command(&self, cmd: &mut Command) {
        match self.get() {
            Some(token) => {
                cmd.env("ZIGMA_RPC_TOKEN", token);
            }
            None => {
                cmd.env_remove("ZIGMA_RPC_TOKEN");
            }
        }
    }
}

fn normalize_token(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn read_trimmed_token_file(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| normalize_token(Some(&raw)))
}

fn resolve_initial_token() -> Option<String> {
    if let Ok(val) = std::env::var("ZIGMA_RPC_TOKEN") {
        if let Some(tok) = normalize_token(Some(&val)) {
            return Some(tok);
        }
    }

    // Match zigma-cli / coordinator precedence:
    // 1. Primary user token file: ~/.zigma/rpc_token
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let primary = PathBuf::from(&home).join(".zigma/rpc_token");
        if let Some(tok) = read_trimmed_token_file(&primary) {
            return Some(tok);
        }
        // 2. User configuration directory: ~/.config/zigma/rpc_token
        let user_token = PathBuf::from(&home).join(".config/zigma/rpc_token");
        if let Some(tok) = read_trimmed_token_file(&user_token) {
            return Some(tok);
        }
    }

    // 3. Workspace metadata directory: .zigma/rpc_token or .zigma/token
    for candidate in [".zigma/rpc_token", ".zigma/token"] {
        if let Some(tok) = read_trimmed_token_file(Path::new(candidate)) {
            return Some(tok);
        }
    }

    // 4. App bundle Resources: <exe>/../Resources/rpc_token
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            let bundle_token = macos_dir.join("../Resources/rpc_token");
            if let Some(tok) = read_trimmed_token_file(&bundle_token) {
                return Some(tok);
            }
        }
    }

    None
}

fn store() -> &'static RpcTokenStore {
    RPC_TOKEN_STORE.get_or_init(|| RpcTokenStore::new(resolve_initial_token()))
}

/// Initializes the process-wide thread-safe RPC token store from read-only env and token files.
/// Call once during startup after workspace CWD resolution.
pub fn init() {
    let _ = store();
}

/// Returns the currently configured RPC bearer token, if non-empty.
pub fn get() -> Option<String> {
    store().get()
}

/// Returns `true` when a non-empty RPC bearer token is configured.
pub fn is_configured() -> bool {
    get().is_some()
}

/// Updates the in-memory RPC token without mutating the process environment.
/// Empty or whitespace-only values clear the token.
pub fn set(token: &str) {
    store().set(token);
}

/// Clears the in-memory RPC token without mutating the process environment.
pub fn clear() {
    store().clear();
}

/// Propagates the current in-memory RPC token to a child process via `ZIGMA_RPC_TOKEN`,
/// or explicitly removes it from the child's environment when unset.
pub fn apply_to_command(cmd: &mut Command) {
    store().apply_to_command(cmd);
}

/// Writes `token` to `path` with owner-only `0o600` permissions on Unix, or removes `path`
/// when `token` is `None` or blank.
pub fn persist_to_file(path: &Path, token: Option<&str>) -> Result<(), String> {
    match normalize_token(token) {
        Some(trimmed) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        format!("Failed creating directory {}: {e}", parent.display())
                    })?;
                }
            }

            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }

            let mut file = opts
                .open(path)
                .map_err(|e| format!("Failed opening {}: {e}", path.display()))?;

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(std::fs::Permissions::from_mode(0o600))
                    .map_err(|e| {
                        format!("Failed setting 0600 permissions on {}: {e}", path.display())
                    })?;
            }

            file.write_all(trimmed.as_bytes())
                .map_err(|e| format!("Failed writing {}: {e}", path.display()))?;
            file.flush()
                .map_err(|e| format!("Failed flushing {}: {e}", path.display()))?;
            Ok(())
        }
        None => match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("Failed removing {}: {e}", path.display())),
        },
    }
}

/// Updates the in-memory RPC token store and persists (or removes) `~/.zigma/rpc_token`
/// (when `HOME` is available) and `.zigma/rpc_token` with `0o600` permissions on Unix.
pub fn save_workspace_token(token: Option<&str>) -> Result<(), String> {
    let normalized = normalize_token(token);
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let primary = PathBuf::from(home).join(".zigma/rpc_token");
        persist_to_file(&primary, normalized.as_deref())?;
    }
    persist_to_file(Path::new(".zigma/rpc_token"), normalized.as_deref())?;
    match normalized {
        Some(tok) => set(&tok),
        None => clear(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_store_set_get_clear_and_trim() {
        let s = RpcTokenStore::new(None);
        assert_eq!(s.get(), None);

        s.set("  super-secret-token  \n");
        assert_eq!(s.get().as_deref(), Some("super-secret-token"));

        s.set("   ");
        assert_eq!(s.get(), None);

        s.set("another-token");
        assert_eq!(s.get().as_deref(), Some("another-token"));
        s.clear();
        assert_eq!(s.get(), None);
    }

    #[cfg(unix)]
    #[test]
    fn persist_to_file_enforces_0600_on_new_and_existing_files() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "zigma-ui-rpc-token-test-{}-{}",
            std::process::id(),
            zigma_core::db::now_ms()
        ));
        let token_path = dir.join(".zigma/rpc_token");

        // 1. Newly created file has 0o600 permissions and trimmed content.
        persist_to_file(&token_path, Some("  secret-123 \n")).expect("persist new token");
        let mode = std::fs::metadata(&token_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "new rpc_token file must be mode 0600");
        assert_eq!(
            std::fs::read_to_string(&token_path).expect("read token"),
            "secret-123"
        );

        // 2. Existing world-readable (0o644) file is tightened back to 0o600 on overwrite.
        std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o644))
            .expect("loosen perms for test");
        persist_to_file(&token_path, Some("rotated-secret")).expect("overwrite token");
        let tightened_mode = std::fs::metadata(&token_path)
            .expect("metadata after overwrite")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            tightened_mode, 0o600,
            "existing rpc_token file must be tightened to mode 0600"
        );
        assert_eq!(
            std::fs::read_to_string(&token_path).expect("read rotated token"),
            "rotated-secret"
        );

        // 3. Clearing removes the token file and is idempotent when already absent.
        persist_to_file(&token_path, None).expect("remove token file");
        assert!(!token_path.exists());
        persist_to_file(&token_path, Some("   ")).expect("clearing missing file succeeds");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn apply_to_command_passes_and_clears_child_env_without_mutating_parent() {
        let s = RpcTokenStore::new(Some("child-only-token".into()));
        let mut cmd = Command::new("/usr/bin/env");
        s.apply_to_command(&mut cmd);
        let out = cmd.output().expect("run env");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.lines()
                .any(|l| l == "ZIGMA_RPC_TOKEN=child-only-token"),
            "expected child env to contain ZIGMA_RPC_TOKEN"
        );

        s.clear();
        let mut cmd2 = Command::new("/usr/bin/env");
        s.apply_to_command(&mut cmd2);
        let out2 = cmd2.output().expect("run env after clear");
        let text2 = String::from_utf8_lossy(&out2.stdout);
        assert!(
            !text2.lines().any(|l| l.starts_with("ZIGMA_RPC_TOKEN=")),
            "expected cleared token to be removed from child env"
        );
    }
}
