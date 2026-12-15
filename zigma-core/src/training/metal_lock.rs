//! Process-level advisory lock preventing concurrent macOS Metal compute graphs
//! (e.g. VLM sampling, WGSL inference, or release LTO bundling) while Metal
//! training is active on 16 GiB unified memory.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_METAL_LOCK_PATH: &str = ".zigma/metal_training.lock";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MetalLockInfo {
    pub pid: u32,
    pub run_label: String,
    pub started_unix_secs: u64,
}

/// RAII guard holding `.zigma/metal_training.lock` for the lifetime of a Metal training run.
pub struct MetalTrainingGuard {
    path: PathBuf,
    pid: u32,
}

impl MetalTrainingGuard {
    pub fn acquire(run_label: impl Into<String>) -> std::io::Result<Self> {
        Self::acquire_at(Path::new(DEFAULT_METAL_LOCK_PATH), run_label)
    }

    pub fn acquire_at(path: &Path, run_label: impl Into<String>) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let pid = std::process::id();
        let started_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let info = MetalLockInfo {
            pid,
            run_label: run_label.into(),
            started_unix_secs,
        };
        let body = serde_json::to_string_pretty(&info)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        std::fs::write(path, body)?;
        Ok(Self {
            path: path.to_path_buf(),
            pid,
        })
    }
}

impl Drop for MetalTrainingGuard {
    fn drop(&mut self) {
        if let Ok(raw) = std::fs::read_to_string(&self.path) {
            if let Ok(info) = serde_json::from_str::<MetalLockInfo>(&raw) {
                if info.pid == self.pid {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }
}

/// Returns the active external Metal training lock holder, if any.
/// Automatically removes stale lock files whose PID is no longer alive.
pub fn active_metal_training_owner() -> Option<MetalLockInfo> {
    active_metal_training_owner_at(Path::new(DEFAULT_METAL_LOCK_PATH))
}

pub fn active_metal_training_owner_at(path: &Path) -> Option<MetalLockInfo> {
    let raw = std::fs::read_to_string(path).ok()?;
    let info: MetalLockInfo = serde_json::from_str(&raw).ok()?;
    if info.pid == std::process::id() {
        return None;
    }
    if is_pid_alive(info.pid) {
        Some(info)
    } else {
        let _ = std::fs::remove_file(path);
        None
    }
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // `kill(pid, 0)` checks process existence without delivering a signal.
    // EPERM still indicates the process exists (owned by another user).
    let res = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if res == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
}

#[cfg(not(unix))]
fn is_pid_alive(_pid: u32) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_creates_and_cleans_up_lock() {
        let path = std::env::temp_dir().join(format!(
            "zigma_metal_lock_test_{}.lock",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        {
            let _guard = MetalTrainingGuard::acquire_at(&path, "unit-test").expect("acquire");
            assert!(path.is_file());
            // Same PID does not block itself.
            assert!(active_metal_training_owner_at(&path).is_none());
        }
        assert!(!path.exists());
    }

    #[test]
    fn stale_pid_lock_is_auto_cleaned() {
        let path = std::env::temp_dir().join(format!(
            "zigma_metal_lock_stale_{}.lock",
            std::process::id()
        ));
        let stale = MetalLockInfo {
            pid: 999_999,
            run_label: "stale-run".into(),
            started_unix_secs: 1,
        };
        std::fs::write(&path, serde_json::to_string(&stale).unwrap()).unwrap();
        assert!(active_metal_training_owner_at(&path).is_none());
        assert!(!path.exists());
    }
}
