use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) fn normalize_sha256_digest(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "Invalid expected SHA-256 '{trimmed}': expected 64 hex digits (optional 'sha256:' prefix)"
        ));
    }
    Ok(format!("sha256:{}", hex_part.to_ascii_lowercase()))
}

pub(super) fn fingerprint(path: &Path) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

pub(super) fn workspace_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["../..", "../../..", "../../../.."] {
                let ws = dir.join(rel);
                if ws.join("Cargo.toml").is_file() {
                    if let Ok(canon) = std::fs::canonicalize(&ws) {
                        return canon;
                    }
                }
            }
        }
    }
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        let p = PathBuf::from(ws);
        if p.join("Cargo.toml").is_file() {
            return p;
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home).join("Zigma");
        if p.join("Cargo.toml").is_file() {
            return p;
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub(super) fn resolve_workspace_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace_root().join(path)
    }
}

pub(super) fn cli_path() -> PathBuf {
    if let Some(explicit) = std::env::var_os("ZIGMA_CLI_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("zigma-cli");
            if candidate.is_file() {
                candidates.push(candidate);
            }
            for rel in [
                "../../../target/release/zigma-cli",
                "../../../target/debug/zigma-cli",
                "../../../../target/release/zigma-cli",
                "../../../../target/debug/zigma-cli",
            ] {
                let bundle_rel = dir.join(rel);
                if bundle_rel.is_file() {
                    candidates.push(bundle_rel);
                }
            }
        }
    }
    for base in [
        std::env::var_os("ZIGMA_WORKSPACE_DIR").map(PathBuf::from),
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Zigma")),
    ]
    .into_iter()
    .flatten()
    {
        let rel = base.join("target/release/zigma-cli");
        if rel.is_file() {
            candidates.push(rel);
        }
        let deb = base.join("target/debug/zigma-cli");
        if deb.is_file() {
            candidates.push(deb);
        }
    }
    let release = PathBuf::from("target/release/zigma-cli");
    if release.is_file() {
        candidates.push(release);
    }
    let debug = PathBuf::from("target/debug/zigma-cli");
    if debug.is_file() {
        candidates.push(debug);
    }
    // Prefer the most recently built binary so workspace rebuilds are used even when launched from Zigma.app
    if let Some(newest) = candidates.into_iter().max_by_key(|p| {
        std::fs::metadata(p)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    }) {
        return newest;
    }
    if let Some(home) = std::env::var_os("HOME") {
        let cargo_bin = PathBuf::from(home).join(".cargo/bin/zigma-cli");
        if cargo_bin.is_file() {
            return cargo_bin;
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("zigma-cli");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    let release = PathBuf::from("target/release/zigma-cli");
    if release.is_file() {
        return release;
    }
    PathBuf::from("target/debug/zigma-cli")
}

pub(super) fn file_stamp(path: &Path) -> (u64, u128) {
    let target = if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("checkpoint.json")
    };
    let Ok(meta) = std::fs::metadata(target) else {
        return (0, 0);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (meta.len(), mtime)
}
