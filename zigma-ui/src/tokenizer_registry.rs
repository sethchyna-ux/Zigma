//! Persistent labeled Tokenizer Registry for Zigma Studio.
//!
//! Organizes local `tokenizer.json` / `vocab.json` artifacts with human-readable
//! labels, domain tags (`general`, `vision`, `video`, `code`, `custom`), notes,
//! auto-inspected `vocab_size`, and short SHA-256 fingerprints so users never
//! pick the wrong tokenizer or mismatch `vocab_size` across Training, Datasets,
//! and Inference.

use crate::state::UiState;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use zigma_core::training::{ModularTokenizer, Tokenizer, TokenizerConfig, TokenizerKind};

pub const TOKENIZER_REGISTRY_PATH: &str = ".zigma/tokenizers.json";
pub const TOKENIZER_DOMAINS: [&str; 5] = ["general", "vision", "video", "code", "custom"];

/// Built-in tokenizer-free modes (no artifact on disk). These are surfaced in the
/// Tokenizer Studio so users can see the opt-in `--tokenizer byte-patch` path.
pub const BUILTIN_TOKENIZER_MODES: [&str; 2] = ["byte", "byte-patch"];
/// Entry kind used for the tokenizer-free byte-patch codec (`--tokenizer byte-patch`).
pub const BYTE_PATCH_ENTRY_KIND: &str = "byte-patch";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerEntry {
    pub path: String,
    pub label: String,
    #[serde(default = "default_domain")]
    pub domain: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub sha256_short: Option<String>,
    #[serde(default)]
    pub pinned: bool,
}

fn default_domain() -> String {
    "general".to_string()
}

impl TokenizerEntry {
    /// Formatted display string used in one-click dropdown pickers across Studio.
    pub fn picker_display(&self) -> String {
        let star = if self.pinned { "★ " } else { "" };
        let vocab = self
            .vocab_size
            .map(|v| format!("vocab={v}"))
            .unwrap_or_else(|| "vocab=?".into());
        format!("{star}{} [{vocab} · {}]", self.label, self.domain)
    }

    pub fn exists_on_disk(&self) -> bool {
        Path::new(&self.path).is_file()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenizerRegistry {
    #[serde(default)]
    pub entries: Vec<TokenizerEntry>,
}

impl TokenizerRegistry {
    pub fn load_from_path(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str::<Self>(&raw).unwrap_or_default()
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed serializing tokenizer registry: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, body).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("Failed replacing {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn load_default_and_scan() -> Self {
        let mut reg = Self::load_from_path(Path::new(TOKENIZER_REGISTRY_PATH));
        let changed = reg.scan_workspace(&[
            PathBuf::from(".zigma/tokenizers"),
            PathBuf::from("models"),
            PathBuf::from("data"),
            PathBuf::from("checkpoints"),
        ]);
        if changed {
            let _ = reg.save_to_path(Path::new(TOKENIZER_REGISTRY_PATH));
        }
        reg
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(Path::new(TOKENIZER_REGISTRY_PATH))
    }

    /// Scans `roots` (up to depth 3) for `*tokenizer*.json` and `vocab.json`,
    /// adding any newly discovered files without overwriting user-edited labels.
    pub fn scan_workspace(&mut self, roots: &[PathBuf]) -> bool {
        let mut discovered = Vec::new();
        for root in roots {
            if root.is_dir() {
                collect_tokenizer_files(root, 0, 3, &mut discovered);
            }
        }
        discovered.sort();
        discovered.dedup();

        let mut known_paths: HashSet<String> = self
            .entries
            .iter()
            .map(|e| normalize_display_path(Path::new(&e.path)))
            .collect();

        let mut changed = false;
        // Refresh missing metadata on existing entries.
        for entry in &mut self.entries {
            let p = Path::new(&entry.path);
            if p.is_file() && (entry.vocab_size.is_none() || entry.sha256_short.is_none()) {
                let inspected = inspect_tokenizer_artifact(p);
                if entry.vocab_size.is_none() {
                    entry.vocab_size = inspected.vocab_size;
                    changed = true;
                }
                if entry.sha256_short.is_none() {
                    entry.sha256_short = inspected.sha256_short;
                    changed = true;
                }
                if entry.kind.is_empty() && !inspected.kind.is_empty() {
                    entry.kind = inspected.kind;
                    changed = true;
                }
            }
        }

        for path in discovered {
            let norm = normalize_display_path(&path);
            if known_paths.insert(norm) {
                self.entries.push(inspect_tokenizer_artifact(&path));
                changed = true;
            }
        }

        if changed {
            self.sort_entries();
        }
        changed
    }

    pub fn upsert(&mut self, mut entry: TokenizerEntry) {
        let norm = normalize_display_path(Path::new(&entry.path));
        entry.path = norm.clone();
        if entry.vocab_size.is_none() || entry.sha256_short.is_none() {
            let inspected = inspect_tokenizer_artifact(Path::new(&entry.path));
            if entry.vocab_size.is_none() {
                entry.vocab_size = inspected.vocab_size;
            }
            if entry.sha256_short.is_none() {
                entry.sha256_short = inspected.sha256_short;
            }
            if entry.kind.is_empty() {
                entry.kind = inspected.kind;
            }
        }
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| normalize_display_path(Path::new(&e.path)) == norm)
        {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
        self.sort_entries();
    }

    pub fn remove_by_path(&mut self, path: &str) -> bool {
        let norm = normalize_display_path(Path::new(path));
        let before = self.entries.len();
        self.entries
            .retain(|e| normalize_display_path(Path::new(&e.path)) != norm);
        self.entries.len() != before
    }

    pub fn sort_entries(&mut self) {
        self.entries.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| {
                    a.label
                        .to_ascii_lowercase()
                        .cmp(&b.label.to_ascii_lowercase())
                })
                .then_with(|| a.path.cmp(&b.path))
        });
    }
}

fn collect_tokenizer_files(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth {
        return;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let skip = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == ".git" || n == "target" || n == "node_modules");
            if !skip {
                collect_tokenizer_files(&path, depth + 1, max_depth, out);
            }
        } else if path.is_file() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let is_tok_json = name != "tokenizers.json"
                && (name == "tokenizer.json"
                    || name == "vocab.json"
                    || (name.ends_with(".json") && name.contains("tokenizer")));
            if is_tok_json {
                out.push(path);
            }
        }
    }
}

pub fn normalize_display_path(path: &Path) -> String {
    let s = path.display().to_string();
    s.strip_prefix("./").unwrap_or(&s).to_string()
}

pub fn slugify_label(label: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in label.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('_');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('_');
    if trimmed.is_empty() {
        "custom_tokenizer".to_string()
    } else {
        trimmed.to_string()
    }
}

fn infer_default_label_and_domain(path: &Path, vocab_size: Option<usize>) -> (String, String) {
    let norm = normalize_display_path(path);
    let lower = norm.to_ascii_lowercase();
    let domain = if lower.contains("vision") || lower.contains("vlm") || lower.contains("sdxl") {
        "vision"
    } else if lower.contains("video") {
        "video"
    } else if lower.contains("code") || lower.contains("rust") {
        "code"
    } else {
        "general"
    };

    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tokenizer");
    let parent_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let base = if stem.eq_ignore_ascii_case("tokenizer") || stem.eq_ignore_ascii_case("vocab") {
        if parent_name.is_empty() || parent_name == "." {
            "Workspace Tokenizer".to_string()
        } else {
            format!("{parent_name} tokenizer")
        }
    } else {
        stem.replace('_', " ")
    };
    let label = match vocab_size {
        Some(v) => format!("{base} ({v})"),
        None => base,
    };
    (label, domain.to_string())
}

fn sha256_short_file(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    Some(
        digest
            .iter()
            .take(6)
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
    )
}

/// Inspects a tokenizer JSON file on disk and returns a populated `TokenizerEntry`.
pub fn inspect_tokenizer_artifact(path: &Path) -> TokenizerEntry {
    let norm = normalize_display_path(path);
    let config = TokenizerConfig::new(TokenizerKind::Auto, Some(path.to_path_buf()));
    let (vocab_size, kind) = match ModularTokenizer::load(config) {
        Ok(tok) => (Some(tok.vocab_size()), tok.kind().to_string()),
        Err(_) => (None, "unknown".to_string()),
    };
    let sha256_short = sha256_short_file(path);
    let (label, domain) = infer_default_label_and_domain(path, vocab_size);
    TokenizerEntry {
        path: norm,
        label,
        domain,
        notes: String::new(),
        vocab_size,
        kind,
        sha256_short,
        pinned: false,
    }
}

/// Applies a labeled tokenizer to Training Studio and auto-syncs `vocab_size` + `tokenizer = "auto"`.
pub fn apply_entry_to_training(state: &mut UiState, entry: &TokenizerEntry) {
    if entry.kind == BYTE_PATCH_ENTRY_KIND {
        // Tokenizer-free byte-patch codec: there is no artifact path to apply.
        state.training.tokenizer = BYTE_PATCH_ENTRY_KIND.into();
        state.last_error = None;
        return;
    }
    state.training.tokenizer_path = entry.path.clone();
    state.training.tokenizer = "auto".into();
    if let Some(vocab) = entry.vocab_size {
        state.training.vocab_size = vocab.to_string();
    } else if let Ok(tok) = ModularTokenizer::load(TokenizerConfig::new(
        TokenizerKind::Auto,
        Some(PathBuf::from(&entry.path)),
    )) {
        state.training.vocab_size = tok.vocab_size().to_string();
    }
    state.last_error = None;
}

/// Applies a labeled tokenizer to Inference / WGSL Lab.
pub fn apply_entry_to_inference(state: &mut UiState, entry: &TokenizerEntry) {
    state.inference_tokenizer_path = entry.path.clone();
}

/// Applies a labeled tokenizer to Datasets & Corpus views.
pub fn apply_entry_to_datasets(state: &mut UiState, entry: &TokenizerEntry) {
    state.dataset_tokenizer_path = entry.path.clone();
    state.dataset_import_tokenizer_path = entry.path.clone();
    if let Some(vocab) = entry.vocab_size {
        state.dataset_target_vocab_size = vocab.to_string();
    }
}

/// Applies a labeled tokenizer across Training, Inference, and Datasets simultaneously.
pub fn apply_entry_to_all(state: &mut UiState, entry: &TokenizerEntry) {
    apply_entry_to_training(state, entry);
    apply_entry_to_inference(state, entry);
    apply_entry_to_datasets(state, entry);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_patch_entry_kind_applies_tokenizer_byte_patch_without_path() {
        let mut ui_state = UiState::default();
        let entry = TokenizerEntry {
            path: String::new(),
            label: "Byte-Patch (raw UTF-8)".into(),
            domain: "general".into(),
            notes: String::new(),
            vocab_size: Some(261),
            kind: BYTE_PATCH_ENTRY_KIND.into(),
            sha256_short: None,
            pinned: false,
        };
        apply_entry_to_training(&mut ui_state, &entry);
        assert_eq!(ui_state.training.tokenizer, "byte-patch");
        assert!(ui_state.training.tokenizer_path.trim().is_empty());
    }

    #[test]
    fn slugify_and_registry_roundtrip_preserves_custom_labels() {
        assert_eq!(
            slugify_label("Capybara Assistant 8k!"),
            "capybara_assistant_8k"
        );
        assert_eq!(slugify_label("   "), "custom_tokenizer");

        let dir = std::env::temp_dir().join(format!("zigma_tok_reg_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let reg_path = dir.join("tokenizers.json");
        let fake_tok = dir.join("tokenizer.json");
        std::fs::write(&fake_tok, "{}").unwrap();

        let mut reg = TokenizerRegistry::default();
        reg.upsert(TokenizerEntry {
            path: fake_tok.display().to_string(),
            label: "My Custom Label".into(),
            domain: "vision".into(),
            notes: "VLM 8k".into(),
            vocab_size: Some(8192),
            kind: "bpe".into(),
            sha256_short: Some("abcdef012345".into()),
            pinned: true,
        });
        reg.save_to_path(&reg_path).unwrap();

        let mut reloaded = TokenizerRegistry::load_from_path(&reg_path);
        reloaded.scan_workspace(std::slice::from_ref(&dir));
        assert_eq!(reloaded.entries.len(), 1);
        assert_eq!(reloaded.entries[0].label, "My Custom Label");
        assert_eq!(reloaded.entries[0].domain, "vision");
        assert!(reloaded.entries[0].pinned);

        let mut ui_state = UiState::default();
        apply_entry_to_all(&mut ui_state, &reloaded.entries[0]);
        assert_eq!(ui_state.training.tokenizer_path, reloaded.entries[0].path);
        assert_eq!(ui_state.training.tokenizer, "auto");
        assert_eq!(ui_state.training.vocab_size, "8192");
        assert_eq!(ui_state.inference_tokenizer_path, reloaded.entries[0].path);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
