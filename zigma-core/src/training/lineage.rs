//! Optional build/run provenance for checkpoints and run manifests.
//!
//! Build metadata is captured at compile time with `option_env!`; no runtime
//! `git` subprocess is ever spawned. Callers may pass an explicit override
//! (for example `--git-sha`) when the binary was built without embedded metadata.

use serde::{Deserialize, Serialize};

/// Immutable build/git provenance attached to runs and checkpoints when available.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BuildLineage {
    /// Git commit revision, without the build-script `-dirty` suffix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    /// Whether the compiled source tree was dirty when captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_profile: Option<String>,
}

impl BuildLineage {
    /// True when this lineage carries no provenance at all.
    pub fn is_empty(&self) -> bool {
        self.git_sha.is_none()
            && self.git_dirty.is_none()
            && self.build_date.is_none()
            && self.build_profile.is_none()
    }

    /// Returns a diagnostic description when both lineages carry conflicting
    /// provenance for the same field. Missing requested fields ("unknown") never
    /// conflict; they simply preserve the saved metadata.
    pub fn conflict_with(&self, requested: &Self) -> Option<String> {
        if let (Some(saved), Some(req)) = (&self.git_sha, &requested.git_sha) {
            if saved != req {
                return Some(format!("git_sha saved='{saved}', requested='{req}'"));
            }
        }
        if let (Some(saved), Some(req)) = (self.git_dirty, requested.git_dirty) {
            if saved != req {
                return Some(format!(
                    "git_dirty saved={saved}, requested={req} (same commit built dirty vs clean)"
                ));
            }
        }
        if let (Some(saved), Some(req)) = (&self.build_profile, &requested.build_profile) {
            if saved != req {
                return Some(format!(
                    "build_profile saved='{saved}', requested='{req}'"
                ));
            }
        }
        None
    }

    /// Compact provenance summary for manifests.
    pub fn summary(&self) -> String {
        let sha = self.git_sha.as_deref().unwrap_or("unknown");
        let dirty = match self.git_dirty {
            Some(true) => "-dirty",
            _ => "",
        };
        match &self.build_profile {
            Some(profile) => format!("{sha}{dirty} ({profile})"),
            None => format!("{sha}{dirty}"),
        }
    }
}

/// Provenance kind distinguishing single-step checkpoints from averaged artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArtifactKind {
    #[default]
    SingleStep,
    ModelSoup,
}

/// One cooldown checkpoint participating in a model soup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SoupSource {
    pub path: String,
    pub step: usize,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_hash: Option<String>,
}

impl Default for SoupSource {
    fn default() -> Self {
        Self {
            path: String::new(),
            step: 0,
            weight: 1.0,
            checkpoint_sha256: None,
            mixture_hash: None,
        }
    }
}

/// Explicit lineage recorded on averaged/model-soup checkpoint artifacts so they
/// cannot be confused with ordinary single-step checkpoints.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactLineage {
    pub kind: ArtifactKind,
    /// Source checkpoints in deterministic averaging order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SoupSource>,
    /// Normalized weights corresponding to `sources` (sum to 1.0).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normalized_weights: Vec<f64>,
    /// Hash over sorted source steps/checkpoint hashes/weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_hash: Option<String>,
    /// Cooldown branch id shared by the averaged cooldown runs, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_branch: Option<String>,
}

impl ArtifactLineage {
    pub fn single_step() -> Self {
        Self::default()
    }

    pub fn model_soup(
        sources: Vec<SoupSource>,
        normalized_weights: Vec<f64>,
        mixture_hash: String,
        cooldown_branch: Option<String>,
    ) -> Self {
        Self {
            kind: ArtifactKind::ModelSoup,
            sources,
            normalized_weights,
            mixture_hash: Some(mixture_hash),
            cooldown_branch,
        }
    }

    pub fn is_model_soup(&self) -> bool {
        self.kind == ArtifactKind::ModelSoup
    }

    pub fn is_empty(&self) -> bool {
        !self.is_model_soup() && self.sources.is_empty() && self.mixture_hash.is_none()
    }
}

impl BuildLineage {
    /// Resolves compile-time build metadata, preferring an explicit override SHA.
    /// Returns `None` when no metadata is embedded and no override is provided.
    pub fn resolve(explicit_git_sha: Option<&str>) -> Option<Self> {
        let raw_sha = explicit_git_sha
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                option_env!("ZIGMA_GIT_SHA")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            });
        let (git_sha, git_dirty) = match raw_sha {
            Some(raw) => match raw.strip_suffix("-dirty") {
                Some(clean) if !clean.is_empty() => (Some(clean.to_string()), Some(true)),
                _ if raw == "dev" => (Some(raw), None),
                _ => (Some(raw), Some(false)),
            },
            None => (None, None),
        };
        let build_date = option_env!("ZIGMA_BUILD_DATE")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let build_profile = option_env!("ZIGMA_BUILD_PROFILE")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let lineage = Self {
            git_sha,
            git_dirty,
            build_date,
            build_profile,
        };
        (!lineage.is_empty()).then_some(lineage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_override_parses_dirty_suffix_without_runtime_git() {
        let lineage = BuildLineage::resolve(Some("abc1234-dirty")).expect("override");
        assert_eq!(lineage.git_sha.as_deref(), Some("abc1234"));
        assert_eq!(lineage.git_dirty, Some(true));
        let clean = BuildLineage::resolve(Some("abc1234")).expect("override");
        assert_eq!(clean.git_dirty, Some(false));
        assert!(BuildLineage::resolve(Some("  ")).is_none());
    }

    #[test]
    fn serde_omits_empty_optional_fields() {
        let lineage = BuildLineage {
            git_sha: Some("abc".into()),
            git_dirty: Some(false),
            ..Default::default()
        };
        let json = serde_json::to_string(&lineage).expect("serialize");
        assert!(json.contains("git_sha"));
        assert!(!json.contains("build_date"));
        let parsed: BuildLineage = serde_json::from_str("{}").expect("legacy parse");
        assert!(parsed.is_empty());
    }
}
