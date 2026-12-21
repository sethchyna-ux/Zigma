//! Dataset hygiene and train/eval contamination telemetry hooks.
//!
//! These are coordinator-side pre-packing diagnostics: exact-document dedup,
//! PII/secret scan counters (reusing the governance privacy/secret guardrails), and
//! train/eval n-gram overlap checks. Reports are serializable so they can be stored
//! in run manifests before packing starts; nothing is redacted or dropped implicitly.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::security::guardrail::SecretGuardrail;
use crate::security::privacy::PrivacyFilter;

pub const DEFAULT_CONTAMINATION_NGRAM: usize = 8;

/// Serializable hygiene audit result for run manifests/telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HygieneReport {
    pub docs_scanned: usize,
    pub bytes_scanned: u64,
    /// Docs skipped because their normalized content already appeared earlier.
    pub duplicate_documents: usize,
    /// Repeated tokens (or words) removed from those duplicate docs.
    pub duplicate_units: u64,
    pub pii_detections: usize,
    pub secret_detections: usize,
    pub eval_docs_checked: usize,
    /// Eval docs sharing at least one n-gram with the training corpus.
    pub eval_overlap_documents: usize,
    pub eval_overlap_ngrams: usize,
    /// Fraction of eval docs overlapping training data.
    pub train_eval_overlap_ratio: f64,
    pub ngram_size: usize,
    /// True when duplicates, PII/secrets, or eval contamination were observed.
    pub flagged: bool,
}

impl Default for HygieneReport {
    fn default() -> Self {
        Self {
            docs_scanned: 0,
            bytes_scanned: 0,
            duplicate_documents: 0,
            duplicate_units: 0,
            pii_detections: 0,
            secret_detections: 0,
            eval_docs_checked: 0,
            eval_overlap_documents: 0,
            eval_overlap_ngrams: 0,
            train_eval_overlap_ratio: 0.0,
            ngram_size: DEFAULT_CONTAMINATION_NGRAM,
            flagged: false,
        }
    }
}

impl HygieneReport {
    pub fn is_clean(&self) -> bool {
        !self.flagged
    }

    pub fn summary(&self) -> String {
        format!(
            "hygiene docs={} bytes={} dup_docs={} dup_units={} pii={} secrets={} eval_docs={} eval_overlap={} ({:.1}%) flagged={}",
            self.docs_scanned,
            self.bytes_scanned,
            self.duplicate_documents,
            self.duplicate_units,
            self.pii_detections,
            self.secret_detections,
            self.eval_docs_checked,
            self.eval_overlap_documents,
            self.train_eval_overlap_ratio * 100.0,
            self.flagged
        )
    }
}

/// Audits tokenized/byte sample sequences before packing.
///
/// `train` and `eval` are per-document token slices. Dedup is exact on token
/// equality; contamination uses sliding `ngram_size` windows.
pub fn audit_token_documents(
    train: &[Vec<u32>],
    eval: &[Vec<u32>],
    ngram_size: usize,
) -> HygieneReport {
    let ngram_size = ngram_size.max(1);
    let guardrail = SecretGuardrail::new();
    let privacy = PrivacyFilter::default();

    let mut report = HygieneReport {
        ngram_size,
        ..Default::default()
    };

    let mut seen_docs: HashSet<Vec<u32>> = HashSet::new();
    let mut train_ngrams: HashSet<Vec<u32>> = HashSet::new();

    for doc in train {
        report.docs_scanned += 1;
        report.bytes_scanned = report.bytes_scanned.saturating_add(doc.len() as u64);
        if !seen_docs.insert(doc.clone()) {
            report.duplicate_documents += 1;
            report.duplicate_units = report.duplicate_units.saturating_add(doc.len() as u64);
        }
        if doc.len() >= ngram_size {
            for window in doc.windows(ngram_size) {
                train_ngrams.insert(window.to_vec());
            }
        }

        // Byte payloads are the token ids in 0..=255 for byte-level corpora; for
        // wider vocabularies scan the lossy decoded token ids as text bytes.
        let ascii: Vec<u8> = doc.iter().map(|&t| (t & 0xFF) as u8).collect();
        let text = String::from_utf8_lossy(&ascii);
        let secrets = guardrail.detect_secrets(&text);
        report.secret_detections += secrets.len();
        let pii = privacy.scan(&text);
        report.pii_detections += pii.len();
    }

    let mut overlapping_eval_docs = 0usize;
    let mut overlapping_eval_ngrams: HashSet<Vec<u32>> = HashSet::new();
    for doc in eval {
        report.eval_docs_checked += 1;
        let mut doc_overlaps = false;
        if doc.len() >= ngram_size {
            for window in doc.windows(ngram_size) {
                if train_ngrams.contains(window) {
                    doc_overlaps = true;
                    overlapping_eval_ngrams.insert(window.to_vec());
                }
            }
        } else if seen_docs.contains(doc) {
            doc_overlaps = true;
        }
        if doc_overlaps {
            overlapping_eval_docs += 1;
        }
    }
    report.eval_overlap_documents = overlapping_eval_docs;
    report.eval_overlap_ngrams = overlapping_eval_ngrams.len();
    report.train_eval_overlap_ratio = if report.eval_docs_checked > 0 {
        overlapping_eval_docs as f64 / report.eval_docs_checked as f64
    } else {
        0.0
    };
    report.flagged = report.duplicate_documents > 0
        || report.pii_detections > 0
        || report.secret_detections > 0
        || report.eval_overlap_documents > 0;
    report
}

/// Audits raw text documents before tokenization/packing.
pub fn audit_text_documents(
    train: &[String],
    eval: &[String],
    ngram_size: usize,
) -> HygieneReport {
    let ngram_size = ngram_size.max(1);
    let guardrail = SecretGuardrail::new();
    let privacy = PrivacyFilter::default();
    let mut report = HygieneReport {
        ngram_size,
        ..Default::default()
    };

    let mut seen_docs: HashSet<String> = HashSet::new();
    let mut train_ngrams: HashSet<String> = HashSet::new();

    for doc in train {
        let normalized = doc.trim().to_string();
        report.docs_scanned += 1;
        report.bytes_scanned = report.bytes_scanned.saturating_add(doc.len() as u64);
        if !seen_docs.insert(normalized.clone()) {
            report.duplicate_documents += 1;
            report.duplicate_units = report.duplicate_units.saturating_add(doc.len() as u64);
        }
        let words: Vec<&str> = doc.split_whitespace().collect();
        if words.len() >= ngram_size {
            for window in words.windows(ngram_size) {
                train_ngrams.insert(window.join(" "));
            }
        }
        report.secret_detections += guardrail.detect_secrets(doc).len();
        report.pii_detections += privacy.scan(doc).len();
    }

    let mut overlapping_eval_docs = 0usize;
    let mut overlapping_eval_ngrams: HashSet<String> = HashSet::new();
    for doc in eval {
        report.eval_docs_checked += 1;
        let normalized = doc.trim().to_string();
        let mut doc_overlaps = seen_docs.contains(&normalized);
        let words: Vec<&str> = doc.split_whitespace().collect();
        if words.len() >= ngram_size {
            for window in words.windows(ngram_size) {
                let key = window.join(" ");
                if train_ngrams.contains(&key) {
                    doc_overlaps = true;
                    overlapping_eval_ngrams.insert(key);
                }
            }
        }
        if doc_overlaps {
            overlapping_eval_docs += 1;
        }
    }
    report.eval_overlap_documents = overlapping_eval_docs;
    report.eval_overlap_ngrams = overlapping_eval_ngrams.len();
    report.train_eval_overlap_ratio = if report.eval_docs_checked > 0 {
        overlapping_eval_docs as f64 / report.eval_docs_checked as f64
    } else {
        0.0
    };
    report.flagged = report.duplicate_documents > 0
        || report.pii_detections > 0
        || report.secret_detections > 0
        || report.eval_overlap_documents > 0;
    report
}

/// Audits two text files (line-delimited documents) for hygiene/contamination.
pub fn audit_text_files(
    train_path: &std::path::Path,
    eval_path: Option<&std::path::Path>,
    ngram_size: usize,
) -> Result<HygieneReport, String> {
    let train_raw = std::fs::read_to_string(train_path)
        .map_err(|e| format!("read hygiene train corpus {}: {e}", train_path.display()))?;
    let train: Vec<String> = train_raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .collect();
    let eval: Vec<String> = match eval_path {
        Some(path) => {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("read hygiene eval corpus {}: {e}", path.display()))?;
            raw.lines()
                .filter(|line| !line.trim().is_empty())
                .map(str::to_owned)
                .collect()
        }
        None => Vec::new(),
    };
    Ok(audit_text_documents(&train, &eval, ngram_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hygiene_detects_duplicates_pii_secrets_and_eval_overlap() {
        let fake_secret = concat!("gh", "p_123456789012345678901234567890123456");
        let train = vec![
            "alpha beta gamma delta epsilon zeta eta theta".to_string(),
            "alpha beta gamma delta epsilon zeta eta theta".to_string(),
            format!("contact user@example.com token {fake_secret}"),
        ];
        let eval = vec!["alpha beta gamma delta epsilon zeta eta theta".to_string()];
        let report = audit_text_documents(&train, &eval, 4);
        assert_eq!(report.docs_scanned, 3);
        assert_eq!(report.duplicate_documents, 1);
        assert!(report.pii_detections >= 1);
        assert!(report.secret_detections >= 1);
        assert_eq!(report.eval_docs_checked, 1);
        assert_eq!(report.eval_overlap_documents, 1);
        assert!(report.train_eval_overlap_ratio > 0.99);
        assert!(report.flagged);
        assert!(report.summary().contains("dup_docs=1"));
    }

    #[test]
    fn clean_text_report_round_trips_and_flags_false() {
        let train = vec!["one two three four five".to_string()];
        let report = audit_text_documents(&train, &[], 4);
        assert!(report.is_clean());
        assert_eq!(report.duplicate_documents, 0);
        let json = serde_json::to_string(&report).expect("serialize");
        let parsed: HygieneReport = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed, report);
    }

    #[test]
    fn token_document_audit_counts_duplicates_and_overlap() {
        let doc = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        let train = vec![doc.clone(), doc.clone()];
        let eval = vec![doc.clone()];
        let report = audit_token_documents(&train, &eval, 4);
        assert_eq!(report.duplicate_documents, 1);
        assert_eq!(report.eval_overlap_documents, 1);
        assert!(report.eval_overlap_ngrams >= 1);
    }
}
