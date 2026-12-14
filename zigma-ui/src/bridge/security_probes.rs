use super::checkpoints::decode_hex;
use super::paths::{fingerprint, normalize_sha256_digest};
use super::{TrainingLaunch, UiEvent};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::sync::mpsc;
use zigma_core::db::{SecurityAuditRow, ZirconDb};
use zigma_core::security::privacy::{MaskingStrategy, PrivacyFilter};
use zigma_core::security::tenant::TenantId;
use zigma_core::security::{AuditSigner, SecretGuardrail};
use zigma_core::training::BinaryDatasetMeta;

pub(super) fn handle_scan_secrets(path: std::path::PathBuf, tx: mpsc::Sender<UiEvent>) {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin"))
    {
        let _ = tx.send(UiEvent::Security(format!(
            "{} is a u16 token binary (.bin); SecretGuardrail regex scanning applies to source .txt/.jsonl corpora before tokenization.",
            path.display()
        )));
    } else {
        match std::fs::read_to_string(&path) {
            Ok(text) => scan_secret_text(text, tx),
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("security scan: {error}")));
            }
        }
    }
}

pub(super) struct SecurityAuditEvent<'a> {
    pub(super) tenant: &'a str,
    pub(super) action_type: &'a str,
    pub(super) target_ref: &'a str,
    pub(super) verdict: &'a str,
    pub(super) dp_epsilon: f64,
    pub(super) details_json: &'a str,
}

pub(super) fn encode_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

pub(super) fn parse_audit_key_text(raw: &str) -> Option<Vec<u8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() == 64 {
        if let Ok(decoded) = decode_hex(trimmed) {
            return Some(decoded);
        }
    }
    Some(trimmed.as_bytes().to_vec())
}

pub(super) fn resolve_audit_signing_key(db: &ZirconDb) -> Result<Vec<u8>, String> {
    if let Ok(env_key) = std::env::var("ZIGMA_AUDIT_HMAC_KEY") {
        if !env_key.trim().is_empty() {
            return Ok(env_key.into_bytes());
        }
    }
    let key_path = db
        .path()
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("audit.key");
    if key_path.is_file() {
        let contents = std::fs::read_to_string(&key_path)
            .map_err(|e| format!("read audit key {}: {e}", key_path.display()))?;
        if let Some(parsed) = parse_audit_key_text(&contents) {
            return Ok(parsed);
        }
    }
    if let Some(parent) = key_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create audit key dir {}: {e}", parent.display()))?;
    }
    let key_bytes = AuditSigner::generate_key_bytes();
    let encoded = format!("{}\n", encode_hex(&key_bytes));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(&key_path) {
        Ok(mut file) => {
            use std::io::Write;
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|e| format!("write audit key {}: {e}", key_path.display()))?;
            Ok(key_bytes.to_vec())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let contents = std::fs::read_to_string(&key_path)
                .map_err(|e| format!("read audit key {}: {e}", key_path.display()))?;
            parse_audit_key_text(&contents)
                .ok_or_else(|| format!("audit key {} exists but is empty", key_path.display()))
        }
        Err(err) => Err(format!("create audit key {}: {err}", key_path.display())),
    }
}

pub(super) fn normalize_legacy_tenant(tenant: &str) -> &str {
    let trimmed = tenant.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("zircon-ui") {
        "zigma-ui"
    } else {
        trimmed
    }
}

pub(super) fn normalize_audit_rows(rows: &mut [SecurityAuditRow]) {
    for row in rows {
        if row.tenant.trim().eq_ignore_ascii_case("zircon-ui") {
            row.tenant = "zigma-ui".to_string();
        }
    }
}

pub(super) fn record_security_audit_and_emit(
    tx: &mpsc::Sender<UiEvent>,
    event: SecurityAuditEvent<'_>,
) {
    if let Ok(db) = ZirconDb::open_default() {
        let signing_key = resolve_audit_signing_key(&db).ok();
        let normalized_tenant = normalize_legacy_tenant(event.tenant);
        let _ = db.record_security_audit_signed(
            normalized_tenant,
            event.action_type,
            event.target_ref,
            event.verdict,
            event.dp_epsilon,
            signing_key.as_deref(),
            event.details_json,
        );
        if let Ok(mut rows) = db.recent_security_audits(30) {
            normalize_audit_rows(&mut rows);
            let _ = tx.send(UiEvent::SecurityAudits(rows));
        }
    }
}

pub(super) fn verify_security_audit_ledger(tx: mpsc::Sender<UiEvent>) {
    let outcome = (|| -> Result<String, String> {
        let db = ZirconDb::open_default().map_err(|e| format!("open audit db: {e}"))?;
        let key = resolve_audit_signing_key(&db)?;
        let report = db
            .verify_security_audit_chain(Some(&key))
            .map_err(|e| format!("verify audit chain: {e}"))?;
        if !report.tampered_row_ids.is_empty() {
            return Err(format!(
                "Audit ledger TAMPERING detected on {} row(s): {:?} (verified hash={}/{}, hmac={}, unsigned={}, legacy={})",
                report.tampered_row_ids.len(),
                report.tampered_row_ids,
                report.verified_hash_rows,
                report.total_rows,
                report.verified_hmac_rows,
                report.unsigned_rows,
                report.legacy_unchained_rows
            ));
        }
        Ok(format!(
            "Audit ledger verification PASSED: total_rows={} verified_hash={} verified_hmac={} unsigned={} legacy_unchained={}",
            report.total_rows,
            report.verified_hash_rows,
            report.verified_hmac_rows,
            report.unsigned_rows,
            report.legacy_unchained_rows
        ))
    })();
    match outcome {
        Ok(summary) => {
            let _ = tx.send(UiEvent::Security(summary));
        }
        Err(err) => {
            let _ = tx.send(UiEvent::Error(err));
        }
    }
}

pub(super) fn run_preflight_security_gate(
    launch: &TrainingLaunch,
    tx: &mpsc::Sender<UiEvent>,
) -> Result<Option<String>, String> {
    let Some(data_path) = launch.data.as_ref() else {
        let _ = tx.send(UiEvent::Security(
            "Pre-flight gate passed: synthetic token stream selected (no dataset file).".into(),
        ));
        return Ok(None);
    };
    let hash = fingerprint(data_path).map_err(|err| format!("pre-flight fingerprint: {err}"))?;
    let _ = tx.send(UiEvent::Fingerprint {
        path: data_path.to_path_buf(),
        hash: hash.clone(),
    });

    if let Some(ref raw_expected) = launch.expected_data_sha256 {
        let expected_norm = normalize_sha256_digest(raw_expected)?;
        if hash != expected_norm {
            record_security_audit_and_emit(
                tx,
                SecurityAuditEvent {
                    tenant: "zigma-ui",
                    action_type: "preflight_gate",
                    target_ref: &data_path.display().to_string(),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "expected_sha256": expected_norm,
                        "actual_sha256": hash,
                    })
                    .to_string(),
                },
            );
            return Err(format!(
                "Pre-flight gate blocked launch: SHA-256 mismatch for {} (expected {}, got {})",
                data_path.display(),
                expected_norm,
                hash
            ));
        }
    }

    let is_bin = data_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
    if is_bin {
        let meta = std::fs::metadata(data_path)
            .map_err(|err| format!("pre-flight dataset stat: {err}"))?;
        let bytes_len = meta.len();
        if !bytes_len.is_multiple_of(2) {
            return Err(format!(
                "Pre-flight gate blocked launch: binary dataset {} has odd byte count ({bytes_len})",
                data_path.display()
            ));
        }
        let sidecar = BinaryDatasetMeta::load_for(data_path)
            .map_err(|err| format!("pre-flight binary metadata check: {err}"))?;
        if let Some(ref meta_info) = sidecar {
            if meta_info.bin_sha256 != hash {
                record_security_audit_and_emit(
                    tx,
                    SecurityAuditEvent {
                        tenant: "zigma-ui",
                        action_type: "preflight_gate",
                        target_ref: &data_path.display().to_string(),
                        verdict: "VIOLATION",
                        dp_epsilon: 0.0,
                        details_json: &serde_json::json!({
                            "sidecar_sha256": meta_info.bin_sha256,
                            "actual_sha256": hash,
                        })
                        .to_string(),
                    },
                );
                return Err(format!(
                    "Pre-flight gate blocked launch: {} does not match sidecar .bin.meta.json SHA-256",
                    data_path.display()
                ));
            }
        }
        let sidecar_note = sidecar
            .as_ref()
            .map(|m| {
                format!(
                    "Sidecar tokenizer: {} (vocab={}). ",
                    m.tokenizer_id, m.vocab_size
                )
            })
            .unwrap_or_default();
        let report = format!(
            "Pre-flight security gate PASSED (binary SHA-256 verified) for {}\nFingerprint: {hash}\n{sidecar_note}u16 token binary ({} tokens); scan source text/JSONL before tokenization for secret regex checks.",
            data_path.display(),
            bytes_len / 2
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zigma-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "PASS",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "bytes": bytes_len,
                    "format": "bin_u16",
                    "sidecar_verified": sidecar.is_some(),
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        return Ok(Some(hash));
    }

    let mut file =
        std::fs::File::open(data_path).map_err(|err| format!("pre-flight dataset open: {err}"))?;
    let guardrail = SecretGuardrail::new();
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;
    const OVERLAP_BYTES: usize = 512;
    let mut raw = vec![0u8; OVERLAP_BYTES + CHUNK_BYTES];
    let mut carry_len = 0usize;
    let mut window_base = 0usize;
    let mut bytes_scanned = 0u64;
    let mut findings = Vec::new();
    loop {
        let n = file
            .read(&mut raw[carry_len..])
            .map_err(|err| format!("pre-flight dataset read: {err}"))?;
        if n == 0 {
            break;
        }
        bytes_scanned += n as u64;
        let total_window = carry_len + n;
        let text = String::from_utf8_lossy(&raw[..total_window]);
        let detected = guardrail.detect_secrets(&text);
        if !detected.is_empty() {
            findings = detected
                .into_iter()
                .map(|mut finding| {
                    finding.start = finding.start.saturating_add(window_base);
                    finding.end = finding.end.saturating_add(window_base);
                    finding
                })
                .collect();
            break;
        }
        let keep = total_window.min(OVERLAP_BYTES);
        let drop_prefix = total_window - keep;
        raw.copy_within(drop_prefix..total_window, 0);
        carry_len = keep;
        window_base = window_base.saturating_add(drop_prefix);
    }
    if findings.is_empty() {
        let report = format!(
            "Pre-flight security gate PASSED for {}\nFingerprint: {hash}\nScanned {bytes_scanned} bytes: 0 credential patterns detected.",
            data_path.display()
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zigma-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "PASS",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "bytes": bytes_scanned,
                    "findings": 0
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        Ok(Some(hash))
    } else {
        let summary = findings
            .iter()
            .take(10)
            .map(|finding| {
                format!(
                    "- {} at {}..{} ({})",
                    finding.kind, finding.start, finding.end, finding.preview
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let report = format!(
            "Pre-flight security gate BLOCKED training for {}\nFingerprint: {hash}\nDetected {} secret findings (scanned {bytes_scanned} bytes):\n{summary}",
            data_path.display(),
            findings.len()
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zigma-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "VIOLATION",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "findings": findings.len()
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        Err(format!(
            "Pre-flight gate blocked launch: {} secret pattern(s) found in {}",
            findings.len(),
            data_path.display()
        ))
    }
}

pub(super) fn scan_secret_text(text: String, tx: mpsc::Sender<UiEvent>) {
    let guardrail = SecretGuardrail::new();
    let findings = guardrail.detect_secrets(&text);
    let target_hash = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
    let (verdict, report) = if findings.is_empty() {
        ("PASS", "No credential patterns detected.".to_string())
    } else {
        let msg = findings
            .iter()
            .map(|finding| {
                format!(
                    "{} at {}..{} ({})",
                    finding.kind, finding.start, finding.end, finding.preview
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        ("VIOLATION", msg)
    };
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: "zigma-ui",
            action_type: "secret_scan",
            target_ref: &target_hash,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "findings": findings.len(),
                "bytes": text.len()
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

pub(super) fn redact_pii_text(text: String, tenant_id: String, tx: mpsc::Sender<UiEvent>) {
    let filter = PrivacyFilter::default();
    let target_hash = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
    let report = filter.redact_text(&text, &MaskingStrategy::Redact);
    let found_count = report.detected_pii.len();
    let mut output = format!(
        "Deterministic PII redaction detected {} items (no DP noise applied).\n\nSanitized text:\n{}",
        found_count, report.sanitized_text
    );
    if !report.detected_pii.is_empty() {
        output.push_str("\n\nFindings:");
        for finding in report.detected_pii {
            output.push_str(&format!(
                "\n- {} at {}..{}",
                finding.kind, finding.start, finding.end
            ));
        }
    }
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: normalize_legacy_tenant(&tenant_id),
            action_type: "pii_redact",
            target_ref: &target_hash,
            verdict: if found_count > 0 { "REDACTED" } else { "PASS" },
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "redacted_items": found_count,
                "mode": "deterministic_redaction"
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(output));
}

pub(super) fn apply_laplace_dp(
    tenant_id: String,
    vector: Vec<f32>,
    epsilon: f64,
    sensitivity: f64,
    tx: mpsc::Sender<UiEvent>,
) {
    let raw_tenant = tenant_id.trim();
    if raw_tenant.is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: tenant name must not be empty".into(),
        ));
        return;
    }
    let tenant_name = normalize_legacy_tenant(raw_tenant);
    if !epsilon.is_finite() || epsilon <= 0.0 || !sensitivity.is_finite() || sensitivity < 0.0 {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: epsilon must be > 0 and sensitivity >= 0".into(),
        ));
        return;
    }
    if vector.is_empty() || vector.iter().any(|v| !v.is_finite()) {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: vector must be non-empty and finite".into(),
        ));
        return;
    }

    let result = (|| -> Result<(String, f64, f64, f64), String> {
        let db = ZirconDb::open_default().map_err(|e| format!("open DP budget db: {e}"))?;
        let budget_row = db.consume_dp_budget(tenant_name, epsilon, 0.0, 5.0, 1e-5)?;
        let tenant = TenantId::new(tenant_name);
        let filter =
            PrivacyFilter::new(budget_row.max_epsilon + 1e-12, budget_row.max_delta + 1e-12);
        filter.budget_manager().hydrate_budget(
            &tenant,
            budget_row.max_epsilon + 1e-12,
            (budget_row.consumed_epsilon - epsilon).max(0.0),
            budget_row.max_delta + 1e-12,
            budget_row.consumed_delta,
        );
        let noisy = filter
            .add_laplace_noise_to_vector(&tenant, &vector, epsilon, sensitivity)
            .map_err(|e| e.to_string())?;
        let formatted: Vec<String> = noisy.iter().map(|v| format!("{v:.6}")).collect();
        let report = format!(
            "Applied calibrated ({epsilon:.4}, 0)-Laplace DP noise (scale={:.6}) to {}-dim vector for tenant '{tenant_name}'.\nRemaining persisted budget: {:.4} / {:.4} epsilon\n\nPerturbed vector:\n[{}]",
            sensitivity / epsilon,
            vector.len(),
            budget_row.remaining_epsilon(),
            budget_row.max_epsilon,
            formatted.join(", ")
        );
        Ok((
            report,
            budget_row.remaining_epsilon(),
            budget_row.max_epsilon,
            noisy.len() as f64,
        ))
    })();

    match result {
        Ok((report, remaining_eps, max_eps, dims)) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_laplace",
                    target_ref: &format!("vector:len={}", dims as usize),
                    verdict: "PASS",
                    dp_epsilon: epsilon,
                    details_json: &serde_json::json!({
                        "sensitivity": sensitivity,
                        "noise_scale": sensitivity / epsilon,
                        "remaining_epsilon": remaining_eps,
                        "max_epsilon": max_eps,
                    })
                    .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(report));
        }
        Err(error) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_laplace",
                    target_ref: &format!("vector:len={}", vector.len()),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "error": error }).to_string(),
                },
            );
            let _ = tx.send(UiEvent::Error(format!("Laplace DP: {error}")));
        }
    }
}

pub(super) fn reset_dp_budget(tenant_id: String, tx: mpsc::Sender<UiEvent>) {
    let raw_tenant = tenant_id.trim();
    if raw_tenant.is_empty() {
        let _ = tx.send(UiEvent::Error(
            "DP budget reset: tenant name must not be empty".into(),
        ));
        return;
    }
    let tenant_name = normalize_legacy_tenant(raw_tenant);
    match ZirconDb::open_default()
        .map_err(|e| e.to_string())
        .and_then(|db| {
            db.reset_dp_budget(tenant_name, 5.0, 1e-5)
                .map_err(|e| e.to_string())
        }) {
        Ok(row) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_budget_reset",
                    target_ref: tenant_name,
                    verdict: "PASS",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "max_epsilon": row.max_epsilon,
                        "remaining_epsilon": row.remaining_epsilon()
                    })
                    .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(format!(
                "Reset persisted DP budget for tenant '{tenant_name}' to {:.4} epsilon / {:.1e} delta.",
                row.max_epsilon, row.max_delta
            )));
        }
        Err(err) => {
            let _ = tx.send(UiEvent::Error(format!("DP budget reset: {err}")));
        }
    }
}
