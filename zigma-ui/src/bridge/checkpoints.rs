use super::security_probes::{record_security_audit_and_emit, SecurityAuditEvent};
use super::UiEvent;
use crate::state::CheckpointInfo;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use zigma_core::db::{CheckpointRow, ZirconDb};
use zigma_core::training::{CheckpointManager, TransformerConfig};

pub(super) fn inspect_checkpoint(path: PathBuf, tx: mpsc::Sender<UiEvent>) {
    match CheckpointManager::verify_integrity(&path) {
        Ok(report) => {
            let topology = if report.has_worker {
                "distributed pipeline stage worker"
            } else {
                "local coordinator-only"
            };
            let verdict = if report.verified_ok {
                "PASS"
            } else {
                "VIOLATION"
            };
            let text = format!(
                "Checkpoint audit ({verdict}): {}\nstep={} format_version={} timestamp={}\nparameters={}\ndataset_identity={}\nworker_snapshot={} topology={}\ntensors_file={}\nexpected_sha256={}\nactual_sha256={}\nintegrity={}\n",
                report.path.display(),
                report.step,
                report.version,
                if report.timestamp_utc.is_empty() {
                    "recorded"
                } else {
                    &report.timestamp_utc
                },
                report.parameters,
                report.dataset_identity.as_deref().unwrap_or("not recorded"),
                report
                    .worker_snapshot_hash
                    .as_deref()
                    .unwrap_or("not recorded"),
                topology,
                report.tensors_file.as_deref().unwrap_or("inline JSON"),
                report
                    .expected_tensors_sha256
                    .as_deref()
                    .unwrap_or("not recorded"),
                report
                    .actual_tensors_sha256
                    .as_deref()
                    .unwrap_or("not computed"),
                report.verification_detail,
            );
            if let Ok(db) = ZirconDb::open_default() {
                if let Ok(meta) = CheckpointManager::load_metadata(&path) {
                    let info = CheckpointInfo {
                        path: path.clone(),
                        step: meta.step,
                        loss: meta.loss,
                        validation_loss: meta.validation_loss,
                        timestamp: meta.timestamp_utc,
                        version: meta.version,
                        dataset_identity: meta.dataset_identity,
                        dataset_cursor: meta.dataset_cursor,
                        parameters: meta.config.parameter_count(),
                        has_worker: meta.has_worker,
                        worker_snapshot_hash: meta.worker_snapshot_hash,
                        execution_plan_hash: meta.execution_plan_hash,
                        optimizer_tensors: if meta.has_worker { 2 } else { 0 },
                        bytes: report.bytes,
                        verified_ok: report.verified_ok,
                        verification_detail: Some(report.verification_detail.clone()),
                    };
                    upsert_checkpoint_cache(&db, &info);
                }
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zigma-ui",
                    action_type: "ckpt_audit",
                    target_ref: &path.display().to_string(),
                    verdict,
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "step": report.step,
                        "parameters": report.parameters,
                        "topology": topology,
                        "verified_ok": report.verified_ok,
                        "verification_detail": report.verification_detail,
                        "expected_tensors_sha256": report.expected_tensors_sha256,
                        "actual_tensors_sha256": report.actual_tensors_sha256,
                        "worker_snapshot_hash": report.worker_snapshot_hash,
                    })
                    .to_string(),
                },
            );
            if !report.verified_ok {
                let _ = tx.send(UiEvent::Error(format!(
                    "checkpoint audit FAILED {}: {}",
                    path.display(),
                    report.verification_detail
                )));
            }
            let _ = tx.send(UiEvent::Security(text));
        }
        Err(error) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zigma-ui",
                    action_type: "ckpt_audit",
                    target_ref: &path.display().to_string(),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "error": error.to_string() }).to_string(),
                },
            );
            let _ = tx.send(UiEvent::Error(format!(
                "checkpoint audit {}: {error}",
                path.display()
            )));
        }
    }
}

pub(super) fn verify_audit_signature(
    payload: String,
    key: String,
    signature: String,
    tx: mpsc::Sender<UiEvent>,
) {
    if key.trim().is_empty() || signature.trim().is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Enter both a Key and an HMAC signature before verifying.".into(),
        ));
        return;
    }
    let signer = zigma_core::security::crypto::AuditSigner::new(key.as_bytes());
    let (verdict, report) = match signer.verify(payload.as_bytes(), signature.trim()) {
        Ok(()) => ("PASS", "Audit signature: VALID (HMAC-SHA256)".to_string()),
        Err(error) => ("VIOLATION", format!("Audit signature: INVALID ({error})")),
    };
    let target_hash = format!("sha256:{:x}", Sha256::digest(payload.as_bytes()));
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: "zigma-ui",
            action_type: "hmac_verify",
            target_ref: &target_hash,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "valid": verdict == "PASS",
                "inspected_signature": signature.trim(),
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

pub(super) fn verify_envelope(
    envelope_json: String,
    key_id: String,
    key_hex: String,
    tx: mpsc::Sender<UiEvent>,
) {
    if envelope_json.trim().is_empty() || key_id.trim().is_empty() || key_hex.trim().is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Enter Envelope JSON, KEK ID, and KEK hex before verifying.".into(),
        ));
        return;
    }
    let result = (|| -> Result<(String, String), String> {
        let envelope: zigma_core::security::crypto::EncryptedEnvelope =
            serde_json::from_str(&envelope_json)
                .map_err(|error| format!("invalid envelope JSON: {error}"))?;
        let key_bytes =
            decode_hex(&key_hex).map_err(|error| format!("invalid KEK hex: {error}"))?;
        let root =
            zigma_core::security::crypto::RootKeyEncryptionKey::from_bytes(&key_id, &key_bytes)
                .map_err(|error| format!("invalid KEK: {error}"))?;
        let encryptor = zigma_core::security::crypto::EnvelopeEncryptor::new(root);
        let plaintext = encryptor
            .decrypt(&envelope)
            .map_err(|error| format!("envelope authentication failed: {error}"))?;
        Ok((
            envelope.tenant_id.clone(),
            format!(
                "Encrypted envelope: VALID (tenant {}, {} plaintext bytes)",
                envelope.tenant_id,
                plaintext.len()
            ),
        ))
    })();
    let (tenant, verdict, report) = match result {
        Ok((tenant, msg)) => (tenant, "PASS", msg),
        Err(error) => (
            "zigma-ui".into(),
            "VIOLATION",
            format!("Encrypted envelope: INVALID ({error})"),
        ),
    };
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: &tenant,
            action_type: "envelope_verify",
            target_ref: &key_id,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "kek_id": key_id,
                "valid": verdict == "PASS"
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

pub(super) fn decode_hex(value: &str) -> Result<Vec<u8>, String> {
    let value = value.trim();
    if !value.is_ascii() {
        return Err("invalid non-ASCII hex character".into());
    }
    if !value.len().is_multiple_of(2) {
        return Err("hex key must have an even number of digits".into());
    }
    (0..value.len())
        .step_by(2)
        .map(|offset| {
            u8::from_str_radix(&value[offset..offset + 2], 16)
                .map_err(|_| format!("invalid hex at byte {offset}"))
        })
        .collect()
}

pub(super) fn extract_json_string(source: &str, key: &str) -> Option<String> {
    let pos = source.find(key)?;
    let mut after = source[pos + key.len()..].trim_start();
    if let Some(rest) = after.strip_prefix(':') {
        after = rest.trim_start();
    }
    let rest = after.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            },
            other => out.push(other),
        }
    }
    None
}

pub(super) fn parse_checkpoint_metadata_fast(
    path: &Path,
    db: Option<&ZirconDb>,
    cached_rows: Option<&std::collections::HashMap<String, zigma_core::db::CheckpointRow>>,
) -> Result<CheckpointInfo, Box<dyn std::error::Error + Send + Sync>> {
    let checkpoint_file = if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("checkpoint.json")
    };
    let meta = std::fs::metadata(&checkpoint_file)?;
    let mut bytes = meta.len();

    if bytes <= 512 * 1024 {
        if let Ok(ckpt_meta) = CheckpointManager::load_metadata(&checkpoint_file) {
            let report = CheckpointManager::verify_integrity(&checkpoint_file).ok();
            if let Some(ref rep) = report {
                bytes = rep.bytes;
            } else if let (Some(rel), Some(parent)) =
                (ckpt_meta.tensors_file.as_deref(), checkpoint_file.parent())
            {
                if let Ok(bin_meta) = std::fs::metadata(parent.join(rel)) {
                    bytes = bytes.saturating_add(bin_meta.len());
                }
            }
            let (verified_ok, verification_detail) = match report {
                Some(rep) => (rep.verified_ok, Some(rep.verification_detail)),
                None => (
                    false,
                    Some("Failed to verify binary tensor sidecar integrity".into()),
                ),
            };
            let info = CheckpointInfo {
                path: path.to_path_buf(),
                step: ckpt_meta.step,
                loss: ckpt_meta.loss,
                validation_loss: ckpt_meta.validation_loss,
                timestamp: ckpt_meta.timestamp_utc,
                version: ckpt_meta.version,
                dataset_identity: ckpt_meta.dataset_identity,
                dataset_cursor: ckpt_meta.dataset_cursor,
                parameters: ckpt_meta.config.parameter_count(),
                has_worker: ckpt_meta.has_worker,
                worker_snapshot_hash: ckpt_meta.worker_snapshot_hash,
                execution_plan_hash: ckpt_meta.execution_plan_hash,
                optimizer_tensors: if ckpt_meta.has_worker { 2 } else { 0 },
                bytes,
                verified_ok,
                verification_detail,
            };
            if let Some(db) = db {
                upsert_checkpoint_cache(db, &info);
            }
            return Ok(info);
        }
    }

    let p_str = path.display().to_string();
    if let Some(row) = cached_rows.and_then(|rows| rows.get(&p_str)) {
        let has_worker = row.zgs2_shards != "local";
        let worker_snapshot_hash = if has_worker && row.zgs2_shards != "worker" {
            Some(row.zgs2_shards.clone())
        } else {
            None
        };
        let execution_plan_hash = if row.plan_hash != "none" {
            Some(row.plan_hash.clone())
        } else {
            None
        };
        let dataset_identity = if row.dataset_sha256 != "none" {
            Some(row.dataset_sha256.clone())
        } else {
            None
        };
        return Ok(CheckpointInfo {
            path: path.to_path_buf(),
            step: row.step as usize,
            loss: row.train_loss as f32,
            validation_loss: row.val_loss.map(|v| v as f32),
            timestamp: String::new(),
            version: 2,
            dataset_identity,
            dataset_cursor: 0,
            parameters: 0,
            has_worker,
            worker_snapshot_hash,
            execution_plan_hash,
            optimizer_tensors: if has_worker { 2 } else { 0 },
            bytes,
            verified_ok: false,
            verification_detail: Some(
                "Large legacy JSON checkpoint was not re-hashed during scan; run Audit to verify"
                    .into(),
            ),
        });
    }

    let mut file = std::fs::File::open(&checkpoint_file)?;
    use std::io::{Read, Seek, SeekFrom};

    let head_len = 65536.min(bytes as usize);
    let mut head_buf = vec![0u8; head_len];
    file.read_exact(&mut head_buf)?;
    let head = String::from_utf8_lossy(&head_buf);

    let tail_len = 65536.min(bytes as usize);
    let mut tail_buf = vec![0u8; tail_len];
    if bytes > tail_len as u64 {
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        file.read_exact(&mut tail_buf)?;
    } else {
        tail_buf = head_buf.clone();
    }
    let tail = String::from_utf8_lossy(&tail_buf);

    let mut step = 0usize;
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if let Some(num_str) = name.strip_prefix("step_") {
            if let Ok(parsed) = num_str.parse::<usize>() {
                step = parsed;
            }
        }
    }
    if step == 0 {
        if let Some(pos) = head.find("\"step\":") {
            let after = &head[pos + 7..];
            let num: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            step = num.parse().unwrap_or(0);
        }
    }

    let mut version = 2u32;
    if let Some(pos) = head.find("\"version\":") {
        let after = &head[pos + 10..];
        let num: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        version = num.parse().unwrap_or(2);
    }

    let dataset_identity = extract_json_string(&head, "\"dataset_identity\":");
    let worker_snapshot_hash = extract_json_string(&head, "\"worker_snapshot_hash\":");
    let execution_plan_hash = extract_json_string(&head, "\"execution_plan_hash\":");
    let has_worker = head.contains("\"worker\":") || worker_snapshot_hash.is_some();

    let timestamp = extract_json_string(&tail, "\"timestamp_utc\":")
        .or_else(|| extract_json_string(&head, "\"timestamp_utc\":"))
        .unwrap_or_default();

    let mut parameters = 0usize;
    if let Some(pos) = head.find("\"config\":") {
        let after = &head[pos + 9..];
        if let Some(end) = after.find('}') {
            let config_json = &after[..=end];
            if let Ok(cfg) = serde_json::from_str::<TransformerConfig>(config_json) {
                parameters = cfg.parameter_count();
            }
        }
    }

    let mut loss = 0.0f32;
    let mut validation_loss: Option<f32> = None;

    file.seek(SeekFrom::Start(0))?;
    let mut chunk = vec![0u8; 8 * 1024 * 1024]; // 8 MB SIMD scan buffer
    let mut overlap = 0usize;
    while let Ok(n) = file.read(&mut chunk[overlap..]) {
        let total = overlap + n;
        if total == 0 {
            break;
        }
        let slice = &chunk[..total];
        if let Some(pos) = memchr::memmem::find(slice, b"\"loss\":") {
            let sub = String::from_utf8_lossy(&slice[pos..pos + 200.min(slice.len() - pos)]);
            if let Some(l_pos) = sub.find("\"loss\":") {
                let after = sub[l_pos + 7..].trim_start();
                let num_str: String = after
                    .chars()
                    .take_while(|c| {
                        c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E'
                    })
                    .collect();
                if let Ok(parsed) = num_str.parse::<f32>() {
                    loss = parsed;
                }
            }
            if let Some(v_pos) = sub.find("\"validation_loss\":") {
                let after = sub[v_pos + 18..].trim_start();
                if !after.starts_with("null") {
                    let num_str: String = after
                        .chars()
                        .take_while(|c| {
                            c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E'
                        })
                        .collect();
                    if let Ok(parsed) = num_str.parse::<f32>() {
                        validation_loss = Some(parsed);
                    }
                }
            }
            break;
        }
        if n == 0 {
            break;
        }
        overlap = 32.min(total);
        chunk.copy_within(total - overlap..total, 0);
    }

    let info = CheckpointInfo {
        path: path.to_path_buf(),
        step,
        loss,
        validation_loss,
        timestamp,
        version,
        dataset_identity,
        dataset_cursor: 0,
        parameters,
        has_worker,
        worker_snapshot_hash,
        execution_plan_hash,
        optimizer_tensors: if has_worker { 2 } else { 0 },
        bytes,
        verified_ok: false,
        verification_detail: Some(
            "Legacy JSON metadata scan did not verify full tensor payload; run Audit to verify"
                .into(),
        ),
    };

    if let Some(db) = db {
        upsert_checkpoint_cache(db, &info);
    }

    Ok(info)
}

pub(super) fn upsert_checkpoint_cache(db: &ZirconDb, info: &CheckpointInfo) {
    let _ = db.upsert_checkpoint(&CheckpointRow {
        checkpoint_path: info.path.display().to_string(),
        run_id: None,
        step: info.step as u64,
        train_loss: f64::from(info.loss),
        val_loss: info.validation_loss.map(f64::from),
        dataset_sha256: info
            .dataset_identity
            .clone()
            .unwrap_or_else(|| "none".into()),
        plan_hash: info
            .execution_plan_hash
            .clone()
            .unwrap_or_else(|| "none".into()),
        zgs2_shards: if info.has_worker {
            info.worker_snapshot_hash
                .clone()
                .unwrap_or_else(|| "worker".into())
        } else {
            "local".into()
        },
        verified_ok: info.verified_ok,
        created_at_ms: 0,
    });
}

pub(super) fn scan_checkpoints(
    dir: &Path,
) -> Result<Vec<CheckpointInfo>, Box<dyn std::error::Error + Send + Sync>> {
    let mut output = Vec::new();
    let mut paths = Vec::new();

    let target_dir = if !dir.exists() {
        if let Some(parent) = dir.parent() {
            if parent.is_dir() {
                parent.to_path_buf()
            } else {
                dir.to_path_buf()
            }
        } else {
            dir.to_path_buf()
        }
    } else {
        dir.to_path_buf()
    };

    if target_dir.is_file()
        && target_dir.file_name() == Some(std::ffi::OsStr::new("checkpoint.json"))
    {
        if let Some(parent) = target_dir.parent() {
            paths.push(parent.to_path_buf());
            if let Some(grandparent) = parent.parent() {
                collect_checkpoint_dirs(grandparent, 0, &mut paths);
            }
        }
    } else if target_dir.join("checkpoint.json").is_file() {
        paths.push(target_dir.clone());
        if let Some(parent) = target_dir.parent() {
            collect_checkpoint_dirs(parent, 0, &mut paths);
        }
    } else if let Ok(manager) = CheckpointManager::new(&target_dir) {
        if let Ok(listed) = manager.list() {
            paths = listed;
        }
    }

    if paths.is_empty() && target_dir.is_dir() {
        collect_checkpoint_dirs(&target_dir, 0, &mut paths);
    }

    let mut seen = std::collections::HashSet::new();
    paths.retain(|p| {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        seen.insert(canon)
    });

    let db = ZirconDb::open_default().ok();
    let cached_rows = db
        .as_ref()
        .and_then(|conn| conn.list_cached_checkpoints(500).ok())
        .map(|rows| {
            rows.into_iter()
                .map(|row| (row.checkpoint_path.clone(), row))
                .collect::<std::collections::HashMap<_, _>>()
        });
    for path in paths {
        if let Ok(info) = parse_checkpoint_metadata_fast(&path, db.as_ref(), cached_rows.as_ref()) {
            output.push(info);
        }
    }
    output.sort_by_key(|item| item.step);
    Ok(output)
}

pub(super) fn collect_checkpoint_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    if dir.join("checkpoint.json").is_file() {
        out.push(dir.to_path_buf());
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_checkpoint_dirs(&p, depth + 1, out);
            }
        }
    }
}

pub(super) fn delete_checkpoint(dir: &PathBuf, checkpoint: &PathBuf) -> Result<(), String> {
    let root = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let target = std::fs::canonicalize(checkpoint).map_err(|e| e.to_string())?;
    if target.parent() != Some(root.as_path()) {
        return Err("refusing to delete a path outside the checkpoint directory".into());
    }
    let manager = CheckpointManager::new(&root).map_err(|e| e.to_string())?;
    let checkpoints = manager.list().map_err(|e| e.to_string())?;
    let latest = checkpoints
        .last()
        .ok_or_else(|| "checkpoint directory is empty".to_string())?;
    if std::fs::canonicalize(latest).ok().as_ref() == Some(&target) {
        return Err("refusing to delete the latest published checkpoint".into());
    }
    if !target.is_dir() || !target.join("checkpoint.json").is_file() {
        return Err("target is not a checkpoint directory".into());
    }
    std::fs::remove_dir_all(target).map_err(|e| e.to_string())
}
