use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use uuid::Uuid;

use crate::security::{AuditSigner, SecretGuardrail};

#[derive(Debug, Error)]
pub enum FlightRecorderError {
    #[error("I/O error during audit persistence: {0}")]
    IoError(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
    #[error("Audit trail integrity violation: hash mismatch at index {index}. Expected {expected}, got {actual}")]
    IntegrityTamperDetected {
        index: usize,
        expected: String,
        actual: String,
    },
    #[error("Corrupted audit chain: missing genesis record")]
    MissingGenesis,
    #[error("Cryptographic signature verification failed at index {index} (record: {record_id})")]
    SignatureVerificationFailed { index: usize, record_id: String },
    #[error("Missing mandatory signature on frame at index {index} (record: {record_id})")]
    MissingSignature { index: usize, record_id: String },
}

pub type FlightRecorderIntegrityError = FlightRecorderError;

/// Regulatory framework alignment tags for international compliance standards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplianceMetadata {
    /// NIST AI RMF Category (e.g. "GOVERN-1.2", "MEASURE-2.3", "MANAGE-1.1")
    pub nist_airmf_category: String,
    /// ISO 42001 (AI Management System) control clause (e.g. "A.9.2 Traceability and Auditability")
    pub iso_42001_clause: String,
    /// EU AI Act Article compliance (e.g. "Article 12: Automatic Record-Keeping for High-Risk AI")
    pub eu_ai_act_article: String,
}

impl Default for ComplianceMetadata {
    fn default() -> Self {
        Self {
            nist_airmf_category: "GOVERN-1.2 / MEASURE-2.3".into(),
            iso_42001_clause: "A.9.2 Traceability and Continuous Monitoring".into(),
            eu_ai_act_article: "Article 12: Record-Keeping Obligations".into(),
        }
    }
}

/// Record of an external tool execution by an agent during a cognitive turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolExecutionLog {
    pub tool_name: String,
    pub sanitized_arguments: serde_json::Value,
    pub sanitized_result: String,
    pub execution_duration_ms: u64,
    pub success: bool,
}

/// Record of formal human oversight sign-off (HITL / HOTL).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanSignOff {
    pub reviewer_id: String,
    pub reviewer_email: String,
    pub decision: String,
    pub timestamp_utc: String,
    pub notes: String,
}

/// An individual immutable flight recorder frame, cryptographically chained
/// to preceding entries via SHA-256 Merkle linkage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightRecordFrame {
    pub sequence_number: u64,
    pub record_id: String,
    pub timestamp_utc: String,
    pub task_id: String,
    pub agent_id: String,
    pub session_id: String,
    pub phase: String,
    /// Sanitized context chunks retrieved for inference
    pub retrieved_context: Vec<String>,
    /// Intermediate chain-of-thought / reasoning steps
    pub reasoning: String,
    pub tool_executions: Vec<ToolExecutionLog>,
    pub human_sign_offs: Vec<HumanSignOff>,
    /// Regulatory compliance mapping
    pub compliance: ComplianceMetadata,
    /// SHA-256 hash of the immediate predecessor entry ("0000...0000" for genesis)
    pub previous_hash: String,
    /// SHA-256 hash of this entry's canonical contents
    pub entry_hash: String,
    /// Optional cryptographic signature (e.g. HMAC-SHA256 hex) verifying frame authenticity
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

pub type FlightRecorderEntry = FlightRecordFrame;

impl FlightRecordFrame {
    /// Compute cryptographic SHA-256 hash across canonical payload and parent hash.
    pub fn compute_hash(
        sequence_number: u64,
        record_id: &str,
        timestamp_utc: &str,
        task_id: &str,
        agent_id: &str,
        session_id: &str,
        phase: &str,
        retrieved_context: &[String],
        reasoning: &str,
        tool_executions: &[ToolExecutionLog],
        human_sign_offs: &[HumanSignOff],
        compliance: &ComplianceMetadata,
        previous_hash: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(sequence_number.to_be_bytes());
        hasher.update(record_id.as_bytes());
        hasher.update(timestamp_utc.as_bytes());
        hasher.update(task_id.as_bytes());
        hasher.update(agent_id.as_bytes());
        hasher.update(session_id.as_bytes());
        hasher.update(phase.as_bytes());
        update_len_prefixed(&mut hasher, record_id.as_bytes());
        update_len_prefixed(&mut hasher, timestamp_utc.as_bytes());
        update_len_prefixed(&mut hasher, task_id.as_bytes());
        update_len_prefixed(&mut hasher, agent_id.as_bytes());
        update_len_prefixed(&mut hasher, session_id.as_bytes());
        update_len_prefixed(&mut hasher, phase.as_bytes());
        hasher.update((retrieved_context.len() as u64).to_be_bytes());
        for ctx in retrieved_context {
            hasher.update(ctx.as_bytes());
            update_len_prefixed(&mut hasher, ctx.as_bytes());
        }
        hasher.update(reasoning.as_bytes());
        update_len_prefixed(&mut hasher, reasoning.as_bytes());
        if let Ok(calls_json) = serde_json::to_string(tool_executions) {
            hasher.update(calls_json.as_bytes());
            update_len_prefixed(&mut hasher, calls_json.as_bytes());
        }
        if let Ok(signoffs_json) = serde_json::to_string(human_sign_offs) {
            hasher.update(signoffs_json.as_bytes());
            update_len_prefixed(&mut hasher, signoffs_json.as_bytes());
        }
        if let Ok(comp_json) = serde_json::to_string(compliance) {
            hasher.update(comp_json.as_bytes());
            update_len_prefixed(&mut hasher, comp_json.as_bytes());
        }
        hasher.update(previous_hash.as_bytes());
        update_len_prefixed(&mut hasher, previous_hash.as_bytes());

        format!("{:x}", hasher.finalize())
    }
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn redact_json_value(guardrail: &SecretGuardrail, value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => serde_json::Value::String(guardrail.redact_secrets(&s)),
        serde_json::Value::Array(items) => serde_json::Value::Array(
            items
                .into_iter()
                .map(|v| redact_json_value(guardrail, v))
                .collect(),
        ),
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.into_iter()
                .map(|(k, v)| {
                    (
                        guardrail.redact_secrets(&k),
                        redact_json_value(guardrail, v),
                    )
                })
                .collect(),
        ),
        other => other,
    }
}

/// Regulatory Flight Recorder ("Black Box") providing tamper-evident,
/// cryptographically chained audit logging for ADLC Level 3-4 governance.
pub struct FlightRecorder {
    storage_path: Option<PathBuf>,
    guardrail: SecretGuardrail,
    entries: Arc<Mutex<Vec<FlightRecordFrame>>>,
    audit_signer: Option<Arc<AuditSigner>>,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl FlightRecorder {
    /// Create an in-memory flight recorder (useful for testing or ephemeral sandboxes).
    pub fn in_memory() -> Self {
        Self {
            storage_path: None,
            guardrail: SecretGuardrail::new(),
            entries: Arc::new(Mutex::new(Vec::new())),
            audit_signer: None,
        }
    }

    /// Attaches an HMAC-SHA256 audit signer to cryptographically seal each recorded frame.
    pub fn with_audit_signer(mut self, signer: AuditSigner) -> Self {
        self.audit_signer = Some(Arc::new(signer));
        self
    }

    /// Create or attach to an append-only JSON Lines file on disk.
    /// Verifies the SHA-256 hash chain on load; callers with HMAC-signed logs must use
    /// [`Self::from_file_with_signer`] to authenticate frame signatures as well.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, FlightRecorderError> {
        Self::from_file_inner(path.as_ref(), None)
    }

    /// Create or attach to an HMAC-signed append-only JSON Lines file on disk,
    /// immediately verifying both the SHA-256 hash chain and every frame's HMAC signature.
    pub fn from_file_with_signer<P: AsRef<Path>>(
        path: P,
        signer: AuditSigner,
    ) -> Result<Self, FlightRecorderError> {
        Self::from_file_inner(path.as_ref(), Some(Arc::new(signer)))
    }

    fn from_file_inner(
        path_buf: &Path,
        audit_signer: Option<Arc<AuditSigner>>,
    ) -> Result<Self, FlightRecorderError> {
        let existing_entries = load_entries_from_file(path_buf)?;
        let recorder = Self {
            storage_path: Some(path_buf.to_path_buf()),
            guardrail: SecretGuardrail::new(),
            entries: Arc::new(Mutex::new(existing_entries)),
            audit_signer,
        };
        recorder.verify_integrity()?;
        Ok(recorder)
    }

    /// Primary recording interface used by GovernedAgentLoop.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        task_id: &str,
        session_id: &str,
        _iteration: u32,
        phase: &str,
        retrieved_context: Vec<String>,
        reasoning: impl Into<String>,
        tool_calls: Vec<crate::mcp::protocol::McpToolCall>,
        tool_results: Vec<crate::mcp::protocol::McpToolResult>,
        _drift_score: Option<f32>,
        _tokens: u64,
        latency_ms: u64,
        human_sign_off: Option<HumanSignOff>,
    ) -> Option<FlightRecordFrame> {
        let reasoning_str = reasoning.into();
        let tool_logs: Vec<ToolExecutionLog> = tool_calls
            .into_iter()
            .zip(tool_results)
            .map(|(call, res)| {
                let observation = res
                    .content
                    .iter()
                    .filter_map(|c| c.as_text())
                    .collect::<Vec<_>>()
                    .join("\n");
                ToolExecutionLog {
                    tool_name: call.name,
                    sanitized_arguments: call.arguments,
                    sanitized_result: observation,
                    execution_duration_ms: latency_ms,
                    success: !res.is_error,
                }
            })
            .collect();

        let human_sign_offs = human_sign_off.into_iter().collect();

        self.record_turn(
            task_id,
            "agent",
            session_id,
            phase,
            &retrieved_context,
            &reasoning_str,
            tool_logs,
            human_sign_offs,
            None,
        )
        .ok()
    }

    /// Primary recording interface used by GovernedAgentLoop.
    pub fn record_turn(
        &self,
        task_id: &str,
        agent_id: &str,
        session_id: &str,
        phase: &str,
        raw_context: &[String],
        reasoning: &str,
        tool_executions: Vec<ToolExecutionLog>,
        human_sign_offs: Vec<HumanSignOff>,
        compliance: Option<ComplianceMetadata>,
    ) -> Result<FlightRecordFrame, FlightRecorderError> {
        let mut entries = self.entries.lock().map_err(|_| {
            FlightRecorderError::IoError(std::io::Error::other("Mutex poisoned in FlightRecorder"))
        })?;

        let sequence_number = entries.len() as u64;
        let record_id = Uuid::new_v4().to_string();
        let timestamp_utc = chrono_or_fallback_timestamp();

        // Enforce Day-Zero Security Guardrail: Redact any accidental credential pattern
        let sanitized_reasoning = self.guardrail.redact_secrets(reasoning);
        let sanitized_context: Vec<String> = raw_context
            .iter()
            .map(|ctx| self.guardrail.redact_secrets(ctx))
            .collect();
        let tool_executions: Vec<ToolExecutionLog> = tool_executions
            .into_iter()
            .map(|call| ToolExecutionLog {
                tool_name: self.guardrail.redact_secrets(&call.tool_name),
                sanitized_arguments: redact_json_value(&self.guardrail, call.sanitized_arguments),
                sanitized_result: self.guardrail.redact_secrets(&call.sanitized_result),
                execution_duration_ms: call.execution_duration_ms,
                success: call.success,
            })
            .collect();
        let human_sign_offs: Vec<HumanSignOff> = human_sign_offs
            .into_iter()
            .map(|mut signoff| {
                signoff.notes = self.guardrail.redact_secrets(&signoff.notes);
                signoff
            })
            .collect();

        let previous_hash = if let Some(last_entry) = entries.last() {
            last_entry.entry_hash.clone()
        } else {
            "0000000000000000000000000000000000000000000000000000000000000000".to_string()
        };

        let compliance_meta = compliance.unwrap_or_default();

        let entry_hash = FlightRecordFrame::compute_hash(
            sequence_number,
            &record_id,
            &timestamp_utc,
            task_id,
            agent_id,
            session_id,
            phase,
            &sanitized_context,
            &sanitized_reasoning,
            &tool_executions,
            &human_sign_offs,
            &compliance_meta,
            &previous_hash,
        );

        let signature = self
            .audit_signer
            .as_ref()
            .map(|signer| signer.sign(entry_hash.as_bytes()));

        let entry = FlightRecordFrame {
            sequence_number,
            record_id,
            timestamp_utc,
            task_id: task_id.to_string(),
            agent_id: agent_id.to_string(),
            session_id: session_id.to_string(),
            phase: phase.to_string(),
            retrieved_context: sanitized_context,
            reasoning: sanitized_reasoning,
            tool_executions,
            human_sign_offs,
            compliance: compliance_meta,
            previous_hash,
            entry_hash,
            signature,
        };

        // Append to storage file if file-backed
        if let Some(ref path) = self.storage_path {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            let json_line = serde_json::to_string(&entry)?;
            writeln!(file, "{}", json_line)?;
        }

        entries.push(entry.clone());
        Ok(entry)
    }

    /// Cryptographically verify the integrity of the entire audit chain.
    /// Traverses all records from genesis to tip, verifying parent-child hash linkages.
    pub fn verify_integrity(&self) -> Result<bool, FlightRecorderError> {
        let entries = self.entries.lock().map_err(|_| {
            FlightRecorderError::IoError(std::io::Error::other("Mutex poisoned in FlightRecorder"))
        })?;

        if entries.is_empty() {
            return Ok(true);
        }

        let mut expected_prev_hash =
            "0000000000000000000000000000000000000000000000000000000000000000".to_string();

        for (idx, entry) in entries.iter().enumerate() {
            if entry.previous_hash != expected_prev_hash {
                return Err(FlightRecorderError::IntegrityTamperDetected {
                    index: idx,
                    expected: expected_prev_hash,
                    actual: entry.previous_hash.clone(),
                });
            }

            let recomputed_hash = FlightRecordFrame::compute_hash(
                entry.sequence_number,
                &entry.record_id,
                &entry.timestamp_utc,
                &entry.task_id,
                &entry.agent_id,
                &entry.session_id,
                &entry.phase,
                &entry.retrieved_context,
                &entry.reasoning,
                &entry.tool_executions,
                &entry.human_sign_offs,
                &entry.compliance,
                &entry.previous_hash,
            );

            if recomputed_hash != entry.entry_hash {
                return Err(FlightRecorderError::IntegrityTamperDetected {
                    index: idx,
                    expected: entry.entry_hash.clone(),
                    actual: recomputed_hash,
                });
            }

            // If an audit signer is attached, verify the cryptographic frame signature
            if let Some(ref signer) = self.audit_signer {
                if let Some(ref sig) = entry.signature {
                    signer
                        .verify(entry.entry_hash.as_bytes(), sig)
                        .map_err(|_| FlightRecorderError::SignatureVerificationFailed {
                            index: idx,
                            record_id: entry.record_id.clone(),
                        })?;
                } else {
                    return Err(FlightRecorderError::MissingSignature {
                        index: idx,
                        record_id: entry.record_id.clone(),
                    });
                }
            }

            expected_prev_hash = entry.entry_hash.clone();
        }

        Ok(true)
    }

    /// Retrieve total count of recorded audit entries.
    pub fn len(&self) -> usize {
        self.entries.lock().map(|e| e.len()).unwrap_or(0)
    }

    /// Check if audit recorder has no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve an entry by sequence number.
    pub fn get_frame(&self, sequence: usize) -> Option<FlightRecordFrame> {
        self.entries.lock().ok()?.get(sequence).cloned()
    }
}

fn load_entries_from_file(path_buf: &Path) -> Result<Vec<FlightRecordFrame>, FlightRecorderError> {
    let mut existing_entries = Vec::new();
    if path_buf.exists() {
        let file = File::open(path_buf)?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let l = line?;
            if !l.trim().is_empty() {
                let entry: FlightRecordFrame = serde_json::from_str(&l)?;
                existing_entries.push(entry);
            }
        }
    }
    Ok(existing_entries)
}

fn chrono_or_fallback_timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flight_recorder_cryptographic_chain() {
        let recorder = FlightRecorder::in_memory();

        // Turn 1
        let frame1 = recorder
            .record_turn(
                "task-100",
                "agent-alpha",
                "session-1",
                "Reasoning",
                &["headroom: 24GB".into()],
                "Assessing PCIe x16 vs x8 bandwidth",
                vec![],
                vec![],
                None,
            )
            .expect("Record frame 1");

        assert_eq!(frame1.sequence_number, 0);
        assert_eq!(
            frame1.previous_hash,
            "0000000000000000000000000000000000000000000000000000000000000000"
        );
        assert!(!frame1.entry_hash.is_empty());

        // Turn 2
        let frame2 = recorder
            .record_turn(
                "task-100",
                "agent-alpha",
                "session-1",
                "Action",
                &[concat!("API key ", "sk-ant-", "1234567890123456789012").into()],
                concat!("Deploy with key ", "AK", "IA1234567890ABCDEF"),
                vec![ToolExecutionLog {
                    tool_name: "validate_prompt".into(),
                    sanitized_arguments: serde_json::json!({}),
                    sanitized_result: "success".into(),
                    execution_duration_ms: 12,
                    success: true,
                }],
                vec![HumanSignOff {
                    reviewer_id: "user-42".into(),
                    reviewer_email: "dev@zigma.ai".into(),
                    decision: "APPROVED".into(),
                    timestamp_utc: "2026-11-09T12:00:00Z".into(),
                    notes: "Sign-off verified".into(),
                }],
                None,
            )
            .expect("Record frame 2");

        assert_eq!(frame2.sequence_number, 1);
        assert_eq!(frame2.previous_hash, frame1.entry_hash);

        // Verify Secret Guardrail sanitization
        assert!(!frame2
            .reasoning
            .contains(concat!("AK", "IA1234567890ABCDEF")));
        assert!(frame2.reasoning.contains("[REDACTED_AWS_ACCESS_KEY]"));
        assert!(!frame2.retrieved_context[0].contains("sk-ant-"));
        assert!(frame2.retrieved_context[0].contains("[REDACTED_ANTHROPIC_KEY]"));

        // Verify cryptographic chain integrity
        assert!(recorder.verify_integrity().expect("Integrity check passed"));
        assert_eq!(recorder.len(), 2);
    }

    #[test]
    fn test_flight_recorder_cryptographic_signatures_and_tampering() {
        let signer = AuditSigner::generate();
        let recorder = FlightRecorder::in_memory().with_audit_signer(signer);

        let frame1 = recorder
            .record_turn("t1", "a1", "s1", "p1", &[], "r1", vec![], vec![], None)
            .unwrap();
        assert!(frame1.signature.is_some());

        let frame2 = recorder
            .record_turn("t1", "a1", "s1", "p2", &[], "r2", vec![], vec![], None)
            .unwrap();
        assert!(frame2.signature.is_some());

        // Verifying integrity on clean signed frames succeeds
        assert!(recorder
            .verify_integrity()
            .expect("Clean signatures verify"));

        // Tamper with signature on frame 1
        {
            let mut entries = recorder.entries.lock().unwrap();
            entries[1].signature =
                Some("deadbeef00112233445566778899aabbccddeeff00112233445566778899aabb".into());
        }

        let tampered_result = recorder.verify_integrity();
        assert!(tampered_result.is_err());
        match tampered_result.unwrap_err() {
            FlightRecorderError::SignatureVerificationFailed { index, .. } => {
                assert_eq!(index, 1);
            }
            other => panic!("Expected SignatureVerificationFailed, got {:?}", other),
        }
    }

    #[test]
    fn test_flight_recorder_redacts_tool_arguments_and_results() {
        let recorder = FlightRecorder::in_memory();
        let aws_key = concat!("AK", "IA1234567890ABCDEF");
        let ant_key = concat!("sk-ant-", "1234567890123456789012");

        let frame = recorder
            .record_turn(
                "task-redact",
                "agent-1",
                "sess-1",
                "ToolCall",
                &[],
                "Invoking external tool",
                vec![ToolExecutionLog {
                    tool_name: format!("call_{aws_key}"),
                    sanitized_arguments: serde_json::json!({
                        "token": ant_key,
                        "nested": [aws_key, 42]
                    }),
                    sanitized_result: format!("ok with key {ant_key}"),
                    execution_duration_ms: 5,
                    success: true,
                }],
                vec![HumanSignOff {
                    reviewer_id: "rev-1".into(),
                    reviewer_email: "rev@zigma.local".into(),
                    decision: "APPROVED".into(),
                    timestamp_utc: "2026-11-19T00:00:00Z".into(),
                    notes: format!("Note containing {aws_key}"),
                }],
                None,
            )
            .expect("Record frame with tool secret");

        let serialized = serde_json::to_string(&frame).expect("Serialize frame");
        assert!(!serialized.contains(aws_key));
        assert!(!serialized.contains(ant_key));
        assert!(frame.tool_executions[0].tool_name.contains("[REDACTED_"));
        assert!(frame.tool_executions[0]
            .sanitized_result
            .contains("[REDACTED_"));
        assert!(frame.human_sign_offs[0].notes.contains("[REDACTED_"));
        assert!(recorder.verify_integrity().expect("Integrity verifies"));
    }

    #[test]
    fn test_flight_recorder_hash_prevents_boundary_collisions() {
        let comp = ComplianceMetadata::default();
        let h1 = FlightRecordFrame::compute_hash(
            0,
            "rec",
            "ts",
            "ab",
            "c",
            "sess",
            "phase",
            &[],
            "reason",
            &[],
            &[],
            &comp,
            "prev",
        );
        let h2 = FlightRecordFrame::compute_hash(
            0,
            "rec",
            "ts",
            "a",
            "bc",
            "sess",
            "phase",
            &[],
            "reason",
            &[],
            &[],
            &comp,
            "prev",
        );
        assert_ne!(h1, h2);
    }

    #[test]
    fn from_file_with_signer_verifies_valid_and_rejects_tampered_or_unsigned_frames() {
        let dir = std::env::temp_dir().join(format!("test_fr_signer_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let signed_path = dir.join("signed.jsonl");
        let key = AuditSigner::generate_key_bytes();

        {
            let recorder =
                FlightRecorder::from_file_with_signer(&signed_path, AuditSigner::new(&key))
                    .expect("create signed recorder");
            recorder
                .record_turn(
                    "t1",
                    "a1",
                    "s1",
                    "Reasoning",
                    &[],
                    "ok",
                    vec![],
                    vec![],
                    None,
                )
                .unwrap();
        }

        // Valid reload with matching signer passes immediately
        let reloaded = FlightRecorder::from_file_with_signer(&signed_path, AuditSigner::new(&key))
            .expect("matching signer reloads cleanly");
        assert_eq!(reloaded.len(), 1);

        // Wrong key fails immediately on from_file_with_signer
        let wrong_key = AuditSigner::generate();
        let err = FlightRecorder::from_file_with_signer(&signed_path, wrong_key)
            .err()
            .expect("wrong signer must fail verification on load");
        assert!(matches!(
            err,
            FlightRecorderError::SignatureVerificationFailed { index: 0, .. }
        ));

        // Unsigned log rejected when signer is attached on load
        let unsigned_path = dir.join("unsigned.jsonl");
        {
            let unsigned = FlightRecorder::from_file(&unsigned_path).unwrap();
            unsigned
                .record_turn(
                    "t1",
                    "a1",
                    "s1",
                    "Reasoning",
                    &[],
                    "ok",
                    vec![],
                    vec![],
                    None,
                )
                .unwrap();
        }
        let err = FlightRecorder::from_file_with_signer(&unsigned_path, AuditSigner::new(&key))
            .err()
            .expect("unsigned frame must fail when signer is required on load");
        assert!(matches!(
            err,
            FlightRecorderError::MissingSignature { index: 0, .. }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
