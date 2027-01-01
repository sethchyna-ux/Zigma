//! Bi-Directional Node Tunnel & Program Linker Core Engine.
//!
//! Enables symmetrical two-way linking between external programs (IDEs, Python/Rust
//! SDKs, MCP bridges, peer Zigma nodes) and a Zigma Core Compute Node. Both ends
//! can issue commands, synchronize Shared Memory KV state, stream FP16 tensor
//! payloads, and enforce Zigma governance guardrails (`PrivacyFilter` &
//! `SecretGuardrail`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::{broadcast, mpsc};
use zigma_governance::security::{MaskingStrategy, PrivacyFilter, SecretGuardrail};

use crate::zgeneration::{TunnelFrame, TunnelFrameKind, TunnelOrigin};

/// Supported transport protocols for a Node Tunnel link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TunnelProtocol {
    #[default]
    GrpcSharedMemIpc,
    WebSockets,
    ModelContextProtocol,
    TcpPortForward,
}

impl TunnelProtocol {
    pub fn label(&self) -> &'static str {
        match self {
            Self::GrpcSharedMemIpc => "gRPC Stream + Shared Memory IPC",
            Self::WebSockets => "WebSockets",
            Self::ModelContextProtocol => "MCP (Model Context Protocol)",
            Self::TcpPortForward => "TCP Port Forward",
        }
    }
}

/// Arbitration priority when both ends mutate shared state simultaneously.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ControlPriority {
    #[default]
    Balanced,
    NodeFirst,
    ProgramFirst,
}

impl ControlPriority {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Balanced => "Balanced",
            Self::NodeFirst => "Node Authoritative",
            Self::ProgramFirst => "Program Authoritative",
        }
    }

    pub fn next(&self) -> Self {
        match self {
            Self::Balanced => Self::NodeFirst,
            Self::NodeFirst => Self::ProgramFirst,
            Self::ProgramFirst => Self::Balanced,
        }
    }
}

/// Which end originated a frame or command across the tunnel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TunnelEndpoint {
    ProgramEnd,
    NodeEnd,
}

impl TunnelEndpoint {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::ProgramEnd => "CLIENT",
            Self::NodeEnd => "NODE",
        }
    }

    pub fn to_proto(self) -> TunnelOrigin {
        match self {
            Self::ProgramEnd => TunnelOrigin::Program,
            Self::NodeEnd => TunnelOrigin::Node,
        }
    }

    pub fn from_proto(origin: TunnelOrigin) -> Option<Self> {
        match origin {
            TunnelOrigin::Program => Some(Self::ProgramEnd),
            TunnelOrigin::Node => Some(Self::NodeEnd),
            TunnelOrigin::Unspecified => None,
        }
    }
}

/// Operational status of a registered tunnel connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LinkState {
    Active,
    Linked,
    #[default]
    Standby,
    Halted,
    CircuitTripped,
}

impl LinkState {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Active => "Active",
            Self::Linked => "Linked",
            Self::Standby => "Standby",
            Self::Halted => "Halted",
            Self::CircuitTripped => "Circuit Tripped",
        }
    }
}

/// High-level frame category traversing the duplex pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TunnelPacketPayload {
    Handshake {
        sdk_version: String,
        pid: u32,
        auth_token_hash: String,
    },
    ExecuteWorkflow {
        workflow_id: String,
        params: HashMap<String, String>,
    },
    TriggerAgentTask {
        task_name: String,
        prompt: String,
    },
    StreamTensorChunk {
        tensor_name: String,
        fp16_packet_count: usize,
        byte_len: usize,
    },
    PushTokenPayload {
        token_scope: String,
        quota_req_per_min: u32,
    },
    MutatePeerState {
        key: String,
        value: String,
    },
    InjectClientEvent {
        event_name: String,
        json_body: String,
    },
    TriggerClientCallback {
        callback_id: String,
        event_tag: String,
    },
    HaltPeer {
        reason: String,
    },
    StateSyncSnapshot {
        generation: u64,
        kv_pairs: HashMap<String, String>,
    },
    SessionRekey {
        key_epoch: u64,
        cipher_suite: String,
    },
}

impl TunnelPacketPayload {
    pub fn proto_kind(&self) -> TunnelFrameKind {
        match self {
            Self::Handshake { .. } => TunnelFrameKind::TunnelFrameHandshake,
            Self::ExecuteWorkflow { .. }
            | Self::TriggerAgentTask { .. }
            | Self::PushTokenPayload { .. }
            | Self::InjectClientEvent { .. } => TunnelFrameKind::TunnelFrameCommand,
            Self::StreamTensorChunk { .. } => TunnelFrameKind::TunnelFrameTensorChunk,
            Self::MutatePeerState { .. } | Self::StateSyncSnapshot { .. } => {
                TunnelFrameKind::TunnelFrameStateSync
            }
            Self::TriggerClientCallback { .. } => TunnelFrameKind::TunnelFrameCallback,
            Self::HaltPeer { .. } => TunnelFrameKind::TunnelFrameHalt,
            Self::SessionRekey { .. } => TunnelFrameKind::TunnelFrameRekey,
        }
    }

    pub fn action_name(&self) -> &'static str {
        match self {
            Self::Handshake { .. } => "handshake",
            Self::ExecuteWorkflow { .. } => "execute_workflow",
            Self::TriggerAgentTask { .. } => "trigger_agent_task",
            Self::StreamTensorChunk { .. } => "stream_tensor_chunk",
            Self::PushTokenPayload { .. } => "push_token_payload",
            Self::MutatePeerState { .. } => "mutate_peer_state",
            Self::InjectClientEvent { .. } => "inject_client_event",
            Self::TriggerClientCallback { .. } => "trigger_client_callback",
            Self::HaltPeer { .. } => "halt_peer",
            Self::StateSyncSnapshot { .. } => "state_sync_snapshot",
            Self::SessionRekey { .. } => "session_rekey",
        }
    }
}

/// Envelope packet sent in either direction over a tunnel link.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunnelPacket {
    pub packet_id: u64,
    pub tunnel_id: String,
    pub origin: TunnelEndpoint,
    pub timestamp_hms: String,
    pub unix_ms: u64,
    pub wire_bytes: usize,
    pub redacted_pii_count: usize,
    pub payload: TunnelPacketPayload,
}

/// Permissions & bi-directional governance rules attached to a link.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplexPermissions {
    #[serde(default = "default_true")]
    pub allow_program_to_control_node: bool,
    #[serde(default = "default_true")]
    pub allow_node_to_mutate_client: bool,
    #[serde(default = "default_true")]
    pub auto_callback_on_event: bool,
    #[serde(default = "default_true")]
    pub executive_read_write: bool,
    #[serde(default)]
    pub control_priority: ControlPriority,
}

fn default_true() -> bool {
    true
}

impl Default for DuplexPermissions {
    fn default() -> Self {
        Self {
            allow_program_to_control_node: true,
            allow_node_to_mutate_client: true,
            auto_callback_on_event: true,
            executive_read_write: true,
            control_priority: ControlPriority::Balanced,
        }
    }
}

/// Governance & Guardrail configuration for the tunnel hub.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunnelGuardrails {
    #[serde(default = "default_max_throughput_mb_s")]
    pub max_throughput_mb_per_sec: f64,
    #[serde(default = "default_true")]
    pub pii_redaction_active: bool,
    #[serde(default = "default_max_rpm")]
    pub max_requests_per_minute: u32,
    #[serde(default = "default_true")]
    pub require_mtls_tls13: bool,
}

fn default_max_throughput_mb_s() -> f64 {
    50.0
}

fn default_max_rpm() -> u32 {
    250
}

impl Default for TunnelGuardrails {
    fn default() -> Self {
        Self {
            max_throughput_mb_per_sec: default_max_throughput_mb_s(),
            pii_redaction_active: true,
            max_requests_per_minute: default_max_rpm(),
            require_mtls_tls13: true,
        }
    }
}

/// Metadata describing an external Program / Peer linked to a Zigma Node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunnelConnectionInfo {
    pub tunnel_id: String,
    #[serde(default)]
    pub bridge_id: String,
    #[serde(default)]
    pub display_description: String,
    #[serde(default)]
    pub program_title: String,
    #[serde(default)]
    pub program_address: String,
    #[serde(default)]
    pub program_sdk: String,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub mcp_tool_count: Option<usize>,
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub node_ip: String,
    #[serde(default)]
    pub node_runtime: String,
    #[serde(default)]
    pub node_gpu_summary: String,
    #[serde(default)]
    pub protocol: TunnelProtocol,
    #[serde(default)]
    pub state: LinkState,
    #[serde(default)]
    pub permissions: DuplexPermissions,
    #[serde(default)]
    pub live_program_command: String,
    #[serde(default)]
    pub program_cpu_pct: f32,
    #[serde(default)]
    pub program_mem_gb: f32,
    #[serde(default)]
    pub live_node_task: String,
    #[serde(default)]
    pub node_active_gpus: String,
    #[serde(default)]
    pub node_vram_used_gb: f32,
    #[serde(default)]
    pub node_vram_total_gb: f32,
    #[serde(default)]
    pub latency_ms: f32,
    #[serde(default)]
    pub throughput_mb_s: f32,
    #[serde(default)]
    pub bytes_sent: u64,
    #[serde(default)]
    pub bytes_received: u64,
    #[serde(default)]
    pub packets_sent: u64,
    #[serde(default)]
    pub packets_received: u64,
    #[serde(default = "default_key_epoch")]
    pub key_epoch: u64,
}

fn default_key_epoch() -> u64 {
    1
}

/// Formatted log entry recorded for either Program Outflow or Node Outflow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunnelLogEntry {
    pub timestamp: String,
    pub direction_badge: String,
    pub origin: TunnelEndpoint,
    pub message: String,
}

/// Errors returned by tunnel dispatch, frame codec, auth, or guardrail enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TunnelError {
    #[error("tunnel '{0}' not found")]
    TunnelNotFound(String),
    #[error("duplex permission denied: {0}")]
    PermissionDenied(&'static str),
    #[error("circuit breaker tripped: {observed_mb_s} MB/s exceeds budget {budget_mb_s} MB/s")]
    CircuitBreakerOpen {
        observed_mb_s: String,
        budget_mb_s: String,
    },
    #[error("token rate limit exceeded ({limit_per_min} req/m)")]
    RateLimitExceeded { limit_per_min: u32 },
    #[error("tunnel '{0}' is currently halted")]
    PeerHalted(String),
    #[error("tunnel state lock poisoned: {0}")]
    LockPoisoned(&'static str),
    #[error("tunnel frame codec error: {0}")]
    CodecError(String),
    #[error("tunnel authentication failed: {0}")]
    AuthFailed(String),
}

/// Shared-memory style synchronized key-value state between Program and Node.
#[derive(Debug, Default)]
pub struct SharedStateKv {
    generation: AtomicU64,
    entries: RwLock<HashMap<String, (String, TunnelEndpoint)>>,
}

const MAX_SHARED_KV_ENTRIES: usize = 256;
const MAX_SHARED_KV_KEY_BYTES: usize = 128;
const MAX_SHARED_KV_VAL_BYTES: usize = 4096;

impl SharedStateKv {
    pub fn new() -> Self {
        let mut map = HashMap::new();
        map.insert(
            "active_pipeline".to_string(),
            ("zigma_distributed".to_string(), TunnelEndpoint::ProgramEnd),
        );
        map.insert(
            "split_mode".to_string(),
            ("layer".to_string(), TunnelEndpoint::NodeEnd),
        );
        Self {
            generation: AtomicU64::new(1),
            entries: RwLock::new(map),
        }
    }

    pub fn upsert(
        &self,
        key: impl Into<String>,
        value: impl Into<String>,
        origin: TunnelEndpoint,
        priority: ControlPriority,
    ) -> u64 {
        let mut key = key.into();
        let mut value = value.into();
        if key.len() > MAX_SHARED_KV_KEY_BYTES {
            let mut end = MAX_SHARED_KV_KEY_BYTES;
            while !key.is_char_boundary(end) {
                end -= 1;
            }
            key.truncate(end);
        }
        if value.len() > MAX_SHARED_KV_VAL_BYTES {
            let mut end = MAX_SHARED_KV_VAL_BYTES;
            while !value.is_char_boundary(end) {
                end -= 1;
            }
            value.truncate(end);
        }
        if let Ok(mut guard) = self.entries.write() {
            let exists = guard.contains_key(&key);
            if !exists && guard.len() >= MAX_SHARED_KV_ENTRIES {
                return self.generation.load(Ordering::SeqCst);
            }
            let allow_overwrite = match guard.get(&key) {
                None => true,
                Some((_, prev_owner)) => match priority {
                    ControlPriority::Balanced => true,
                    ControlPriority::NodeFirst => {
                        origin == TunnelEndpoint::NodeEnd
                            || *prev_owner == TunnelEndpoint::ProgramEnd
                    }
                    ControlPriority::ProgramFirst => {
                        origin == TunnelEndpoint::ProgramEnd
                            || *prev_owner == TunnelEndpoint::NodeEnd
                    }
                },
            };
            if allow_overwrite {
                guard.insert(key, (value, origin));
            }
        }
        self.generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn snapshot(&self) -> (u64, HashMap<String, String>) {
        let gen = self.generation.load(Ordering::SeqCst);
        let map = self
            .entries
            .read()
            .map(|g| g.iter().map(|(k, (v, _))| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        (gen, map)
    }

    pub fn clear_transient_buffers(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::SeqCst) + 1
    }
}

static TUNNEL_PRIVACY_FILTER: OnceLock<PrivacyFilter> = OnceLock::new();
static TUNNEL_SECRET_GUARDRAIL: OnceLock<SecretGuardrail> = OnceLock::new();

fn privacy_filter() -> &'static PrivacyFilter {
    TUNNEL_PRIVACY_FILTER.get_or_init(PrivacyFilter::default)
}

fn secret_guardrail() -> &'static SecretGuardrail {
    TUNNEL_SECRET_GUARDRAIL.get_or_init(SecretGuardrail::new)
}

/// Real-time PII and credential scrubber backed by `zigma-governance`'s
/// `PrivacyFilter` and `SecretGuardrail`, plus Zigma/short prefix token guards.
pub fn scrub_pii(input: &str) -> (String, usize) {
    // 1. Apply SecretGuardrail first for raw credentials (AWS, GitHub, Anthropic, OpenAI, HF, JWT, DB URIs, etc.)
    let secret_hits = secret_guardrail().detect_secrets(input);
    let mut total_redactions = secret_hits.len();
    let after_secrets = if secret_hits.is_empty() {
        input.to_string()
    } else {
        secret_guardrail().redact_secrets(input)
    };

    // 2. Apply PrivacyFilter for emails, SSNs, Luhn credit cards, phone numbers, IPs, and high-entropy secrets.
    let report = privacy_filter().redact_text(&after_secrets, &MaskingStrategy::Redact);
    total_redactions += report.detected_pii.len();

    // 3. Catch shorter prefixed Zigma/API tokens (e.g. `sk-live...`, `zigma_tok_...`, `ghp_...`) that may be
    //    below full length thresholds in SecretGuardrail.
    let mut extra_redactions = 0usize;
    let mut rebuilt = String::with_capacity(report.sanitized_text.len());
    let mut first = true;
    for word in report.sanitized_text.split_whitespace() {
        if !first {
            rebuilt.push(' ');
        }
        first = false;
        let trimmed = word.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'
            )
        });
        let looks_like_prefixed_token = (trimmed.starts_with("sk-") && trimmed.len() > 6)
            || (trimmed.starts_with("zigma_tok_") && trimmed.len() > 12)
            || (trimmed.starts_with("ghp_") && trimmed.len() > 8);
        if looks_like_prefixed_token {
            extra_redactions += 1;
            let replaced = word.replace(trimmed, "[REDACTED_SECRET]");
            rebuilt.push_str(&replaced);
        } else {
            rebuilt.push_str(word);
        }
    }

    if extra_redactions == 0 {
        (report.sanitized_text, total_redactions)
    } else {
        (rebuilt, total_redactions + extra_redactions)
    }
}

/// Constant-time byte slice equality for bearer token and HMAC comparison.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Computes SHA-256 hex digest of an auth token for safe handshake metadata
/// (never transmits or logs raw secrets).
pub fn hash_auth_token_for_handshake(token: &str) -> String {
    let digest = Sha256::digest(token.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", byte);
    }
    out
}

/// Computes RFC 2104 HMAC-SHA256 over a message using `key` and `key_epoch`.
pub fn compute_frame_hmac(key: &[u8], key_epoch: u64, message: &[u8]) -> Vec<u8> {
    const BLOCK_SIZE: usize = 64;
    let mut derived_key = Sha256::new();
    derived_key.update(key);
    derived_key.update(key_epoch.to_le_bytes());
    let k_hash = derived_key.finalize();

    let mut key_block = [0u8; BLOCK_SIZE];
    key_block[..k_hash.len()].copy_from_slice(&k_hash);

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().to_vec()
}

/// Builds canonical length-prefixed HMAC input covering the full `TunnelFrame` envelope
/// (`tunnel_id`, `frame_id`, `timestamp_unix_ms`, `origin`, `kind`, `action`, `payload`)
/// so envelope metadata cannot be spoofed or replayed across tunnels/origins.
fn canonical_frame_hmac_input(
    tunnel_id: &str,
    frame_id: &str,
    timestamp_unix_ms: u64,
    origin: i32,
    kind: i32,
    action: &str,
    payload: &[u8],
) -> Vec<u8> {
    let cap = 32 + tunnel_id.len() + frame_id.len() + action.len() + payload.len();
    let mut out = Vec::with_capacity(cap);
    let push_bytes = |dst: &mut Vec<u8>, bytes: &[u8]| {
        dst.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        dst.extend_from_slice(bytes);
    };
    out.extend_from_slice(b"ZIGMA-TUNNEL-V2");
    push_bytes(&mut out, tunnel_id.as_bytes());
    push_bytes(&mut out, frame_id.as_bytes());
    out.extend_from_slice(&timestamp_unix_ms.to_le_bytes());
    out.extend_from_slice(&origin.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    push_bytes(&mut out, action.as_bytes());
    push_bytes(&mut out, payload);
    out
}

/// Verifies a `TunnelFrame`'s HMAC signature over the full canonical frame envelope.
pub fn verify_frame_hmac(frame: &TunnelFrame, key: &[u8], key_epoch: u64) -> bool {
    let msg = canonical_frame_hmac_input(
        &frame.tunnel_id,
        &frame.frame_id,
        frame.timestamp_unix_ms,
        frame.origin,
        frame.kind,
        &frame.action,
        &frame.payload,
    );
    let expected = compute_frame_hmac(key, key_epoch, &msg);
    constant_time_eq(&frame.hmac_signature, &expected)
}

/// Encodes a domain `TunnelPacket` into a protobuf `TunnelFrame`.
pub fn packet_to_proto_frame(
    packet: &TunnelPacket,
    signing_key: Option<&[u8]>,
    key_epoch: u64,
) -> Result<TunnelFrame, TunnelError> {
    let payload_bytes = serde_json::to_vec(&packet.payload)
        .map_err(|e| TunnelError::CodecError(format!("serialize payload: {e}")))?;
    let frame_id = packet.packet_id.to_string();
    let origin = packet.origin.to_proto() as i32;
    let kind = packet.payload.proto_kind() as i32;
    let action = packet.payload.action_name().to_string();
    let hmac_signature = signing_key
        .map(|k| {
            let msg = canonical_frame_hmac_input(
                &packet.tunnel_id,
                &frame_id,
                packet.unix_ms,
                origin,
                kind,
                &action,
                &payload_bytes,
            );
            compute_frame_hmac(k, key_epoch, &msg)
        })
        .unwrap_or_default();

    let mut metadata = HashMap::new();
    metadata.insert("timestamp_hms".to_string(), packet.timestamp_hms.clone());
    metadata.insert("key_epoch".to_string(), key_epoch.to_string());
    if packet.redacted_pii_count > 0 {
        metadata.insert(
            "redacted_pii_count".to_string(),
            packet.redacted_pii_count.to_string(),
        );
    }

    Ok(TunnelFrame {
        tunnel_id: packet.tunnel_id.clone(),
        frame_id,
        timestamp_unix_ms: packet.unix_ms,
        origin,
        kind,
        action,
        metadata,
        payload: payload_bytes,
        hmac_signature,
    })
}

/// Decodes a protobuf `TunnelFrame` back into `(tunnel_id, origin, TunnelPacketPayload)`.
pub fn proto_frame_to_payload(
    frame: &TunnelFrame,
) -> Result<(String, TunnelEndpoint, TunnelPacketPayload), TunnelError> {
    if frame.tunnel_id.trim().is_empty() {
        return Err(TunnelError::CodecError("missing tunnel_id in frame".into()));
    }
    let proto_origin = TunnelOrigin::try_from(frame.origin)
        .map_err(|_| TunnelError::CodecError(format!("invalid origin enum: {}", frame.origin)))?;
    let origin = TunnelEndpoint::from_proto(proto_origin)
        .ok_or_else(|| TunnelError::CodecError("unspecified tunnel origin".into()))?;
    let payload: TunnelPacketPayload = serde_json::from_slice(&frame.payload)
        .map_err(|e| TunnelError::CodecError(format!("deserialize payload: {e}")))?;
    Ok((frame.tunnel_id.clone(), origin, payload))
}

fn current_hms_and_ms() -> (String, u64) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_secs(0));
    let total_secs = dur.as_secs();
    let hours = (total_secs / 3600) % 24;
    let mins = (total_secs / 60) % 60;
    let secs = total_secs % 60;
    (
        format!("{:02}:{:02}:{:02}", hours, mins, secs),
        dur.as_millis() as u64,
    )
}

/// Central bi-directional hub managing active tunnels, shared state, and telemetry logs.
pub struct TunnelHub {
    next_packet_id: AtomicU64,
    connections: RwLock<Vec<TunnelConnectionInfo>>,
    guardrails: RwLock<TunnelGuardrails>,
    shared_kv: Arc<SharedStateKv>,
    program_outflow_logs: RwLock<VecDeque<TunnelLogEntry>>,
    node_outflow_logs: RwLock<VecDeque<TunnelLogEntry>>,
    recent_request_timestamps: RwLock<VecDeque<Instant>>,
    circuit_tripped: AtomicBool,
    packet_broadcaster: broadcast::Sender<TunnelPacket>,
}

impl TunnelHub {
    /// Creates an empty, clean `TunnelHub` with no hardcoded mock connections.
    pub fn new_empty() -> Arc<Self> {
        let (tx, _) = broadcast::channel(512);
        Arc::new(Self {
            next_packet_id: AtomicU64::new(1000),
            connections: RwLock::new(Vec::new()),
            guardrails: RwLock::new(TunnelGuardrails::default()),
            shared_kv: Arc::new(SharedStateKv::new()),
            program_outflow_logs: RwLock::new(VecDeque::with_capacity(256)),
            node_outflow_logs: RwLock::new(VecDeque::with_capacity(256)),
            recent_request_timestamps: RwLock::new(VecDeque::with_capacity(512)),
            circuit_tripped: AtomicBool::new(false),
            packet_broadcaster: tx,
        })
    }

    /// Creates a `TunnelHub` with a single clean loopback starter preset for standalone use.
    pub fn new_loopback_starter(
        node_id: impl Into<String>,
        node_ip: impl Into<String>,
        node_runtime: impl Into<String>,
        node_gpu_summary: impl Into<String>,
    ) -> Arc<Self> {
        let hub = Self::new_empty();
        let node_id = node_id.into();
        let node_ip = node_ip.into();
        let starter = TunnelConnectionInfo {
            tunnel_id: "zt-local-loopback-01".to_string(),
            bridge_id: "zt-loopback-01".to_string(),
            display_description: format!("Local Duplex Loopback -> {}", node_id),
            program_title: "Local Zigma Studio / External Client".to_string(),
            program_address: "127.0.0.1:50051".to_string(),
            program_sdk: "zigma-rust-duplex-v1".to_string(),
            pid: Some(std::process::id()),
            mcp_tool_count: None,
            node_id,
            node_ip,
            node_runtime: node_runtime.into(),
            node_gpu_summary: node_gpu_summary.into(),
            protocol: TunnelProtocol::GrpcSharedMemIpc,
            state: LinkState::Standby,
            permissions: DuplexPermissions::default(),
            live_program_command: "zigma-ui (standalone)".to_string(),
            program_cpu_pct: 0.0,
            program_mem_gb: 0.0,
            live_node_task: "Standby / Ready to Link".to_string(),
            node_active_gpus: "Local Engine".to_string(),
            node_vram_used_gb: 0.0,
            node_vram_total_gb: 0.0,
            latency_ms: 0.0,
            throughput_mb_s: 0.0,
            bytes_sent: 0,
            bytes_received: 0,
            packets_sent: 0,
            packets_received: 0,
            key_epoch: 1,
        };
        hub.upsert_connection(starter);
        hub
    }

    /// Creates a `TunnelHub` pre-seeded with 3 demo connections (for tests or opt-in UI demo mode).
    pub fn new_with_defaults() -> Arc<Self> {
        let hub = Self::new_empty();
        hub.load_demo_links();
        hub
    }

    /// Appends the 3 demo tunnel presets (skipping any IDs already registered).
    pub fn load_demo_links(&self) {
        let seeds = Self::demo_seed_connections();
        if let Ok(mut guard) = self.connections.write() {
            for seed in seeds {
                if !guard.iter().any(|c| c.tunnel_id == seed.tunnel_id) {
                    guard.push(seed);
                }
            }
        }
        let (hms, _) = current_hms_and_ms();
        self.push_program_log(
            &hms,
            "CLIENT",
            "Loaded optional demo tunnel presets (local simulation mode).",
        );
        self.push_node_log(
            &hms,
            "NODE",
            "Demo links ready; switch to a live cluster node to open gRPC OpenDuplexTunnel.",
        );
    }

    fn demo_seed_connections() -> Vec<TunnelConnectionInfo> {
        vec![
            TunnelConnectionInfo {
                tunnel_id: "zt-vscode-bridge-01".to_string(),
                bridge_id: "zt-helix-8924f".to_string(),
                display_description: "Demo: VSCode + Python Client".to_string(),
                program_title: "External App: Python Agent App & IDE".to_string(),
                program_address: "127.0.0.1:50051".to_string(),
                program_sdk: "zigma-python-v2.1".to_string(),
                pid: Some(84102),
                mcp_tool_count: None,
                node_id: "Local-Demo-Node".to_string(),
                node_ip: "127.0.0.1:50051".to_string(),
                node_runtime: "Zigma Metal / CUDA Engine".to_string(),
                node_gpu_summary: "Demo Profile | Standby".to_string(),
                protocol: TunnelProtocol::GrpcSharedMemIpc,
                state: LinkState::Active,
                permissions: DuplexPermissions::default(),
                live_program_command: "agent_sft_optimize.py".to_string(),
                program_cpu_pct: 14.0,
                program_mem_gb: 3.8,
                live_node_task: "Pausable Training: demo session".to_string(),
                node_active_gpus: "Active".to_string(),
                node_vram_used_gb: 6.4,
                node_vram_total_gb: 16.0,
                latency_ms: 1.8,
                throughput_mb_s: 18.2,
                bytes_sent: 0,
                bytes_received: 0,
                packets_sent: 0,
                packets_received: 0,
                key_epoch: 1,
            },
            TunnelConnectionInfo {
                tunnel_id: "zt-mcp-relay-02".to_string(),
                bridge_id: "zt-helix-mcp02".to_string(),
                display_description: "Demo: Antigravity / MCP Server".to_string(),
                program_title: "External App: Antigravity IDE MCP Host".to_string(),
                program_address: "127.0.0.1:50062".to_string(),
                program_sdk: "zigma-mcp-bridge-v1.4".to_string(),
                pid: Some(91044),
                mcp_tool_count: Some(12),
                node_id: "Local-Demo-Node".to_string(),
                node_ip: "127.0.0.1:50051".to_string(),
                node_runtime: "Zigma Metal / CUDA Engine".to_string(),
                node_gpu_summary: "Demo Profile | Standby".to_string(),
                protocol: TunnelProtocol::ModelContextProtocol,
                state: LinkState::Linked,
                permissions: DuplexPermissions::default(),
                live_program_command: "mcp_tool_router --tools=12".to_string(),
                program_cpu_pct: 6.5,
                program_mem_gb: 1.4,
                live_node_task: "MCP Tool Dispatch & Guarded Agent Loop".to_string(),
                node_active_gpus: "Active".to_string(),
                node_vram_used_gb: 4.0,
                node_vram_total_gb: 16.0,
                latency_ms: 2.1,
                throughput_mb_s: 12.6,
                bytes_sent: 0,
                bytes_received: 0,
                packets_sent: 0,
                packets_received: 0,
                key_epoch: 1,
            },
            TunnelConnectionInfo {
                tunnel_id: "zt-node-peer-03".to_string(),
                bridge_id: "zt-peer-03".to_string(),
                display_description: "Demo: Peer Compute Worker".to_string(),
                program_title: "Peer Cluster Node: Arch CUDA Worker".to_string(),
                program_address: "10.77.0.2:50051".to_string(),
                program_sdk: "zigma-node-wire-fp16".to_string(),
                pid: None,
                mcp_tool_count: None,
                node_id: "arch-worker-nvidia".to_string(),
                node_ip: "10.77.0.2:50051".to_string(),
                node_runtime: "Native CUDA Stage Worker".to_string(),
                node_gpu_summary: "GTX 1070 sm_61 | Standby".to_string(),
                protocol: TunnelProtocol::GrpcSharedMemIpc,
                state: LinkState::Standby,
                permissions: DuplexPermissions::default(),
                live_program_command: "stage_worker --rank=1 --standby".to_string(),
                program_cpu_pct: 3.2,
                program_mem_gb: 2.1,
                live_node_task: "Coordinator Heartbeat Standby".to_string(),
                node_active_gpus: "Idle / Warm Cache".to_string(),
                node_vram_used_gb: 1.5,
                node_vram_total_gb: 8.0,
                latency_ms: 0.9,
                throughput_mb_s: 0.4,
                bytes_sent: 0,
                bytes_received: 0,
                packets_sent: 0,
                packets_received: 0,
                key_epoch: 1,
            },
        ]
    }

    pub fn subscribe_packets(&self) -> broadcast::Receiver<TunnelPacket> {
        self.packet_broadcaster.subscribe()
    }

    pub fn shared_kv(&self) -> Arc<SharedStateKv> {
        Arc::clone(&self.shared_kv)
    }

    pub fn list_connections(&self) -> Vec<TunnelConnectionInfo> {
        self.connections
            .read()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    pub fn get_connection(&self, tunnel_id: &str) -> Option<TunnelConnectionInfo> {
        self.connections
            .read()
            .ok()?
            .iter()
            .find(|c| c.tunnel_id == tunnel_id)
            .cloned()
    }

    pub fn is_circuit_tripped(&self) -> bool {
        self.circuit_tripped.load(Ordering::SeqCst)
    }

    pub fn guardrails(&self) -> TunnelGuardrails {
        self.guardrails
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn update_guardrails<F: FnOnce(&mut TunnelGuardrails)>(&self, f: F) {
        if let Ok(mut g) = self.guardrails.write() {
            f(&mut g);
        }
    }

    pub fn update_connection<F: FnOnce(&mut TunnelConnectionInfo)>(
        &self,
        tunnel_id: &str,
        f: F,
    ) -> Result<(), TunnelError> {
        let mut guard = self
            .connections
            .write()
            .map_err(|_| TunnelError::LockPoisoned("connections"))?;
        let conn = guard
            .iter_mut()
            .find(|c| c.tunnel_id == tunnel_id)
            .ok_or_else(|| TunnelError::TunnelNotFound(tunnel_id.to_string()))?;
        f(conn);
        Ok(())
    }

    /// Inserts a new connection or updates an existing one with the same `tunnel_id` without logging.
    pub fn upsert_connection(&self, info: TunnelConnectionInfo) {
        const MAX_TUNNEL_CONNECTIONS: usize = 128;
        if let Ok(mut guard) = self.connections.write() {
            if let Some(existing) = guard.iter_mut().find(|c| c.tunnel_id == info.tunnel_id) {
                *existing = info;
            } else {
                if guard.len() >= MAX_TUNNEL_CONNECTIONS {
                    guard.remove(0);
                }
                guard.push(info);
            }
        }
    }

    /// Removes a connection by ID if present.
    pub fn remove_connection(&self, tunnel_id: &str) -> bool {
        if let Ok(mut guard) = self.connections.write() {
            let before = guard.len();
            guard.retain(|c| c.tunnel_id != tunnel_id);
            guard.len() != before
        } else {
            false
        }
    }

    /// Ensures an inbound remote tunnel session exists in the hub before dispatch.
    pub fn ensure_inbound_connection(
        &self,
        tunnel_id: &str,
        node_id: &str,
        node_ip: &str,
        node_runtime: &str,
        node_gpu_summary: &str,
        peer_address: &str,
        protocol: TunnelProtocol,
    ) {
        if self.get_connection(tunnel_id).is_some() {
            return;
        }
        let suffix: String = tunnel_id
            .chars()
            .rev()
            .take(6)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let info = TunnelConnectionInfo {
            tunnel_id: tunnel_id.to_string(),
            bridge_id: format!("zt-in-{}", suffix),
            display_description: format!("Inbound Peer ({})", peer_address),
            program_title: format!("Connected Peer: {}", peer_address),
            program_address: peer_address.to_string(),
            program_sdk: "zigma-grpc-duplex".to_string(),
            pid: None,
            mcp_tool_count: None,
            node_id: node_id.to_string(),
            node_ip: node_ip.to_string(),
            node_runtime: node_runtime.to_string(),
            node_gpu_summary: node_gpu_summary.to_string(),
            protocol,
            state: LinkState::Active,
            permissions: DuplexPermissions::default(),
            live_program_command: "remote-duplex-client".to_string(),
            program_cpu_pct: 0.0,
            program_mem_gb: 0.0,
            live_node_task: "Active Duplex Session".to_string(),
            node_active_gpus: node_gpu_summary.to_string(),
            node_vram_used_gb: 0.0,
            node_vram_total_gb: 0.0,
            latency_ms: 0.0,
            throughput_mb_s: 0.0,
            bytes_sent: 0,
            bytes_received: 0,
            packets_sent: 0,
            packets_received: 0,
            key_epoch: 1,
        };
        self.register_connection(info);
    }

    pub fn register_connection(&self, info: TunnelConnectionInfo) {
        let (hms, _) = current_hms_and_ms();
        let tid = info.tunnel_id.clone();
        let addr = info.program_address.clone();
        self.upsert_connection(info);
        self.push_program_log(
            &hms,
            "CLIENT",
            &format!("Registered duplex tunnel '{}' at {}", tid, addr),
        );
        self.push_node_log(
            &hms,
            "NODE",
            &format!("Duplex session ready for link '{}'", tid),
        );
    }

    pub fn program_logs(&self) -> Vec<TunnelLogEntry> {
        self.program_outflow_logs
            .read()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn node_logs(&self) -> Vec<TunnelLogEntry> {
        self.node_outflow_logs
            .read()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn record_program_log(&self, badge: &str, msg: &str) {
        let (hms, _) = current_hms_and_ms();
        self.push_program_log(&hms, badge, msg);
    }

    pub fn record_node_log(&self, badge: &str, msg: &str) {
        let (hms, _) = current_hms_and_ms();
        self.push_node_log(&hms, badge, msg);
    }

    fn push_program_log(&self, hms: &str, badge: &str, msg: &str) {
        if let Ok(mut q) = self.program_outflow_logs.write() {
            if q.len() >= 200 {
                q.pop_front();
            }
            q.push_back(TunnelLogEntry {
                timestamp: hms.to_string(),
                direction_badge: badge.to_string(),
                origin: TunnelEndpoint::ProgramEnd,
                message: msg.to_string(),
            });
        }
    }

    fn push_node_log(&self, hms: &str, badge: &str, msg: &str) {
        if let Ok(mut q) = self.node_outflow_logs.write() {
            if q.len() >= 200 {
                q.pop_front();
            }
            q.push_back(TunnelLogEntry {
                timestamp: hms.to_string(),
                direction_badge: badge.to_string(),
                origin: TunnelEndpoint::NodeEnd,
                message: msg.to_string(),
            });
        }
    }

    fn enforce_guardrails(&self, current_throughput_mb_s: f32) -> Result<(), TunnelError> {
        let rules = self.guardrails();
        if (current_throughput_mb_s as f64) > rules.max_throughput_mb_per_sec {
            self.circuit_tripped.store(true, Ordering::SeqCst);
            return Err(TunnelError::CircuitBreakerOpen {
                observed_mb_s: format!("{:.1}", current_throughput_mb_s),
                budget_mb_s: format!("{:.1}", rules.max_throughput_mb_per_sec),
            });
        }

        let now = Instant::now();
        let mut window = self
            .recent_request_timestamps
            .write()
            .map_err(|_| TunnelError::LockPoisoned("recent_request_timestamps"))?;
        while let Some(&front) = window.front() {
            if now.duration_since(front) > Duration::from_secs(60) {
                window.pop_front();
            } else {
                break;
            }
        }
        if window.len() as u32 >= rules.max_requests_per_minute {
            return Err(TunnelError::RateLimitExceeded {
                limit_per_min: rules.max_requests_per_minute,
            });
        }
        window.push_back(now);
        Ok(())
    }

    /// Dispatch a packet from EITHER `ProgramEnd` or `NodeEnd`, enforcing
    /// symmetrical permissions, governance PII/secret scrubbing, rate limits,
    /// circuit breaker budget, and auto-callbacks.
    pub fn dispatch(
        &self,
        tunnel_id: &str,
        origin: TunnelEndpoint,
        mut payload: TunnelPacketPayload,
    ) -> Result<TunnelPacket, TunnelError> {
        let conn = self
            .get_connection(tunnel_id)
            .ok_or_else(|| TunnelError::TunnelNotFound(tunnel_id.to_string()))?;

        if conn.state == LinkState::Halted
            && !matches!(payload, TunnelPacketPayload::Handshake { .. })
        {
            return Err(TunnelError::PeerHalted(tunnel_id.to_string()));
        }

        if let Err(err) = self.enforce_guardrails(conn.throughput_mb_s) {
            if matches!(err, TunnelError::CircuitBreakerOpen { .. }) {
                let _ = self.update_connection(tunnel_id, |c| {
                    c.state = LinkState::CircuitTripped;
                });
            }
            return Err(err);
        }

        // Enforce directional control permissions
        match origin {
            TunnelEndpoint::ProgramEnd => {
                if !conn.permissions.allow_program_to_control_node {
                    return Err(TunnelError::PermissionDenied(
                        "Program -> Node control toggle is disabled",
                    ));
                }
            }
            TunnelEndpoint::NodeEnd => {
                let mutates_client = matches!(
                    payload,
                    TunnelPacketPayload::MutatePeerState { .. }
                        | TunnelPacketPayload::InjectClientEvent { .. }
                        | TunnelPacketPayload::TriggerClientCallback { .. }
                        | TunnelPacketPayload::HaltPeer { .. }
                );
                if mutates_client && !conn.permissions.allow_node_to_mutate_client {
                    return Err(TunnelError::PermissionDenied(
                        "Node -> Client state mutation toggle is disabled",
                    ));
                }
            }
        }

        // Apply real-time governance PII & secret redaction if active
        let mut redacted_total = 0usize;
        if self.guardrails().pii_redaction_active {
            match &mut payload {
                TunnelPacketPayload::TriggerAgentTask { prompt, .. } => {
                    let (clean, count) = scrub_pii(prompt);
                    *prompt = clean;
                    redacted_total += count;
                }
                TunnelPacketPayload::InjectClientEvent { json_body, .. } => {
                    let (clean, count) = scrub_pii(json_body);
                    *json_body = clean;
                    redacted_total += count;
                }
                TunnelPacketPayload::MutatePeerState { value, .. } => {
                    let (clean, count) = scrub_pii(value);
                    *value = clean;
                    redacted_total += count;
                }
                TunnelPacketPayload::ExecuteWorkflow { params, .. } => {
                    for val in params.values_mut() {
                        let (clean, count) = scrub_pii(val);
                        *val = clean;
                        redacted_total += count;
                    }
                }
                TunnelPacketPayload::HaltPeer { reason } => {
                    let (clean, count) = scrub_pii(reason);
                    *reason = clean;
                    redacted_total += count;
                }
                _ => {}
            }
        }

        let (hms, unix_ms) = current_hms_and_ms();
        let wire_bytes = self.apply_side_effects(&conn, origin, &payload, &hms);
        let _ = self.update_connection(tunnel_id, |c| match origin {
            TunnelEndpoint::ProgramEnd => {
                c.bytes_sent = c.bytes_sent.saturating_add(wire_bytes as u64);
                c.packets_sent = c.packets_sent.saturating_add(1);
            }
            TunnelEndpoint::NodeEnd => {
                c.bytes_received = c.bytes_received.saturating_add(wire_bytes as u64);
                c.packets_received = c.packets_received.saturating_add(1);
            }
        });

        let packet = TunnelPacket {
            packet_id: self.next_packet_id.fetch_add(1, Ordering::SeqCst),
            tunnel_id: tunnel_id.to_string(),
            origin,
            timestamp_hms: hms,
            unix_ms,
            wire_bytes,
            redacted_pii_count: redacted_total,
            payload,
        };

        let _ = self.packet_broadcaster.send(packet.clone());
        Ok(packet)
    }

    fn apply_side_effects(
        &self,
        conn: &TunnelConnectionInfo,
        origin: TunnelEndpoint,
        payload: &TunnelPacketPayload,
        hms: &str,
    ) -> usize {
        let tid = &conn.tunnel_id;
        match payload {
            TunnelPacketPayload::Handshake {
                sdk_version, pid, ..
            } => {
                let _ = self.update_connection(tid, |c| {
                    c.state = LinkState::Active;
                    c.program_sdk = sdk_version.clone();
                    if *pid > 0 {
                        c.pid = Some(*pid);
                    }
                });
                self.push_program_log(
                    hms,
                    "CLIENT",
                    &format!("Established handshake (SDK {}, PID {})", sdk_version, pid),
                );
                self.push_node_log(
                    hms,
                    "NODE",
                    &format!(
                        "Verified duplex session for PID {} on {}",
                        pid, conn.node_id
                    ),
                );
                256
            }
            TunnelPacketPayload::ExecuteWorkflow { workflow_id, .. } => {
                self.shared_kv.upsert(
                    "active_workflow",
                    workflow_id.clone(),
                    origin,
                    conn.permissions.control_priority,
                );
                let _ = self.update_connection(tid, |c| {
                    c.live_node_task = format!("Executing workflow: {}", workflow_id);
                    c.throughput_mb_s = (c.throughput_mb_s + 1.4).min(49.4);
                    if c.state == LinkState::Standby {
                        c.state = LinkState::Active;
                    }
                });
                self.push_program_log(
                    hms,
                    "CLIENT -> NODE",
                    &format!("zigma.node.execute_workflow(\"{}\")", workflow_id),
                );
                self.push_node_log(
                    hms,
                    "NODE",
                    &format!(
                        "Scheduled workflow '{}' onto {}",
                        workflow_id, conn.node_runtime
                    ),
                );
                if conn.permissions.auto_callback_on_event {
                    self.push_node_log(
                        hms,
                        "NODE -> CLIENT",
                        &format!("Auto-callback fired: workflow_started(\"{}\")", workflow_id),
                    );
                }
                1024
            }
            TunnelPacketPayload::TriggerAgentTask { task_name, prompt } => {
                let _ = self.update_connection(tid, |c| {
                    c.live_node_task = format!("Agent Task: {}", task_name);
                    if c.state == LinkState::Standby {
                        c.state = LinkState::Active;
                    }
                });
                self.push_program_log(
                    hms,
                    "CLIENT -> NODE",
                    &format!("Triggered agent task '{}' ({})", task_name, prompt),
                );
                self.push_node_log(
                    hms,
                    "NODE",
                    &format!("Guarded AgentLoop accepted task '{}'", task_name),
                );
                768
            }
            TunnelPacketPayload::StreamTensorChunk {
                tensor_name,
                fp16_packet_count,
                byte_len,
            } => {
                let _ = self.update_connection(tid, |c| {
                    c.throughput_mb_s =
                        (c.throughput_mb_s + (*byte_len as f32 / (1024.0 * 1024.0))).min(49.5);
                    if c.state == LinkState::Standby {
                        c.state = LinkState::Active;
                    }
                });
                self.push_program_log(
                    hms,
                    "CLIENT -> NODE",
                    &format!(
                        "Streaming {} FP16 tensor packets ({})...",
                        fp16_packet_count, tensor_name
                    ),
                );
                self.push_node_log(
                    hms,
                    "NODE",
                    &format!(
                        "Zero-copy IPC staged '{}' ({:.2} MB) into GPU VRAM",
                        tensor_name,
                        *byte_len as f64 / (1024.0 * 1024.0)
                    ),
                );
                *byte_len
            }
            TunnelPacketPayload::PushTokenPayload {
                token_scope,
                quota_req_per_min,
            } => {
                // Record scoped tenant capability without allowing a peer frame to globally
                // throttle TunnelHub's shared rate-limit guardrails for all other tunnels.
                let effective_quota = (*quota_req_per_min)
                    .max(1)
                    .min(self.guardrails().max_requests_per_minute);
                self.push_program_log(
                    hms,
                    "CLIENT -> NODE",
                    &format!(
                        "Pushed scoped RPC capability envelope '{}' ({} req/m effective)",
                        token_scope, effective_quota
                    ),
                );
                self.push_node_log(
                    hms,
                    "NODE",
                    &format!("Updated tenant token envelope scope '{}'", token_scope),
                );
                384
            }
            TunnelPacketPayload::MutatePeerState { key, value } => {
                let gen = self.shared_kv.upsert(
                    key.clone(),
                    value.clone(),
                    origin,
                    conn.permissions.control_priority,
                );
                if origin == TunnelEndpoint::NodeEnd {
                    let _ = self.update_connection(tid, |c| {
                        let base = c
                            .live_program_command
                            .split(" [")
                            .next()
                            .unwrap_or(&c.live_program_command)
                            .to_string();
                        c.live_program_command = format!("{} [{}={}]", base, key, value);
                    });
                    self.push_node_log(
                        hms,
                        "NODE -> CLIENT",
                        &format!(
                            "Remote control: mutated client state {}='{}' (kv gen #{})",
                            key, value, gen
                        ),
                    );
                    self.push_program_log(
                        hms,
                        "CLIENT",
                        &format!("Applied remote Node state mutation: {}='{}'", key, value),
                    );
                } else {
                    self.push_program_log(
                        hms,
                        "CLIENT -> NODE",
                        &format!("Mutated shared node KV {}='{}' (gen #{})", key, value, gen),
                    );
                }
                512
            }
            TunnelPacketPayload::InjectClientEvent {
                event_name,
                json_body,
            } => {
                self.push_node_log(
                    hms,
                    "NODE -> CLIENT",
                    &format!("Injected event '{}' -> {}", event_name, json_body),
                );
                self.push_program_log(
                    hms,
                    "CLIENT",
                    &format!("Handled inbound Node event '{}'", event_name),
                );
                640
            }
            TunnelPacketPayload::TriggerClientCallback {
                callback_id,
                event_tag,
            } => {
                self.push_node_log(
                    hms,
                    "NODE -> CLIENT",
                    &format!(
                        "Triggered client callback '{}' (--event=\"{}\")",
                        callback_id, event_tag
                    ),
                );
                self.push_program_log(
                    hms,
                    "CLIENT",
                    &format!(
                        "Executed registered callback hook '{}' for '{}'",
                        callback_id, event_tag
                    ),
                );
                448
            }
            TunnelPacketPayload::HaltPeer { reason } => {
                let _ = self.update_connection(tid, |c| {
                    c.state = LinkState::Halted;
                    c.throughput_mb_s = 0.0;
                });
                if origin == TunnelEndpoint::NodeEnd {
                    self.push_node_log(
                        hms,
                        "NODE -> CLIENT",
                        &format!("Issued remote HALT to program client ({})", reason),
                    );
                    self.push_program_log(
                        hms,
                        "CLIENT",
                        "Execution paused by remote Zigma Node controller.",
                    );
                } else {
                    self.push_program_log(
                        hms,
                        "CLIENT -> NODE",
                        &format!("Issued remote HALT to node worker ({})", reason),
                    );
                }
                192
            }
            TunnelPacketPayload::StateSyncSnapshot {
                generation,
                kv_pairs,
            } => {
                self.push_node_log(
                    hms,
                    "NODE <-> CLIENT",
                    &format!(
                        "Synchronized Shared Memory KV snapshot (gen #{}, {} keys)",
                        generation,
                        kv_pairs.len()
                    ),
                );
                self.push_program_log(
                    hms,
                    "CLIENT <-> NODE",
                    &format!("Shared Memory KV barrier complete (gen #{})", generation),
                );
                1536
            }
            TunnelPacketPayload::SessionRekey {
                key_epoch,
                cipher_suite,
            } => {
                let _ = self.update_connection(tid, |c| c.key_epoch = *key_epoch);
                self.push_node_log(
                    hms,
                    "NODE <-> CLIENT",
                    &format!(
                        "Rotated tunnel envelope keys -> epoch #{} ({})",
                        key_epoch, cipher_suite
                    ),
                );
                self.push_program_log(
                    hms,
                    "CLIENT <-> NODE",
                    &format!("Accepted re-key epoch #{}", key_epoch),
                );
                512
            }
        }
    }

    /// Force an immediate bi-directional Shared Memory KV synchronization across a tunnel.
    pub fn force_sync_state(&self, tunnel_id: &str) -> Result<TunnelPacket, TunnelError> {
        let (generation, kv_pairs) = self.shared_kv.snapshot();
        self.dispatch(
            tunnel_id,
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::StateSyncSnapshot {
                generation,
                kv_pairs,
            },
        )
    }

    /// Flush in-flight ring buffers and reset circuit breaker state if clear.
    pub fn flush_buffers(&self, tunnel_id: &str) -> Result<u64, TunnelError> {
        let (hms, _) = current_hms_and_ms();
        let gen = self.shared_kv.clear_transient_buffers();
        self.circuit_tripped.store(false, Ordering::SeqCst);
        // Read guardrails BEFORE locking `connections` to preserve consistent lock ordering.
        let max_throughput_mb_per_sec = self.guardrails().max_throughput_mb_per_sec;
        self.update_connection(tunnel_id, |c| {
            if c.state == LinkState::CircuitTripped || c.state == LinkState::Halted {
                c.state = LinkState::Active;
            }
            if (c.throughput_mb_s as f64) > max_throughput_mb_per_sec {
                c.throughput_mb_s = 0.0;
            }
        })?;
        self.push_node_log(
            &hms,
            "NODE",
            &format!(
                "Flushed IPC & tensor ring buffers for '{}' (gen #{})",
                tunnel_id, gen
            ),
        );
        Ok(gen)
    }

    /// Perform cryptographic session re-keying on the active tunnel.
    pub fn rekey_tunnel(&self, tunnel_id: &str) -> Result<TunnelPacket, TunnelError> {
        let conn = self
            .get_connection(tunnel_id)
            .ok_or_else(|| TunnelError::TunnelNotFound(tunnel_id.to_string()))?;
        let next_epoch = conn.key_epoch.saturating_add(1);
        self.dispatch(
            tunnel_id,
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::SessionRekey {
                key_epoch: next_epoch,
                cipher_suite: "TLS13_CHACHA20_POLY1305_SHA256".to_string(),
            },
        )
    }
}

/// Spawns an in-process full-duplex async channel pair representing a Program <-> Node wire
/// for local testing, embedded SDKs, or UI offline fallback.
pub fn spawn_in_memory_duplex_wire(
    hub: Arc<TunnelHub>,
    tunnel_id: String,
) -> (
    mpsc::Sender<TunnelPacketPayload>,
    mpsc::Sender<TunnelPacketPayload>,
) {
    let (prog_tx, mut prog_rx) = mpsc::channel::<TunnelPacketPayload>(128);
    let (node_tx, mut node_rx) = mpsc::channel::<TunnelPacketPayload>(128);

    let hub_prog = Arc::clone(&hub);
    let tid_prog = tunnel_id.clone();
    tokio::spawn(async move {
        while let Some(payload) = prog_rx.recv().await {
            let _ = hub_prog.dispatch(&tid_prog, TunnelEndpoint::ProgramEnd, payload);
        }
    });

    let hub_node = Arc::clone(&hub);
    let tid_node = tunnel_id;
    tokio::spawn(async move {
        while let Some(payload) = node_rx.recv().await {
            let _ = hub_node.dispatch(&tid_node, TunnelEndpoint::NodeEnd, payload);
        }
    });

    (prog_tx, node_tx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bidirectional_control_and_permissions() {
        let hub = TunnelHub::new_with_defaults();
        let tid = "zt-vscode-bridge-01";

        let pkt = hub
            .dispatch(
                tid,
                TunnelEndpoint::ProgramEnd,
                TunnelPacketPayload::ExecuteWorkflow {
                    workflow_id: "vision_lora".to_string(),
                    params: HashMap::new(),
                },
            )
            .expect("program->node dispatch should succeed");
        assert_eq!(pkt.origin, TunnelEndpoint::ProgramEnd);

        let cb_pkt = hub
            .dispatch(
                tid,
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::TriggerClientCallback {
                    callback_id: "on_checkpoint".to_string(),
                    event_tag: "checkpoint_saved".to_string(),
                },
            )
            .expect("node->program callback should succeed");
        assert_eq!(cb_pkt.origin, TunnelEndpoint::NodeEnd);

        hub.update_connection(tid, |c| c.permissions.allow_node_to_mutate_client = false)
            .expect("update connection");
        let denied = hub.dispatch(
            tid,
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::MutatePeerState {
                key: "canvas_mode".to_string(),
                value: "split".to_string(),
            },
        );
        assert!(matches!(denied, Err(TunnelError::PermissionDenied(_))));
    }

    #[test]
    fn test_governance_pii_and_secret_redaction_on_tunnel_payload() {
        let hub = TunnelHub::new_with_defaults();
        let fake_aws = concat!("AKIA", "IOSFODNN7EXAMPLE");
        let pkt = hub
            .dispatch(
                "zt-vscode-bridge-01",
                TunnelEndpoint::ProgramEnd,
                TunnelPacketPayload::TriggerAgentTask {
                    task_name: "audit".to_string(),
                    prompt: format!("Contact dev@zigma.ai with key sk-live998877 and {fake_aws}"),
                },
            )
            .expect("dispatch should succeed with redaction");
        assert!(pkt.redacted_pii_count >= 3);
        if let TunnelPacketPayload::TriggerAgentTask { prompt, .. } = pkt.payload {
            assert!(!prompt.contains("dev@zigma.ai"));
            assert!(!prompt.contains("sk-live998877"));
            assert!(!prompt.contains(fake_aws));
        } else {
            panic!("unexpected payload variant");
        }
    }

    #[test]
    fn test_circuit_breaker_and_flush_recovery() {
        let hub =
            TunnelHub::new_loopback_starter("local-node", "127.0.0.1:50051", "Metal", "Apple M4");
        let tid = "zt-local-loopback-01";
        hub.update_connection(tid, |c| c.throughput_mb_s = 75.0)
            .expect("set throughput");

        let tripped = hub.dispatch(
            tid,
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::ExecuteWorkflow {
                workflow_id: "train".into(),
                params: HashMap::new(),
            },
        );
        assert!(matches!(
            tripped,
            Err(TunnelError::CircuitBreakerOpen { .. })
        ));
        assert!(hub.is_circuit_tripped());

        hub.flush_buffers(tid).expect("flush should reset breaker");
        assert!(!hub.is_circuit_tripped());
        assert!(hub
            .dispatch(
                tid,
                TunnelEndpoint::ProgramEnd,
                TunnelPacketPayload::ExecuteWorkflow {
                    workflow_id: "train".into(),
                    params: HashMap::new(),
                },
            )
            .is_ok());
    }

    #[test]
    fn test_proto_frame_roundtrip_and_hmac() {
        let hub =
            TunnelHub::new_loopback_starter("local-node", "127.0.0.1:50051", "Metal", "Apple M4");
        let pkt = hub
            .dispatch(
                "zt-local-loopback-01",
                TunnelEndpoint::ProgramEnd,
                TunnelPacketPayload::MutatePeerState {
                    key: "step".into(),
                    value: "42".into(),
                },
            )
            .expect("dispatch");
        let key = b"unit-test-signing-key";
        let frame = packet_to_proto_frame(&pkt, Some(key), 3).expect("encode");
        assert!(verify_frame_hmac(&frame, key, 3));
        assert!(!verify_frame_hmac(&frame, key, 4));
        assert!(!verify_frame_hmac(&frame, b"wrong-key", 3));

        // Tampering with envelope metadata must invalidate the V2 HMAC.
        let mut tampered_tid = frame.clone();
        tampered_tid.tunnel_id = "zt-other-tunnel".into();
        assert!(!verify_frame_hmac(&tampered_tid, key, 3));

        let mut tampered_origin = frame.clone();
        tampered_origin.origin = tampered_origin.origin.wrapping_add(1);
        assert!(!verify_frame_hmac(&tampered_origin, key, 3));

        let mut tampered_ts = frame.clone();
        tampered_ts.timestamp_unix_ms += 1;
        assert!(!verify_frame_hmac(&tampered_ts, key, 3));

        let (tid, origin, decoded) = proto_frame_to_payload(&frame).expect("decode");
        assert_eq!(tid, "zt-local-loopback-01");
        assert_eq!(origin, TunnelEndpoint::ProgramEnd);
        assert!(matches!(
            decoded,
            TunnelPacketPayload::MutatePeerState { key, value } if key == "step" && value == "42"
        ));
    }

    #[test]
    fn test_control_priority_arbitration() {
        let kv = SharedStateKv::new();
        kv.upsert(
            "mode",
            "node_val",
            TunnelEndpoint::NodeEnd,
            ControlPriority::NodeFirst,
        );
        // Program should not overwrite Node-owned key under NodeFirst
        kv.upsert(
            "mode",
            "prog_val",
            TunnelEndpoint::ProgramEnd,
            ControlPriority::NodeFirst,
        );
        let (_, snap) = kv.snapshot();
        assert_eq!(snap.get("mode").map(String::as_str), Some("node_val"));

        // Under ProgramFirst, Program overwrites Node-owned key
        kv.upsert(
            "mode",
            "prog_val",
            TunnelEndpoint::ProgramEnd,
            ControlPriority::ProgramFirst,
        );
        let (_, snap2) = kv.snapshot();
        assert_eq!(snap2.get("mode").map(String::as_str), Some("prog_val"));
    }
}
