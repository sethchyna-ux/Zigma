//! UI Bridge for the Bi-Directional Node Tunnel & Program Linker.
//!
//! Connects the immediate-mode `egui` view (`views::tunnel`) with `zigma_core::tunnel::TunnelHub`
//! AND a live async Tonic `ZigmaTunnelServiceClient::open_duplex_tunnel` client.
//!
//! Behavior:
//! - Populates selectable nodes and default tunnel entries from real configured
//!   `UiState.cluster_nodes` (plus any persisted custom links). When zero cluster nodes
//!   exist, creates a single clean loopback starter preset (`127.0.0.1:50051`) and offers
//!   an opt-in "Load Demo Links" action.
//! - When connected to a live `zigma-node` gRPC endpoint, transmits signed `TunnelFrame`s
//!   with `ZIGMA_RPC_TOKEN` bearer auth and ingests inbound `Node -> Program` frames.
//! - When offline or standalone, seamlessly falls back to the in-process `TunnelHub`.

use std::collections::HashMap;
use std::sync::{mpsc as std_mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use futures::stream;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc as tokio_mpsc;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, ClientTlsConfig, Endpoint};
use tonic::Request;
use zigma_core::tunnel::{
    hash_auth_token_for_handshake, packet_to_proto_frame, proto_frame_to_payload,
    verify_frame_hmac, ControlPriority, DuplexPermissions, LinkState, TunnelConnectionInfo,
    TunnelEndpoint, TunnelGuardrails, TunnelHub, TunnelLogEntry, TunnelPacketPayload,
    TunnelProtocol,
};
use zigma_core::zgeneration::zigma_tunnel_service_client::ZigmaTunnelServiceClient;
use zigma_core::zgeneration::TunnelFrame;

use crate::state::ClusterNodeEntry;

static TUNNEL_RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();

fn tunnel_runtime() -> Result<&'static tokio::runtime::Runtime, String> {
    let res = TUNNEL_RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("zigma-ui-tunnel")
            .enable_all()
            .build()
            .map_err(|e| format!("failed to start tunnel async runtime: {e}"))
    });
    match res {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(msg.clone()),
    }
}

/// Persisted user-defined tunnel links and guardrail overrides stored in `PersistedWorkspaceState`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PersistedTunnelState {
    #[serde(default)]
    pub custom_links: Vec<TunnelConnectionInfo>,
    #[serde(default)]
    pub guardrails: TunnelGuardrails,
}

/// Live gRPC duplex connection status shown in the Tunnel UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteTransportState {
    LocalFallback,
    Connecting {
        endpoint: String,
    },
    Connected {
        endpoint: String,
        tls: bool,
        auth: bool,
    },
    Error {
        endpoint: String,
        message: String,
    },
}

impl RemoteTransportState {
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }

    pub fn security_badge(&self) -> (&'static str, bool) {
        match self {
            Self::Connected { tls: true, .. } => ("LIVE gRPC • TLS 1.3", true),
            Self::Connected {
                tls: false,
                auth: true,
                ..
            } => ("LIVE gRPC • TOKEN AUTH", true),
            Self::Connected {
                tls: false,
                auth: false,
                ..
            } => ("LIVE gRPC • LOCAL/UNAUTH", false),
            Self::Connecting { .. } => ("CONNECTING gRPC...", false),
            Self::LocalFallback => ("IN-PROCESS FALLBACK", false),
            Self::Error { .. } => ("FALLBACK (REMOTE ERR)", false),
        }
    }
}

/// Node target entry shown in the Tunnel sidebar Node Selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunnelNodeOption {
    pub tunnel_id: String,
    pub label: String,
    pub endpoint: String,
    pub summary: String,
    pub role: String,
    pub online: Option<bool>,
    pub rtt_ms: Option<u32>,
}

/// Live host & cluster telemetry snapshot fed into `TunnelUiBridge::sync_live_telemetry`.
pub struct TunnelLiveTelemetry<'a> {
    pub sys: &'a crate::sysmon::SysSample,
    pub worker_stats: Option<&'a crate::bridge::WorkerStatsSnapshot>,
    pub worker_endpoint: &'a str,
    pub mcp_tool_count: usize,
    pub training_running: bool,
    pub current_step: usize,
    pub target_steps: usize,
    pub inference_running: bool,
    pub agent_busy: bool,
}

enum RemoteTunnelEvent {
    Connected {
        endpoint: String,
        tls: bool,
        auth: bool,
        rtt_ms: f32,
    },
    Inbound {
        tunnel_id: String,
        origin: TunnelEndpoint,
        payload: TunnelPacketPayload,
    },
    Disconnected {
        endpoint: String,
        reason: String,
    },
}

struct LiveGrpcHandle {
    tunnel_id: String,
    outbound_tx: tokio_mpsc::Sender<TunnelFrame>,
    events_rx: std_mpsc::Receiver<RemoteTunnelEvent>,
    task: tokio::task::JoinHandle<()>,
}

/// UI-level state & bridge handle stored inside Zigma's `UiState`.
#[derive(Clone)]
pub struct TunnelUiBridge {
    pub hub: Arc<TunnelHub>,
    pub selected_node_index: usize,
    pub available_nodes: Vec<TunnelNodeOption>,
    pub selected_tunnel_id: String,
    pub program_repl_input: String,
    pub node_cli_input: String,
    pub last_error_banner: Option<String>,
    pub show_new_link_modal: bool,
    pub new_link_id_draft: String,
    pub new_link_program_draft: String,
    pub new_link_address_draft: String,
    pub started_at: Instant,
    pub pulse_counter: u64,
    pub transport_state: RemoteTransportState,
    pub custom_link_ids: Vec<String>,
    live_handle: Arc<Mutex<Option<LiveGrpcHandle>>>,
    last_cluster_signature: String,
}

impl std::fmt::Debug for TunnelUiBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TunnelUiBridge")
            .field("selected_node_index", &self.selected_node_index)
            .field("selected_tunnel_id", &self.selected_tunnel_id)
            .field("transport_state", &self.transport_state)
            .field("pulse_counter", &self.pulse_counter)
            .finish()
    }
}

impl Default for TunnelUiBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl TunnelUiBridge {
    /// Creates a clean `TunnelUiBridge` with zero hardcoded mock links.
    pub fn new() -> Self {
        Self {
            hub: TunnelHub::new_empty(),
            selected_node_index: 0,
            available_nodes: Vec::new(),
            selected_tunnel_id: String::new(),
            program_repl_input: "zigma.node.execute_workflow(\"vision_lora\")".to_string(),
            node_cli_input: "tunnel --trigger-client-callback --event=\"checkpoint_saved\""
                .to_string(),
            last_error_banner: None,
            show_new_link_modal: false,
            new_link_id_draft: "zt-client-link-01".to_string(),
            new_link_program_draft: "External Program / IDE Client".to_string(),
            new_link_address_draft: "127.0.0.1:50051".to_string(),
            started_at: Instant::now(),
            pulse_counter: 0,
            transport_state: RemoteTransportState::LocalFallback,
            custom_link_ids: Vec::new(),
            live_handle: Arc::new(Mutex::new(None)),
            last_cluster_signature: String::new(),
        }
    }

    /// Applies persisted custom tunnel links & guardrails without failing on old state files.
    pub fn apply_persisted(&mut self, persisted: PersistedTunnelState) {
        self.hub.update_guardrails(|g| *g = persisted.guardrails);
        for link in persisted.custom_links {
            if !self.custom_link_ids.contains(&link.tunnel_id) {
                self.custom_link_ids.push(link.tunnel_id.clone());
            }
            if self.selected_tunnel_id.is_empty() {
                self.selected_tunnel_id = link.tunnel_id.clone();
            }
            self.hub.upsert_connection(link);
        }
    }

    /// Extracts user-created custom links and guardrails for workspace persistence.
    pub fn to_persisted(&self) -> PersistedTunnelState {
        let all = self.hub.list_connections();
        let custom_links = all
            .into_iter()
            .filter(|c| self.custom_link_ids.contains(&c.tunnel_id))
            .collect();
        PersistedTunnelState {
            custom_links,
            guardrails: self.hub.guardrails(),
        }
    }

    /// Synchronizes available nodes and real tunnel connections from `UiState.cluster_nodes`.
    /// Never injects mock links when real cluster nodes or persisted tunnel entries exist;
    /// if the workspace has zero nodes and zero links, installs one clean loopback starter.
    pub fn sync_from_cluster_nodes(
        &mut self,
        cluster_nodes: &[ClusterNodeEntry],
        worker_endpoint: &str,
    ) {
        let mut sig = String::with_capacity(256);
        sig.push_str(worker_endpoint.trim());
        for node in cluster_nodes {
            sig.push('|');
            sig.push_str(&node.label);
            sig.push(':');
            sig.push_str(&node.endpoint);
            sig.push(':');
            sig.push_str(&node.backend);
            sig.push(':');
            sig.push_str(match node.online {
                Some(true) => "1",
                Some(false) => "0",
                None => "?",
            });
            if let Some(rtt) = node.rtt_ms {
                sig.push_str(&format!(":{:.0}", rtt));
            }
        }
        if sig == self.last_cluster_signature && !self.hub.list_connections().is_empty() {
            return;
        }
        self.last_cluster_signature = sig;

        let mut options = Vec::new();
        for node in cluster_nodes {
            let status_txt = match node.online {
                Some(true) => "online",
                Some(false) => "offline",
                None => "unchecked",
            };
            let backend_txt = if node.backend.trim().is_empty() {
                node.role.as_str()
            } else {
                node.backend.as_str()
            };
            let rtt_str = node
                .rtt_ms
                .map(|ms| format!(" | {:.1}ms", ms))
                .unwrap_or_default();
            let tid = tunnel_id_for_node(&node.label, &node.endpoint);
            options.push(TunnelNodeOption {
                tunnel_id: tid.clone(),
                label: node.label.clone(),
                endpoint: node.endpoint.clone(),
                summary: format!("{} | {}{}", backend_txt, status_txt, rtt_str),
                role: node.role.clone(),
                online: node.online,
                rtt_ms: node.rtt_ms.map(|v| v.max(0.0).round() as u32),
            });

            let existing = self.hub.get_connection(&tid);
            let clean_addr = strip_scheme(&node.endpoint);
            let node_id = if node.node_id.trim().is_empty() {
                node.label.clone()
            } else {
                node.node_id.clone()
            };
            let runtime = if node.backend.trim().is_empty() {
                format!("Zigma {} Node", node.role)
            } else {
                node.backend.clone()
            };
            let link_state = if let Some(ref prev) = existing {
                if matches!(prev.state, LinkState::Halted | LinkState::CircuitTripped) {
                    prev.state
                } else if node.online == Some(true) {
                    LinkState::Active
                } else {
                    prev.state
                }
            } else if node.online == Some(true) {
                LinkState::Active
            } else {
                LinkState::Standby
            };

            let info = TunnelConnectionInfo {
                tunnel_id: tid.clone(),
                bridge_id: existing
                    .as_ref()
                    .map(|c| c.bridge_id.clone())
                    .unwrap_or_else(|| format!("zt-{}", short_slug(&node.label))),
                display_description: format!("{} ({})", node.label, clean_addr),
                program_title: existing
                    .as_ref()
                    .map(|c| c.program_title.clone())
                    .unwrap_or_else(|| "Zigma Studio Coordinator / External Client".to_string()),
                program_address: existing
                    .as_ref()
                    .map(|c| c.program_address.clone())
                    .unwrap_or_else(|| clean_addr.clone()),
                program_sdk: existing
                    .as_ref()
                    .map(|c| c.program_sdk.clone())
                    .unwrap_or_else(|| "zigma-grpc-duplex-v1".to_string()),
                pid: Some(std::process::id()),
                mcp_tool_count: existing.as_ref().and_then(|c| c.mcp_tool_count),
                node_id,
                node_ip: clean_addr,
                node_runtime: runtime,
                node_gpu_summary: format!("{} | {}{}", backend_txt, status_txt, rtt_str),
                protocol: existing
                    .as_ref()
                    .map(|c| c.protocol)
                    .unwrap_or(TunnelProtocol::GrpcSharedMemIpc),
                state: link_state,
                permissions: existing
                    .as_ref()
                    .map(|c| c.permissions.clone())
                    .unwrap_or_default(),
                live_program_command: existing
                    .as_ref()
                    .map(|c| c.live_program_command.clone())
                    .unwrap_or_else(|| "zigma-ui duplex session".to_string()),
                program_cpu_pct: existing.as_ref().map(|c| c.program_cpu_pct).unwrap_or(0.0),
                program_mem_gb: existing.as_ref().map(|c| c.program_mem_gb).unwrap_or(0.0),
                live_node_task: existing
                    .as_ref()
                    .map(|c| c.live_node_task.clone())
                    .unwrap_or_else(|| {
                        if node.session_active {
                            format!("Active Training Session (step {})", node.step)
                        } else {
                            node.status_detail.clone()
                        }
                    }),
                node_active_gpus: node.role.clone(),
                node_vram_used_gb: existing
                    .as_ref()
                    .map(|c| c.node_vram_used_gb)
                    .unwrap_or(0.0),
                node_vram_total_gb: existing
                    .as_ref()
                    .map(|c| c.node_vram_total_gb)
                    .unwrap_or(0.0),
                latency_ms: node
                    .rtt_ms
                    .map(|v| v as f32)
                    .or_else(|| existing.as_ref().map(|c| c.latency_ms))
                    .unwrap_or(0.0),
                throughput_mb_s: existing.as_ref().map(|c| c.throughput_mb_s).unwrap_or(0.0),
                bytes_sent: existing.as_ref().map(|c| c.bytes_sent).unwrap_or(0),
                bytes_received: existing.as_ref().map(|c| c.bytes_received).unwrap_or(0),
                packets_sent: existing.as_ref().map(|c| c.packets_sent).unwrap_or(0),
                packets_received: existing.as_ref().map(|c| c.packets_received).unwrap_or(0),
                key_epoch: existing.as_ref().map(|c| c.key_epoch).unwrap_or(1),
            };
            self.hub.upsert_connection(info);
        }

        // If workspace has zero configured nodes and zero existing links, provide one clean loopback starter.
        if options.is_empty() {
            let fallback_ep = if worker_endpoint.trim().is_empty() {
                "http://127.0.0.1:50051".to_string()
            } else {
                worker_endpoint.trim().to_string()
            };
            let clean_ep = strip_scheme(&fallback_ep);
            options.push(TunnelNodeOption {
                tunnel_id: "zt-local-loopback-01".to_string(),
                label: "Local Loopback Node".to_string(),
                endpoint: fallback_ep,
                summary: format!("{} | loopback starter", clean_ep),
                role: "worker".to_string(),
                online: None,
                rtt_ms: None,
            });
            if self.hub.list_connections().is_empty() {
                let starter = TunnelConnectionInfo {
                    tunnel_id: "zt-local-loopback-01".to_string(),
                    bridge_id: "zt-loopback-01".to_string(),
                    display_description: format!("Loopback Starter ({})", clean_ep),
                    program_title: "Zigma Studio (Standalone / Loopback)".to_string(),
                    program_address: clean_ep.clone(),
                    program_sdk: "zigma-grpc-duplex-v1".to_string(),
                    pid: Some(std::process::id()),
                    mcp_tool_count: None,
                    node_id: "local-loopback".to_string(),
                    node_ip: clean_ep,
                    node_runtime: "Zigma Local Node".to_string(),
                    node_gpu_summary: "Loopback Starter".to_string(),
                    protocol: TunnelProtocol::GrpcSharedMemIpc,
                    state: LinkState::Standby,
                    permissions: DuplexPermissions::default(),
                    live_program_command: "zigma-ui (standalone)".to_string(),
                    program_cpu_pct: 0.0,
                    program_mem_gb: 0.0,
                    live_node_task: "Standby — click Connect Live or dispatch locally".to_string(),
                    node_active_gpus: "Local".to_string(),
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
                self.hub.upsert_connection(starter);
            }
        }

        self.available_nodes = options;
        if self.selected_node_index >= self.available_nodes.len() {
            self.selected_node_index = 0;
        }
        if self.selected_tunnel_id.is_empty()
            || self.hub.get_connection(&self.selected_tunnel_id).is_none()
        {
            if let Some(first) = self.hub.list_connections().first() {
                self.selected_tunnel_id = first.tunnel_id.clone();
            }
        }
    }

    /// Opt-in action to populate demo links for testing or UI exploration.
    pub fn load_demo_links(&mut self) {
        self.hub.load_demo_links();
        if self.selected_tunnel_id.is_empty() {
            self.selected_tunnel_id = "zt-vscode-bridge-01".to_string();
        }
    }

    /// Opens a live Tonic gRPC `OpenDuplexTunnel` stream to the currently selected node endpoint.
    /// Falls back cleanly to in-process `TunnelHub` if connection fails.
    pub fn connect_selected_node_live(&mut self) {
        let Some(node) = self.available_nodes.get(self.selected_node_index).cloned() else {
            self.last_error_banner = Some("No node configured to connect.".to_string());
            return;
        };
        let endpoint = normalize_grpc_endpoint(&node.endpoint);
        let tunnel_id = if self.selected_tunnel_id.is_empty() {
            tunnel_id_for_node(&node.label, &node.endpoint)
        } else {
            self.selected_tunnel_id.clone()
        };
        self.connect_live_grpc(endpoint, tunnel_id);
    }

    /// Establishes a live Tonic gRPC `OpenDuplexTunnel` connection to `endpoint` for `tunnel_id`.
    pub fn connect_live_grpc(&mut self, endpoint: String, tunnel_id: String) {
        self.disconnect_live_grpc();
        let rt = match tunnel_runtime() {
            Ok(rt) => rt,
            Err(err) => {
                self.last_error_banner = Some(err.clone());
                self.transport_state = RemoteTransportState::Error {
                    endpoint,
                    message: err,
                };
                return;
            }
        };

        let token = crate::rpc_token::get();
        let has_auth = token.is_some();
        let is_tls = endpoint.starts_with("https://");
        let (out_tx, out_rx) = tokio_mpsc::channel::<TunnelFrame>(128);
        let (ev_tx, ev_rx) = std_mpsc::channel::<RemoteTunnelEvent>();

        self.transport_state = RemoteTransportState::Connecting {
            endpoint: endpoint.clone(),
        };
        self.last_error_banner = None;
        self.hub.record_program_log(
            "CLIENT",
            &format!("Opening live gRPC OpenDuplexTunnel to {}...", endpoint),
        );

        let ep_task = endpoint.clone();
        let tid_task = tunnel_id.clone();
        let hub_task = Arc::clone(&self.hub);
        let out_tx_handshake = out_tx.clone();
        let task = rt.spawn(async move {
            let started = Instant::now();
            let mut parsed_ep = match Endpoint::from_shared(ep_task.clone()) {
                Ok(ep) => ep.connect_timeout(Duration::from_secs(5)).tcp_nodelay(true),
                Err(err) => {
                    let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                        endpoint: ep_task,
                        reason: format!("Invalid gRPC endpoint: {err}"),
                    });
                    return;
                }
            };
            if is_tls {
                let mut tls = ClientTlsConfig::new().with_enabled_roots();
                if let Ok(ca_path) = std::env::var("ZIGMA_TLS_CA_CERT") {
                    let trimmed = ca_path.trim();
                    if !trimmed.is_empty() {
                        match std::fs::read_to_string(trimmed) {
                            Ok(pem) => {
                                tls = tls.ca_certificate(Certificate::from_pem(pem));
                            }
                            Err(err) => {
                                let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                                    endpoint: ep_task,
                                    reason: format!(
                                        "Failed reading ZIGMA_TLS_CA_CERT '{trimmed}': {err}"
                                    ),
                                });
                                return;
                            }
                        }
                    }
                }
                if let Ok(domain) = std::env::var("ZIGMA_TLS_DOMAIN") {
                    let trimmed = domain.trim();
                    if !trimmed.is_empty() {
                        tls = tls.domain_name(trimmed.to_string());
                    }
                }
                parsed_ep = match parsed_ep.tls_config(tls) {
                    Ok(ep) => ep,
                    Err(err) => {
                        let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                            endpoint: ep_task,
                            reason: format!("Invalid TLS configuration: {err}"),
                        });
                        return;
                    }
                };
            }

            let channel = match parsed_ep.connect().await {
                Ok(ch) => ch,
                Err(err) => {
                    let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                        endpoint: ep_task,
                        reason: format!("gRPC connect failed (using local fallback): {err}"),
                    });
                    return;
                }
            };

            let mut client = ZigmaTunnelServiceClient::new(channel);
            let outbound_stream = stream::unfold(out_rx, |mut rx| async move {
                rx.recv().await.map(|frame| (frame, rx))
            });
            let mut req = Request::new(outbound_stream);
            if let Some(ref tok) = token {
                if let Ok(meta) = MetadataValue::try_from(format!("Bearer {}", tok)) {
                    req.metadata_mut().insert("authorization", meta);
                }
            }

            let response = match client.open_duplex_tunnel(req).await {
                Ok(resp) => resp,
                Err(status) => {
                    let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                        endpoint: ep_task,
                        reason: format!(
                            "OpenDuplexTunnel rejected ({}): {}",
                            status.code(),
                            status.message()
                        ),
                    });
                    return;
                }
            };

            let rtt_ms = started.elapsed().as_secs_f32() * 1000.0;
            let _ = ev_tx.send(RemoteTunnelEvent::Connected {
                endpoint: ep_task.clone(),
                tls: is_tls,
                auth: has_auth,
                rtt_ms,
            });

            // Send initial Handshake frame immediately so the Node registers & responds with KV sync.
            let hs_pkt = zigma_core::tunnel::TunnelPacket {
                packet_id: 0,
                tunnel_id: tid_task,
                origin: TunnelEndpoint::ProgramEnd,
                timestamp_hms: String::new(),
                unix_ms: 0,
                wire_bytes: 0,
                redacted_pii_count: 0,
                payload: TunnelPacketPayload::Handshake {
                    sdk_version: "zigma-ui-duplex-v1".to_string(),
                    pid: std::process::id(),
                    auth_token_hash: token
                        .as_deref()
                        .map(hash_auth_token_for_handshake)
                        .unwrap_or_default(),
                },
            };
            if let Ok(frame) =
                packet_to_proto_frame(&hs_pkt, token.as_deref().map(str::as_bytes), 1)
            {
                let _ = out_tx_handshake.send(frame).await;
            }

            let mut inbound = response.into_inner();
            let mut min_accepted_epoch: u64 = hub_task
                .get_connection(&hs_pkt.tunnel_id)
                .map(|c| c.key_epoch)
                .unwrap_or(1)
                .max(1);
            loop {
                match inbound.message().await {
                    Ok(Some(frame)) => {
                        if let Some(ref tok) = token {
                            let hub_epoch = hub_task
                                .get_connection(&frame.tunnel_id)
                                .or_else(|| hub_task.get_connection(&hs_pkt.tunnel_id))
                                .map(|c| c.key_epoch)
                                .unwrap_or(min_accepted_epoch)
                                .max(min_accepted_epoch);
                            let declared_epoch = frame
                                .metadata
                                .get("key_epoch")
                                .and_then(|s| s.parse::<u64>().ok())
                                .filter(|&ep| ep >= hub_epoch);
                            let verified_epoch = if verify_frame_hmac(
                                &frame,
                                tok.as_bytes(),
                                hub_epoch,
                            ) {
                                Some(hub_epoch)
                            } else if let Some(ep) = declared_epoch {
                                verify_frame_hmac(&frame, tok.as_bytes(), ep).then_some(ep)
                            } else {
                                None
                            };
                            let Some(epoch) = verified_epoch else {
                                let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                                    endpoint: ep_task,
                                    reason: format!(
                                        "Inbound tunnel frame failed HMAC verification (min_epoch={hub_epoch})"
                                    ),
                                });
                                break;
                            };
                            min_accepted_epoch = epoch;
                        }
                        if let Ok((tid, origin, payload)) = proto_frame_to_payload(&frame) {
                            // Ignore echoed ProgramEnd frames; only ingest NodeEnd frames from remote server.
                            if origin == TunnelEndpoint::ProgramEnd {
                                continue;
                            }
                            if ev_tx
                                .send(RemoteTunnelEvent::Inbound {
                                    tunnel_id: tid,
                                    origin,
                                    payload,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                    Ok(None) => {
                        let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                            endpoint: ep_task,
                            reason: "Remote node closed duplex stream".to_string(),
                        });
                        break;
                    }
                    Err(status) => {
                        let _ = ev_tx.send(RemoteTunnelEvent::Disconnected {
                            endpoint: ep_task,
                            reason: format!("gRPC stream error: {}", status.message()),
                        });
                        break;
                    }
                }
            }
        });

        if let Ok(mut guard) = self.live_handle.lock() {
            *guard = Some(LiveGrpcHandle {
                tunnel_id,
                outbound_tx: out_tx,
                events_rx: ev_rx,
                task,
            });
        }
    }

    /// Cleanly closes any live remote gRPC duplex stream and returns to local fallback mode.
    pub fn disconnect_live_grpc(&mut self) {
        let taken = self.live_handle.lock().ok().and_then(|mut g| g.take());
        if let Some(handle) = taken {
            handle.task.abort();
            self.hub.record_program_log(
                "CLIENT",
                &format!(
                    "Disconnected live gRPC duplex stream for '{}' (in-process fallback active).",
                    handle.tunnel_id
                ),
            );
        }
        self.transport_state = RemoteTransportState::LocalFallback;
    }

    /// Non-blocking drain of inbound remote gRPC frames and lifecycle updates.
    /// Call once per UI frame before rendering.
    pub fn poll_remote_events(&mut self) {
        let mut drained = Vec::new();
        if let Ok(guard) = self.live_handle.lock() {
            if let Some(ref handle) = *guard {
                while let Ok(ev) = handle.events_rx.try_recv() {
                    drained.push(ev);
                }
            }
        }

        let mut should_drop_handle = false;
        for ev in drained {
            match ev {
                RemoteTunnelEvent::Connected {
                    endpoint,
                    tls,
                    auth,
                    rtt_ms,
                } => {
                    self.transport_state = RemoteTransportState::Connected {
                        endpoint: endpoint.clone(),
                        tls,
                        auth,
                    };
                    self.last_error_banner = None;
                    let tid = self.selected_tunnel_id.clone();
                    let _ = self.hub.update_connection(&tid, |c| {
                        c.state = LinkState::Active;
                        c.latency_ms = rtt_ms;
                    });
                    self.hub.record_node_log(
                        "NODE",
                        &format!(
                            "Live gRPC OpenDuplexTunnel established with {} ({:.1} ms)",
                            endpoint, rtt_ms
                        ),
                    );
                    self.pulse_counter = self.pulse_counter.saturating_add(1);
                }
                RemoteTunnelEvent::Inbound {
                    tunnel_id,
                    origin,
                    payload,
                } => {
                    let target_tid = if self.hub.get_connection(&tunnel_id).is_some() {
                        tunnel_id
                    } else {
                        self.selected_tunnel_id.clone()
                    };
                    if self.hub.get_connection(&target_tid).is_some() {
                        let _ = self.hub.dispatch(&target_tid, origin, payload);
                    }
                    self.pulse_counter = self.pulse_counter.saturating_add(1);
                }
                RemoteTunnelEvent::Disconnected { endpoint, reason } => {
                    should_drop_handle = true;
                    self.transport_state = RemoteTransportState::Error {
                        endpoint,
                        message: reason.clone(),
                    };
                    self.last_error_banner = Some(reason.clone());
                    self.hub.record_node_log("NODE", &reason);
                }
            }
        }

        if should_drop_handle {
            let taken = self.live_handle.lock().ok().and_then(|mut g| g.take());
            if let Some(handle) = taken {
                handle.task.abort();
            }
        }
    }

    pub fn active_connection(&self) -> Option<TunnelConnectionInfo> {
        self.hub.get_connection(&self.selected_tunnel_id)
    }

    pub fn connections(&self) -> Vec<TunnelConnectionInfo> {
        self.hub.list_connections()
    }

    pub fn guardrails(&self) -> TunnelGuardrails {
        self.hub.guardrails()
    }

    pub fn program_logs(&self) -> Vec<TunnelLogEntry> {
        self.hub.program_logs()
    }

    pub fn node_logs(&self) -> Vec<TunnelLogEntry> {
        self.hub.node_logs()
    }

    pub fn linked_peer_count(&self) -> usize {
        self.hub
            .list_connections()
            .iter()
            .filter(|c| matches!(c.state, LinkState::Active | LinkState::Linked))
            .count()
    }

    /// Selects a node from `available_nodes` and switches `selected_tunnel_id` to match.
    pub fn select_node(&mut self, index: usize) {
        if let Some(node) = self.available_nodes.get(index) {
            self.selected_node_index = index;
            if self.hub.get_connection(&node.tunnel_id).is_some() {
                self.selected_tunnel_id = node.tunnel_id.clone();
            }
        }
    }

    /// Selects a tunnel connection and updates `selected_node_index` if it maps to a cluster node.
    pub fn select_tunnel(&mut self, tunnel_id: &str) {
        self.selected_tunnel_id = tunnel_id.to_string();
        if let Some(idx) = self
            .available_nodes
            .iter()
            .position(|n| n.tunnel_id == tunnel_id)
        {
            self.selected_node_index = idx;
        }
    }

    /// Returns the currently selected node's endpoint, if any.
    pub fn selected_node_endpoint(&self) -> Option<String> {
        self.available_nodes
            .get(self.selected_node_index)
            .map(|n| n.endpoint.clone())
    }

    /// Synchronizes live host CPU/RAM/VRAM, remote worker stats, MCP tool count, and active
    /// studio task status into `TunnelHub` connections so the UI reflects real telemetry.
    pub fn sync_live_telemetry(&mut self, ctx: TunnelLiveTelemetry<'_>) {
        const GIB: f32 = (1024.0 * 1024.0 * 1024.0) as f32;
        let prog_mem_gb = ctx.sys.process_mem_bytes as f32 / GIB;
        let local_vram_used_gb = ctx
            .sys
            .vram_used_bytes
            .map(|b| b as f32 / GIB)
            .unwrap_or(0.0);
        let local_vram_total_gb = ctx
            .sys
            .vram_total_bytes
            .or(Some(ctx.sys.ram_total_bytes))
            .map(|b| b as f32 / GIB)
            .unwrap_or(0.0);
        let local_gpu_label = match (ctx.sys.gpu_name.is_empty(), ctx.sys.gpu_percent) {
            (false, Some(pct)) => format!("{} ({:.0}%)", ctx.sys.gpu_name, pct),
            (false, None) => ctx.sys.gpu_name.clone(),
            (true, Some(pct)) => format!("GPU ({:.0}%)", pct),
            (true, None) => "CPU".to_string(),
        };
        let clean_worker_ep = strip_scheme(ctx.worker_endpoint);

        let active_task = if ctx.training_running {
            if ctx.target_steps > 0 {
                format!("Training step {}/{}", ctx.current_step, ctx.target_steps)
            } else {
                format!("Training step {}", ctx.current_step)
            }
        } else if ctx.inference_running {
            "Running Inference".to_string()
        } else if ctx.agent_busy {
            "Running Agent Turn".to_string()
        } else {
            "Idle / Ready".to_string()
        };

        let conns = self.hub.list_connections();
        for conn in conns {
            let is_local = conn.node_ip.starts_with("127.0.0.1")
                || conn.node_ip.starts_with("localhost")
                || conn.node_id == "local-loopback";
            let matches_worker = !clean_worker_ep.is_empty() && conn.node_ip == clean_worker_ep;

            let _ = self.hub.update_connection(&conn.tunnel_id, |c| {
                c.program_cpu_pct = ctx.sys.process_cpu_percent;
                c.program_mem_gb = prog_mem_gb;
                c.mcp_tool_count = Some(ctx.mcp_tool_count);

                if matches_worker {
                    if let Some(w) = ctx.worker_stats {
                        if let Some((util, used, total)) = w.gpu {
                            c.node_vram_used_gb = used as f32 / GIB;
                            c.node_vram_total_gb = total as f32 / GIB;
                            c.node_active_gpus = format!("GPU {:.0}%", util);
                        } else {
                            c.node_vram_used_gb = w.ram_used_bytes as f32 / GIB;
                            c.node_vram_total_gb = w.ram_total_bytes as f32 / GIB;
                            c.node_active_gpus = format!("CPU {:.0}%", w.cpu_percent);
                        }
                    }
                    c.live_node_task = active_task.clone();
                } else if is_local {
                    c.node_vram_used_gb = local_vram_used_gb;
                    c.node_vram_total_gb = local_vram_total_gb;
                    c.node_active_gpus = local_gpu_label.clone();
                    c.live_node_task = active_task.clone();
                }
            });
        }
    }

    pub fn record_program_info(&self, badge: &str, msg: &str) {
        self.hub.record_program_log(badge, msg);
    }

    pub fn record_node_info(&self, badge: &str, msg: &str) {
        self.hub.record_node_log(badge, msg);
    }

    /// Records real gRPC RPC traffic (e.g. `ProbeClusterNode`, `PollWorkerStats`) on the
    /// matching tunnel connection so the UI displays live data transferred even before
    /// manual duplex commands are sent.
    pub fn record_rpc_traffic(&mut self, endpoint: &str, sent_bytes: u64, recv_bytes: u64) {
        let clean_ep = strip_scheme(endpoint);
        let conns = self.hub.list_connections();
        let target_tid = conns
            .iter()
            .find(|c| !clean_ep.is_empty() && c.node_ip == clean_ep)
            .map(|c| c.tunnel_id.clone())
            .unwrap_or_else(|| self.selected_tunnel_id.clone());
        if target_tid.is_empty() {
            return;
        }
        let _ = self.hub.update_connection(&target_tid, |c| {
            if sent_bytes > 0 {
                c.bytes_sent = c.bytes_sent.saturating_add(sent_bytes);
                c.packets_sent = c.packets_sent.saturating_add(1);
            }
            if recv_bytes > 0 {
                c.bytes_received = c.bytes_received.saturating_add(recv_bytes);
                c.packets_received = c.packets_received.saturating_add(1);
            }
        });
    }

    /// Records distributed pipeline boundary tensor traffic (`boundary_kib` / `rpc_ms`)
    /// from an active or attached training run onto the matching worker tunnel.
    pub fn record_pipeline_step_traffic(&mut self, endpoint: &str, boundary_kib: f64, rpc_ms: f64) {
        if !boundary_kib.is_finite() || boundary_kib <= 0.0 {
            return;
        }
        let total_bytes = (boundary_kib * 1024.0).round() as u64;
        let half = (total_bytes / 2).max(1);
        let clean_ep = strip_scheme(endpoint);
        let conns = self.hub.list_connections();
        let target_tid = conns
            .iter()
            .find(|c| !clean_ep.is_empty() && c.node_ip == clean_ep)
            .map(|c| c.tunnel_id.clone())
            .unwrap_or_else(|| self.selected_tunnel_id.clone());
        if target_tid.is_empty() {
            return;
        }
        let mb_s = if rpc_ms.is_finite() && rpc_ms > 0.0 {
            ((boundary_kib / 1024.0) / (rpc_ms / 1000.0)) as f32
        } else {
            0.0
        };
        let _ = self.hub.update_connection(&target_tid, |c| {
            c.bytes_sent = c.bytes_sent.saturating_add(half);
            c.bytes_received = c
                .bytes_received
                .saturating_add(total_bytes.saturating_sub(half));
            c.packets_sent = c.packets_sent.saturating_add(1);
            c.packets_received = c.packets_received.saturating_add(1);
            if mb_s > 0.0 {
                c.throughput_mb_s = mb_s;
            }
        });
    }

    pub fn is_selected_link_animating(&self) -> bool {
        self.active_connection()
            .is_some_and(|c| matches!(c.state, LinkState::Active | LinkState::Linked))
    }

    pub fn set_protocol(&mut self, protocol: TunnelProtocol) {
        let tid = self.selected_tunnel_id.clone();
        let _ = self.hub.update_connection(&tid, |c| c.protocol = protocol);
    }

    // -------------------------------------------------------------------------
    // PROGRAM END -> NODE END ACTIONS
    // -------------------------------------------------------------------------

    pub fn program_run_remote_inference(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::ExecuteWorkflow {
                workflow_id: "ltx_dit_v1_inference".to_string(),
                params: HashMap::from([("precision".to_string(), "fp16".to_string())]),
            },
        );
    }

    pub fn program_trigger_agent_task(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::TriggerAgentTask {
                task_name: "auto_fit_lora_planner".to_string(),
                prompt: "Optimize split-mode placement across active GPUs".to_string(),
            },
        );
    }

    pub fn program_stream_data(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::StreamTensorChunk {
                tensor_name: "unet.down_blocks.0.attentions.fp16".to_string(),
                fp16_packet_count: 1024,
                byte_len: 4 * 1024 * 1024,
            },
        );
    }

    pub fn program_push_token_payload(&mut self) {
        let current_limit = self.hub.guardrails().max_requests_per_minute;
        self.dispatch_and_record(
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::PushTokenPayload {
                token_scope: "rpc:duplex:exec+train".to_string(),
                quota_req_per_min: current_limit,
            },
        );
    }

    pub fn submit_program_repl(&mut self) {
        let expr = self.program_repl_input.trim().to_string();
        let workflow = extract_quoted(&expr).unwrap_or_else(|| {
            if expr.is_empty() {
                "zigma_pipeline".to_string()
            } else {
                expr.clone()
            }
        });
        let payload = if expr.contains("trigger_agent") {
            TunnelPacketPayload::TriggerAgentTask {
                task_name: workflow.clone(),
                prompt: format!("REPL invocation: {}", workflow),
            }
        } else {
            TunnelPacketPayload::ExecuteWorkflow {
                workflow_id: workflow,
                params: HashMap::new(),
            }
        };
        self.dispatch_and_record(TunnelEndpoint::ProgramEnd, payload);
    }

    // -------------------------------------------------------------------------
    // NODE END -> PROGRAM END ACTIONS
    // -------------------------------------------------------------------------

    pub fn node_control_program_state(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::MutatePeerState {
                key: "client_dashboard_canvas".to_string(),
                value: "synced".to_string(),
            },
        );
    }

    pub fn node_inject_event_to_client(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::InjectClientEvent {
                event_name: "gpu_split_rebalanced".to_string(),
                json_body: "{\"status\":\"rebalanced\"}".to_string(),
            },
        );
    }

    pub fn node_trigger_client_callback(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::TriggerClientCallback {
                callback_id: "on_node_checkpoint".to_string(),
                event_tag: "checkpoint_saved".to_string(),
            },
        );
    }

    pub fn node_halt_program_client(&mut self) {
        self.dispatch_and_record(
            TunnelEndpoint::NodeEnd,
            TunnelPacketPayload::HaltPeer {
                reason: "Node operator clicked Halt Program Client".to_string(),
            },
        );
    }

    pub fn submit_node_cli(&mut self) {
        let cmd = self.node_cli_input.trim().to_string();
        let event_name =
            extract_flag(&cmd, "--event").unwrap_or_else(|| "checkpoint_saved".to_string());
        if cmd.contains("--halt") {
            self.node_halt_program_client();
        } else if cmd.contains("--mutate") {
            let key = extract_flag(&cmd, "--key").unwrap_or_else(|| "client_state".to_string());
            let value = extract_flag(&cmd, "--value").unwrap_or_else(|| "updated".to_string());
            self.dispatch_and_record(
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::MutatePeerState { key, value },
            );
        } else if cmd.contains("--rekey") {
            self.rekey_tunnel();
        } else {
            self.dispatch_and_record(
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::TriggerClientCallback {
                    callback_id: "cli_callback_dispatch".to_string(),
                    event_tag: event_name,
                },
            );
        }
    }

    // -------------------------------------------------------------------------
    // CENTER BRIDGE HUB CONTROLS & NEW TUNNEL CREATION
    // -------------------------------------------------------------------------

    pub fn force_sync_state(&mut self) {
        match self.hub.force_sync_state(&self.selected_tunnel_id) {
            Ok(pkt) => {
                self.forward_packet_if_live(&pkt);
                self.pulse_counter = self.pulse_counter.saturating_add(1);
                self.last_error_banner = None;
            }
            Err(e) => self.last_error_banner = Some(e.to_string()),
        }
    }

    pub fn flush_buffer(&mut self) {
        match self.hub.flush_buffers(&self.selected_tunnel_id) {
            Ok(_) => {
                self.pulse_counter = self.pulse_counter.saturating_add(1);
                self.last_error_banner = None;
            }
            Err(e) => self.last_error_banner = Some(e.to_string()),
        }
    }

    pub fn rekey_tunnel(&mut self) {
        match self.hub.rekey_tunnel(&self.selected_tunnel_id) {
            Ok(pkt) => {
                self.forward_packet_if_live(&pkt);
                self.pulse_counter = self.pulse_counter.saturating_add(1);
                self.last_error_banner = None;
            }
            Err(e) => self.last_error_banner = Some(e.to_string()),
        }
    }

    pub fn cycle_control_priority(&mut self) {
        let tid = self.selected_tunnel_id.clone();
        let _ = self.hub.update_connection(&tid, |c| {
            c.permissions.control_priority = c.permissions.control_priority.next();
        });
    }

    pub fn create_new_tunnel_from_draft(&mut self) -> bool {
        let id = self.new_link_id_draft.trim().to_string();
        if id.is_empty() {
            return false;
        }
        let node = self.available_nodes.get(self.selected_node_index).cloned();
        let (node_id, node_ip, node_summary) = match node {
            Some(n) => (n.label, strip_scheme(&n.endpoint), n.summary),
            None => (
                "local-loopback".to_string(),
                "127.0.0.1:50051".to_string(),
                "Local Node".to_string(),
            ),
        };

        let suffix: String = id
            .chars()
            .rev()
            .take(4)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let info = TunnelConnectionInfo {
            tunnel_id: id.clone(),
            bridge_id: format!("zt-bridge-{}", suffix),
            display_description: format!("Linked to {}", self.new_link_program_draft.trim()),
            program_title: self.new_link_program_draft.trim().to_string(),
            program_address: self.new_link_address_draft.trim().to_string(),
            program_sdk: "zigma-rust-duplex-v1".to_string(),
            pid: Some(std::process::id()),
            mcp_tool_count: None,
            node_id,
            node_ip,
            node_runtime: "Zigma Compute Node".to_string(),
            node_gpu_summary: node_summary,
            protocol: TunnelProtocol::GrpcSharedMemIpc,
            state: LinkState::Active,
            permissions: DuplexPermissions {
                control_priority: ControlPriority::Balanced,
                ..DuplexPermissions::default()
            },
            live_program_command: "external_duplex_client --linked".to_string(),
            program_cpu_pct: 0.0,
            program_mem_gb: 0.0,
            live_node_task: "Duplex Ready / Awaiting Workload".to_string(),
            node_active_gpus: "Active".to_string(),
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

        self.hub.register_connection(info);
        if !self.custom_link_ids.contains(&id) {
            self.custom_link_ids.push(id.clone());
        }
        self.selected_tunnel_id = id;
        self.show_new_link_modal = false;
        true
    }

    fn dispatch_and_record(&mut self, origin: TunnelEndpoint, payload: TunnelPacketPayload) {
        match self.hub.dispatch(&self.selected_tunnel_id, origin, payload) {
            Ok(pkt) => {
                self.forward_packet_if_live(&pkt);
                self.pulse_counter = self.pulse_counter.saturating_add(1);
                self.last_error_banner = None;
            }
            Err(err) => {
                self.last_error_banner = Some(err.to_string());
            }
        }
    }

    fn forward_packet_if_live(&mut self, pkt: &zigma_core::tunnel::TunnelPacket) {
        if !self.transport_state.is_live() || pkt.origin != TunnelEndpoint::ProgramEnd {
            return;
        }
        let outbound = self.live_handle.lock().ok().and_then(|guard| {
            guard.as_ref().and_then(|handle| {
                if handle.tunnel_id == pkt.tunnel_id {
                    Some(handle.outbound_tx.clone())
                } else {
                    None
                }
            })
        });
        let Some(outbound_tx) = outbound else {
            return;
        };
        let token = crate::rpc_token::get();
        let epoch = self
            .hub
            .get_connection(&pkt.tunnel_id)
            .map(|c| c.key_epoch)
            .unwrap_or(1);
        if let Ok(frame) = packet_to_proto_frame(pkt, token.as_deref().map(str::as_bytes), epoch) {
            if let Err(err) = outbound_tx.try_send(frame) {
                self.last_error_banner = Some(format!(
                    "Live gRPC outbound buffer saturated (applied locally): {err}"
                ));
            }
        }
    }
}

fn normalize_grpc_endpoint(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{}", trimmed)
    }
}

fn strip_scheme(raw: &str) -> String {
    raw.trim()
        .strip_prefix("http://")
        .or_else(|| raw.trim().strip_prefix("https://"))
        .unwrap_or(raw.trim())
        .to_string()
}

fn short_slug(input: &str) -> String {
    let slug: String = input
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "node".to_string()
    } else {
        trimmed.chars().take(18).collect()
    }
}

fn tunnel_id_for_node(label: &str, endpoint: &str) -> String {
    let slug = short_slug(label);
    let port_hint = endpoint
        .rsplit(':')
        .next()
        .filter(|p| p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty())
        .unwrap_or("50051");
    let digest = Sha256::digest(endpoint.trim().as_bytes());
    let suffix = format!("{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2]);
    format!("zt-{}-{}-{}", slug, port_hint, suffix)
}

fn extract_quoted(s: &str) -> Option<String> {
    let start = s.find(['"', '\''])?;
    let q = s[start..].chars().next()?;
    let rest = &s[start + q.len_utf8()..];
    let end = rest.find(q)?;
    Some(rest[..end].to_string())
}

fn extract_flag(cmd: &str, flag: &str) -> Option<String> {
    let prefix = format!("{}=", flag);
    for token in cmd.split_whitespace() {
        if let Some(val) = token.strip_prefix(&prefix) {
            return Some(val.trim_matches('"').trim_matches('\'').to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_state_populates_from_real_cluster_nodes_without_mock_links() {
        let mut bridge = TunnelUiBridge::new();
        let nodes = vec![
            ClusterNodeEntry::new("Mac Local", "http://127.0.0.1:50051", "coordinator"),
            ClusterNodeEntry::new("Arch GTX 1070", "http://10.77.0.2:50051", "worker"),
        ];
        bridge.sync_from_cluster_nodes(&nodes, "http://10.77.0.2:50051");

        let conns = bridge.connections();
        assert_eq!(conns.len(), 2);
        assert!(conns.iter().all(|c| !c.tunnel_id.contains("vscode-bridge")));
        assert!(conns.iter().any(|c| c.node_ip == "10.77.0.2:50051"));
    }

    #[test]
    fn empty_workspace_gets_single_loopback_starter() {
        let mut bridge = TunnelUiBridge::new();
        bridge.sync_from_cluster_nodes(&[], "");

        let conns = bridge.connections();
        assert_eq!(conns.len(), 1);
        assert_eq!(conns[0].tunnel_id, "zt-local-loopback-01");
        assert_eq!(conns[0].node_ip, "127.0.0.1:50051");
    }

    #[test]
    fn persisted_tunnel_state_deserializes_from_empty_json() {
        let parsed: PersistedTunnelState =
            serde_json::from_str("{}").expect("empty object should deserialize with defaults");
        assert!(parsed.custom_links.is_empty());
        assert!(parsed.guardrails.pii_redaction_active);
    }

    #[test]
    fn select_node_and_sync_live_telemetry_update_connection_fields() {
        let mut bridge = TunnelUiBridge::new();
        let nodes = vec![
            ClusterNodeEntry::new("Mac Local", "http://127.0.0.1:50051", "coordinator"),
            ClusterNodeEntry::new("Arch GTX 1070", "http://10.77.0.2:50051", "worker"),
        ];
        bridge.sync_from_cluster_nodes(&nodes, "http://10.77.0.2:50051");

        bridge.select_node(1);
        let active = bridge.active_connection().expect("active connection");
        assert_eq!(active.node_ip, "10.77.0.2:50051");

        let sys = crate::sysmon::SysSample {
            cpu_percent: 42.5,
            ram_used_bytes: 8 * 1024 * 1024 * 1024,
            ram_total_bytes: 16 * 1024 * 1024 * 1024,
            process_mem_bytes: 384 * 1024 * 1024,
            process_cpu_percent: 3.5,
            gpu_percent: Some(30.0),
            vram_used_bytes: Some(2 * 1024 * 1024 * 1024),
            vram_total_bytes: None,
            gpu_name: "Apple GPU".into(),
        };
        let worker = crate::bridge::WorkerStatsSnapshot {
            node_id: "arch-1070".into(),
            cpu_percent: 18.0,
            ram_used_bytes: 4 * 1024 * 1024 * 1024,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            gpu: Some((75.0, 6 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)),
        };

        bridge.sync_live_telemetry(TunnelLiveTelemetry {
            sys: &sys,
            worker_stats: Some(&worker),
            worker_endpoint: "http://10.77.0.2:50051",
            mcp_tool_count: 28,
            training_running: true,
            current_step: 120,
            target_steps: 500,
            inference_running: false,
            agent_busy: false,
        });

        let updated = bridge.active_connection().expect("updated connection");
        assert!((updated.program_cpu_pct - 3.5).abs() < 0.01);
        assert!((updated.program_mem_gb - 0.375).abs() < 0.01);
        assert_eq!(updated.mcp_tool_count, Some(28));
        assert!((updated.node_vram_used_gb - 6.0).abs() < 0.01);
        assert!((updated.node_vram_total_gb - 8.0).abs() < 0.01);
        assert_eq!(updated.live_node_task, "Training step 120/500");
    }

    #[test]
    fn tunnel_id_for_node_avoids_truncation_collisions() {
        let a = tunnel_id_for_node("Arch Linux CUDA Worker Node Alpha", "http://10.77.0.2:50051");
        let b = tunnel_id_for_node("Arch Linux CUDA Worker Node Beta", "http://10.77.0.3:50051");
        assert_ne!(a, b);
    }
}
