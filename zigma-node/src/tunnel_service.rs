//! Zigma Node Duplex Tunnel Daemon, Tonic gRPC `ZigmaTunnelService`, & CLI Command Parser.
//!
//! Runs inside `zigma-node`:
//! 1. `ZigmaTunnelGrpcService` mounts `ZigmaTunnelServiceServer` (`OpenDuplexTunnel`) directly
//!    onto `zigma-node`'s primary Tonic gRPC server, inheriting port 50051, TLS/mTLS,
//!    frame limits, and constant-time `ZIGMA_RPC_TOKEN` bearer authentication.
//! 2. `NodeTunnelDaemon` optionally serves an opt-in loopback-safe JSON-framed TCP duplex
//!    socket (`--tunnel-json-listen`, disabled by default; defaults to `127.0.0.1:50052`
//!    when passed without an address) with bounded frame reads and handshake token verification.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{stream, Stream};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Semaphore};
use tonic::{Request, Response, Status, Streaming};
use zigma_core::tunnel::{
    constant_time_eq, hash_auth_token_for_handshake, packet_to_proto_frame, proto_frame_to_payload,
    verify_frame_hmac, TunnelEndpoint, TunnelError, TunnelHub, TunnelPacket, TunnelPacketPayload,
    TunnelProtocol,
};
use zigma_core::zgeneration::zigma_tunnel_service_server::ZigmaTunnelService;
use zigma_core::zgeneration::TunnelFrame;

/// Maximum JSON line size accepted on the opt-in JSON duplex socket (1 MiB).
const MAX_JSON_LINE_BYTES: usize = 1024 * 1024;
/// Maximum concurrent TCP connections on the JSON duplex socket.
const MAX_JSON_DUPLEX_CONNECTIONS: usize = 32;
/// Handshake deadline on new JSON duplex TCP connections.
const JSON_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Idle read timeout on authenticated JSON duplex TCP connections.
const JSON_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// RAII claim ensuring one active stream owns a `tunnel_id` and cleans up `TunnelHub` on disconnect.
struct TunnelSessionLease {
    hub: Arc<TunnelHub>,
    claimed: Arc<Mutex<HashSet<String>>>,
    tunnel_id: String,
}

impl TunnelSessionLease {
    fn try_acquire(
        hub: Arc<TunnelHub>,
        claimed: Arc<Mutex<HashSet<String>>>,
        tunnel_id: String,
    ) -> Result<Self, &'static str> {
        let mut guard = claimed
            .lock()
            .map_err(|_| "tunnel claim registry poisoned")?;
        if !guard.insert(tunnel_id.clone()) {
            return Err("tunnel_id is already claimed by another active duplex session");
        }
        drop(guard);
        Ok(Self {
            hub,
            claimed,
            tunnel_id,
        })
    }
}

impl Drop for TunnelSessionLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.claimed.lock() {
            guard.remove(&self.tunnel_id);
        }
        self.hub.remove_connection(&self.tunnel_id);
    }
}

/// Tonic gRPC service implementing `zgeneration.ZigmaTunnelService`.
#[derive(Clone)]
pub struct ZigmaTunnelGrpcService {
    hub: Arc<TunnelHub>,
    node_id: String,
    node_listen: String,
    node_runtime: String,
    node_gpu_summary: String,
    auth_token: Option<String>,
    claimed_tunnels: Arc<Mutex<HashSet<String>>>,
}

impl ZigmaTunnelGrpcService {
    pub fn new(
        hub: Arc<TunnelHub>,
        node_id: impl Into<String>,
        node_listen: impl Into<String>,
        node_runtime: impl Into<String>,
        node_gpu_summary: impl Into<String>,
    ) -> Self {
        Self {
            hub,
            node_id: node_id.into(),
            node_listen: node_listen.into(),
            node_runtime: node_runtime.into(),
            node_gpu_summary: node_gpu_summary.into(),
            auth_token: None,
            claimed_tunnels: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        let trimmed = token.into().trim().to_string();
        if !trimmed.is_empty() {
            self.auth_token = Some(trimmed);
        }
        self
    }

    fn check_auth<T>(&self, request: &Request<T>) -> Result<(), Status> {
        if let Some(expected) = &self.auth_token {
            let auth_header = request.metadata().get("authorization").ok_or_else(|| {
                Status::unauthenticated(
                    "Authentication required: missing Authorization metadata header (set ZIGMA_RPC_TOKEN)",
                )
            })?;
            let auth_str = auth_header.to_str().map_err(|_| {
                Status::unauthenticated("Malformed Authorization metadata header: invalid ASCII")
            })?;
            let token = auth_str
                .strip_prefix("Bearer ")
                .or_else(|| auth_str.strip_prefix("bearer "))
                .unwrap_or(auth_str)
                .trim();
            if !constant_time_eq(token.as_bytes(), expected.as_bytes()) {
                return Err(Status::permission_denied(
                    "Authentication failed: ZIGMA_RPC_TOKEN mismatch on tunnel stream",
                ));
            }
        }
        Ok(())
    }
}

fn tunnel_error_to_status(err: TunnelError) -> Status {
    match err {
        TunnelError::TunnelNotFound(msg) => Status::not_found(msg),
        TunnelError::PermissionDenied(msg) => Status::permission_denied(msg),
        TunnelError::CircuitBreakerOpen { .. } | TunnelError::RateLimitExceeded { .. } => {
            Status::resource_exhausted(err.to_string())
        }
        TunnelError::PeerHalted(msg) => Status::failed_precondition(msg),
        TunnelError::CodecError(msg) => Status::invalid_argument(msg),
        TunnelError::AuthFailed(msg) => Status::unauthenticated(msg),
        TunnelError::LockPoisoned(msg) => Status::internal(msg),
    }
}

#[tonic::async_trait]
impl ZigmaTunnelService for ZigmaTunnelGrpcService {
    type OpenDuplexTunnelStream =
        Pin<Box<dyn Stream<Item = Result<TunnelFrame, Status>> + Send + 'static>>;

    async fn open_duplex_tunnel(
        &self,
        request: Request<Streaming<TunnelFrame>>,
    ) -> Result<Response<Self::OpenDuplexTunnelStream>, Status> {
        self.check_auth(&request)?;

        let peer_addr = request
            .remote_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|| "unknown-grpc-peer".to_string());
        let mut inbound = request.into_inner();
        let hub = Arc::clone(&self.hub);
        let claimed_tunnels = Arc::clone(&self.claimed_tunnels);
        let node_id = self.node_id.clone();
        let node_listen = self.node_listen.clone();
        let node_runtime = self.node_runtime.clone();
        let node_gpu_summary = self.node_gpu_summary.clone();
        let signing_key = self.auth_token.as_ref().map(|t| t.as_bytes().to_vec());

        let (out_tx, out_rx) = mpsc::channel::<Result<TunnelFrame, Status>>(128);
        let mut broadcast_rx = hub.subscribe_packets();

        tokio::spawn(async move {
            let mut active_lease: Option<TunnelSessionLease> = None;

            loop {
                tokio::select! {
                    inbound_res = inbound.message() => {
                        match inbound_res {
                            Ok(Some(frame)) => {
                                let decoded = match proto_frame_to_payload(&frame) {
                                    Ok(d) => d,
                                    Err(err) => {
                                        let _ = out_tx.send(Err(tunnel_error_to_status(err))).await;
                                        break;
                                    }
                                };
                                let (tunnel_id, _claimed_origin, payload) = decoded;

                                // Bind the stream immutably to its first `tunnel_id` and prevent
                                // cross-client tunnel hijacking.
                                if let Some(ref lease) = active_lease {
                                    if lease.tunnel_id != tunnel_id {
                                        let _ = out_tx
                                            .send(Err(Status::permission_denied(
                                                "Cannot switch tunnel_id mid-stream",
                                            )))
                                            .await;
                                        break;
                                    }
                                } else {
                                    match TunnelSessionLease::try_acquire(
                                        Arc::clone(&hub),
                                        Arc::clone(&claimed_tunnels),
                                        tunnel_id.clone(),
                                    ) {
                                        Ok(lease) => active_lease = Some(lease),
                                        Err(msg) => {
                                            let _ = out_tx
                                                .send(Err(Status::permission_denied(msg)))
                                                .await;
                                            break;
                                        }
                                    }
                                }

                                // Verify HMAC strictly against the server's authoritative key_epoch
                                // (never trust client-supplied metadata["key_epoch"] to downgrade).
                                if let Some(ref key) = signing_key {
                                    if frame.hmac_signature.is_empty() {
                                        let _ = out_tx
                                            .send(Err(Status::permission_denied(
                                                "Tunnel frame missing required HMAC signature",
                                            )))
                                            .await;
                                        break;
                                    }
                                    let authoritative_epoch = hub
                                        .get_connection(&tunnel_id)
                                        .map(|c| c.key_epoch)
                                        .unwrap_or(1);
                                    if !verify_frame_hmac(&frame, key, authoritative_epoch) {
                                        let _ = out_tx
                                            .send(Err(Status::permission_denied(
                                                "Tunnel frame HMAC verification failed",
                                            )))
                                            .await;
                                        break;
                                    }
                                }

                                // Enforce ProgramEnd origin on all inbound remote client frames so
                                // clients cannot spoof NodeEnd privileges or bypass ControlPriority.
                                let origin = TunnelEndpoint::ProgramEnd;

                                hub.ensure_inbound_connection(
                                    &tunnel_id,
                                    &node_id,
                                    &node_listen,
                                    &node_runtime,
                                    &node_gpu_summary,
                                    &peer_addr,
                                    TunnelProtocol::GrpcSharedMemIpc,
                                );

                                match hub.dispatch(&tunnel_id, origin, payload) {
                                    Ok(dispatched) => {
                                        // Generate an immediate Node-side acknowledgement frame when the
                                        // client sends a Handshake so the peer sees live confirmation.
                                        if let TunnelPacketPayload::Handshake { .. } = dispatched.payload {
                                            let (generation, kv_pairs) = hub.shared_kv().snapshot();
                                            let _ = hub.dispatch(
                                                &tunnel_id,
                                                TunnelEndpoint::NodeEnd,
                                                TunnelPacketPayload::StateSyncSnapshot {
                                                    generation,
                                                    kv_pairs,
                                                },
                                            );
                                        }
                                    }
                                    Err(err) => {
                                        if out_tx.send(Err(tunnel_error_to_status(err))).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            Ok(None) => break,
                            Err(status) => {
                                tracing::debug!("Inbound tunnel stream closed: {}", status);
                                break;
                            }
                        }
                    }
                    pkt_res = broadcast_rx.recv() => {
                        match pkt_res {
                            Ok(pkt) => {
                                let matches_session = active_lease
                                    .as_ref()
                                    .is_some_and(|lease| lease.tunnel_id == pkt.tunnel_id);
                                if matches_session && pkt.origin == TunnelEndpoint::NodeEnd {
                                    let epoch = hub
                                        .get_connection(&pkt.tunnel_id)
                                        .map(|c| c.key_epoch)
                                        .unwrap_or(1);
                                    match packet_to_proto_frame(&pkt, signing_key.as_deref(), epoch) {
                                        Ok(frame) => {
                                            if out_tx.send(Ok(frame)).await.is_err() {
                                                break;
                                            }
                                        }
                                        Err(err) => {
                                            let _ = out_tx.send(Err(tunnel_error_to_status(err))).await;
                                            break;
                                        }
                                    }
                                }
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                                tracing::warn!("Tunnel broadcast receiver lagged by {} packets", skipped);
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
        });

        let output_stream = stream::unfold(out_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(output_stream)))
    }
}

/// Service wrapper hosted inside `zigma-node` for optional JSON duplex socket & CLI parsing.
#[derive(Clone)]
pub struct NodeTunnelDaemon {
    hub: Arc<TunnelHub>,
    node_id: String,
    node_listen: String,
    node_runtime: String,
    node_gpu_summary: String,
    auth_token: Option<String>,
}

impl NodeTunnelDaemon {
    pub fn new(
        hub: Arc<TunnelHub>,
        node_id: impl Into<String>,
        node_listen: impl Into<String>,
        node_runtime: impl Into<String>,
        node_gpu_summary: impl Into<String>,
    ) -> Self {
        Self {
            hub,
            node_id: node_id.into(),
            node_listen: node_listen.into(),
            node_runtime: node_runtime.into(),
            node_gpu_summary: node_gpu_summary.into(),
            auth_token: None,
        }
    }

    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        let trimmed = token.into().trim().to_string();
        if !trimmed.is_empty() {
            self.auth_token = Some(trimmed);
        }
        self
    }

    #[allow(dead_code)]
    pub fn hub(&self) -> Arc<TunnelHub> {
        Arc::clone(&self.hub)
    }

    /// Starts an opt-in, bounded JSON-framed full-duplex TCP/IPC listener so local
    /// Python/IDE scripts can link directly and receive push callbacks from the Node.
    ///
    /// When `auth_token` is configured, the first frame MUST be a `Handshake` whose
    /// `auth_token_hash` equals SHA-256(`ZIGMA_RPC_TOKEN`) (verified in constant time).
    #[allow(dead_code)]
    pub async fn serve_json_duplex_socket(&self, bind_addr: SocketAddr) -> std::io::Result<()> {
        let listener = TcpListener::bind(bind_addr).await?;
        self.serve_json_duplex_listener(listener).await
    }

    /// Serves JSON duplex connections from a pre-bound `TcpListener` with bounded concurrency,
    /// handshake/idle timeouts, immutable tunnel-ID binding, and disconnect cleanup.
    pub async fn serve_json_duplex_listener(&self, listener: TcpListener) -> std::io::Result<()> {
        let hub = Arc::clone(&self.hub);
        let claimed_tunnels = Arc::new(Mutex::new(HashSet::new()));
        let conn_semaphore = Arc::new(Semaphore::new(MAX_JSON_DUPLEX_CONNECTIONS));
        let expected_hash = self
            .auth_token
            .as_deref()
            .map(hash_auth_token_for_handshake);
        let node_id = self.node_id.clone();
        let node_listen = self.node_listen.clone();
        let node_runtime = self.node_runtime.clone();
        let node_gpu_summary = self.node_gpu_summary.clone();

        loop {
            let (socket, peer_addr) = listener.accept().await?;
            let Ok(permit) = Arc::clone(&conn_semaphore).try_acquire_owned() else {
                let mut s = socket;
                let _ = write_json_error(&mut s, "maximum concurrent tunnel connections reached").await;
                continue;
            };
            let hub_conn = Arc::clone(&hub);
            let claimed_conn = Arc::clone(&claimed_tunnels);
            let expected_hash_conn = expected_hash.clone();
            let node_id_conn = node_id.clone();
            let node_listen_conn = node_listen.clone();
            let node_runtime_conn = node_runtime.clone();
            let node_gpu_conn = node_gpu_summary.clone();
            let mut broadcast_rx = hub_conn.subscribe_packets();

            tokio::spawn(async move {
                let _permit = permit;
                let (read_half, mut write_half) = socket.into_split();
                let mut reader = BufReader::new(read_half);
                let mut line_buf = Vec::with_capacity(4096);
                let mut authenticated = expected_hash_conn.is_none();
                let mut active_lease: Option<TunnelSessionLease> = None;

                loop {
                    line_buf.clear();
                    let read_timeout = if authenticated {
                        JSON_IDLE_TIMEOUT
                    } else {
                        JSON_HANDSHAKE_TIMEOUT
                    };
                    tokio::select! {
                        read_res = tokio::time::timeout(
                            read_timeout,
                            read_bounded_line(&mut reader, &mut line_buf, MAX_JSON_LINE_BYTES)
                        ) => {
                            match read_res {
                                Err(_) => {
                                    let _ = write_json_error(&mut write_half, "tunnel socket timed out").await;
                                    break;
                                }
                                Ok(Ok(0)) => break, // EOF
                                Ok(Ok(_)) => {
                                    let Ok(line_str) = std::str::from_utf8(&line_buf) else {
                                        let _ = write_json_error(&mut write_half, "invalid UTF-8 frame").await;
                                        break;
                                    };
                                    let trimmed = line_str.trim();
                                    if trimmed.is_empty() {
                                        continue;
                                    }
                                    let inbound = match serde_json::from_str::<InboundWireCommand>(trimmed) {
                                        Ok(cmd) => cmd,
                                        Err(e) => {
                                            let _ = write_json_error(&mut write_half, &format!("invalid JSON frame: {e}")).await;
                                            continue;
                                        }
                                    };

                                    if !authenticated {
                                        let Some(ref expected) = expected_hash_conn else {
                                            break;
                                        };
                                        let handshake_ok = match &inbound.payload {
                                            TunnelPacketPayload::Handshake { auth_token_hash, .. } => {
                                                constant_time_eq(
                                                    auth_token_hash.trim().as_bytes(),
                                                    expected.as_bytes(),
                                                )
                                            }
                                            _ => false,
                                        };
                                        if !handshake_ok {
                                            let _ = write_json_error(
                                                &mut write_half,
                                                "authentication failed: first frame must be Handshake with valid SHA-256 auth_token_hash",
                                            ).await;
                                            break;
                                        }
                                        authenticated = true;
                                    }

                                    if let Some(ref lease) = active_lease {
                                        if lease.tunnel_id != inbound.tunnel_id {
                                            let _ = write_json_error(
                                                &mut write_half,
                                                "cannot switch tunnel_id mid-connection",
                                            ).await;
                                            break;
                                        }
                                    } else {
                                        match TunnelSessionLease::try_acquire(
                                            Arc::clone(&hub_conn),
                                            Arc::clone(&claimed_conn),
                                            inbound.tunnel_id.clone(),
                                        ) {
                                            Ok(lease) => active_lease = Some(lease),
                                            Err(msg) => {
                                                let _ = write_json_error(&mut write_half, msg).await;
                                                break;
                                            }
                                        }
                                    }

                                    hub_conn.ensure_inbound_connection(
                                        &inbound.tunnel_id,
                                        &node_id_conn,
                                        &node_listen_conn,
                                        &node_runtime_conn,
                                        &node_gpu_conn,
                                        &peer_addr.to_string(),
                                        TunnelProtocol::TcpPortForward,
                                    );
                                    if let Err(err) = hub_conn.dispatch(
                                        &inbound.tunnel_id,
                                        TunnelEndpoint::ProgramEnd,
                                        inbound.payload,
                                    ) {
                                        let _ = write_json_error(&mut write_half, &err.to_string()).await;
                                    }
                                }
                                Ok(Err(err)) => {
                                    let _ = write_json_error(&mut write_half, &err.to_string()).await;
                                    break;
                                }
                            }
                        }
                        pkt_res = broadcast_rx.recv(), if authenticated => {
                            if let Ok(pkt) = pkt_res {
                                let matches_session = active_lease
                                    .as_ref()
                                    .is_some_and(|lease| lease.tunnel_id == pkt.tunnel_id);
                                if matches_session && pkt.origin == TunnelEndpoint::NodeEnd {
                                    if let Ok(mut serialized) = serde_json::to_vec(&pkt) {
                                        serialized.push(b'\n');
                                        if write_half.write_all(&serialized).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    /// Evaluates an interactive command entered on the Node End console bar:
    /// e.g. `tunnel --trigger-client-callback --event="checkpoint_saved"`
    #[allow(dead_code)]
    pub fn execute_node_cli_command(
        &self,
        tunnel_id: &str,
        raw_cmd: &str,
    ) -> Result<TunnelPacket, TunnelError> {
        let cmd = raw_cmd.trim();
        let event_arg =
            extract_flag_value(cmd, "--event").unwrap_or_else(|| "node_sync".to_string());
        let key_arg =
            extract_flag_value(cmd, "--key").unwrap_or_else(|| "ui_canvas_state".to_string());
        let val_arg = extract_flag_value(cmd, "--value").unwrap_or_else(|| "updated".to_string());

        if cmd.contains("--trigger-client-callback") {
            self.hub.dispatch(
                tunnel_id,
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::TriggerClientCallback {
                    callback_id: "client_event_hook".to_string(),
                    event_tag: event_arg,
                },
            )
        } else if cmd.contains("--mutate-state") {
            self.hub.dispatch(
                tunnel_id,
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::MutatePeerState {
                    key: key_arg,
                    value: val_arg,
                },
            )
        } else if cmd.contains("--halt") {
            self.hub.dispatch(
                tunnel_id,
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::HaltPeer {
                    reason: "Operator requested halt via zigma-node-cli".to_string(),
                },
            )
        } else if cmd.contains("--rekey") {
            self.hub.rekey_tunnel(tunnel_id)
        } else {
            self.hub.dispatch(
                tunnel_id,
                TunnelEndpoint::NodeEnd,
                TunnelPacketPayload::InjectClientEvent {
                    event_name: event_arg,
                    json_body: format!("{{\"cli\":{:?}}}", cmd),
                },
            )
        }
    }

    /// Evaluates a REPL expression entered on the Program End console bar:
    /// e.g. `zigma.node.execute_workflow("vision_lora")`
    #[allow(dead_code)]
    pub fn execute_program_repl_command(
        &self,
        tunnel_id: &str,
        raw_expr: &str,
    ) -> Result<TunnelPacket, TunnelError> {
        let expr = raw_expr.trim();
        if let Some(quoted) = extract_first_quoted(expr) {
            if expr.contains("execute_workflow") {
                return self.hub.dispatch(
                    tunnel_id,
                    TunnelEndpoint::ProgramEnd,
                    TunnelPacketPayload::ExecuteWorkflow {
                        workflow_id: quoted,
                        params: HashMap::new(),
                    },
                );
            } else if expr.contains("trigger_agent") {
                return self.hub.dispatch(
                    tunnel_id,
                    TunnelEndpoint::ProgramEnd,
                    TunnelPacketPayload::TriggerAgentTask {
                        task_name: quoted.clone(),
                        prompt: format!("REPL invocation: {}", quoted),
                    },
                );
            }
        }

        self.hub.dispatch(
            tunnel_id,
            TunnelEndpoint::ProgramEnd,
            TunnelPacketPayload::ExecuteWorkflow {
                workflow_id: if expr.is_empty() {
                    "zigma_pipeline".to_string()
                } else {
                    expr.to_string()
                },
                params: HashMap::new(),
            },
        )
    }
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<usize> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        if let Some(newline_pos) = available.iter().position(|&b| b == b'\n') {
            let take = newline_pos + 1;
            if total.saturating_add(take) > max_bytes {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "JSON tunnel frame exceeded max line length",
                ));
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            return Ok(total + take);
        }
        let len = available.len();
        if total.saturating_add(len) > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "JSON tunnel frame exceeded max line length",
            ));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
        total += len;
    }
}

async fn write_json_error<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    msg: &str,
) -> std::io::Result<()> {
    let payload = serde_json::json!({ "error": msg });
    let mut bytes =
        serde_json::to_vec(&payload).unwrap_or_else(|_| b"{\"error\":\"codec\"}\n".to_vec());
    bytes.push(b'\n');
    writer.write_all(&bytes).await
}

#[derive(serde::Deserialize)]
struct InboundWireCommand {
    tunnel_id: String,
    payload: TunnelPacketPayload,
}

#[allow(dead_code)]
fn extract_flag_value(cmd: &str, flag: &str) -> Option<String> {
    let prefix = format!("{}=", flag);
    for part in cmd.split_whitespace() {
        if let Some(rest) = part.strip_prefix(&prefix) {
            return Some(rest.trim_matches('"').trim_matches('\'').to_string());
        }
    }
    None
}

#[allow(dead_code)]
fn extract_first_quoted(expr: &str) -> Option<String> {
    let start = expr.find(['"', '\''])?;
    let quote_char = expr[start..].chars().next()?;
    let rest = &expr[start + quote_char.len_utf8()..];
    let end = rest.find(quote_char)?;
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpStream;
    use tonic::metadata::MetadataValue;
    use tonic::transport::Server;
    use zigma_core::zgeneration::zigma_tunnel_service_client::ZigmaTunnelServiceClient;
    use zigma_core::zgeneration::zigma_tunnel_service_server::ZigmaTunnelServiceServer;

    #[test]
    fn cli_and_repl_parsers_dispatch_expected_payloads() {
        let hub =
            TunnelHub::new_loopback_starter("test-node", "127.0.0.1:50051", "Metal", "Apple M4");
        let daemon = NodeTunnelDaemon::new(
            Arc::clone(&hub),
            "test-node",
            "127.0.0.1:50051",
            "Metal",
            "Apple M4",
        );
        let tid = "zt-local-loopback-01";

        let pkt = daemon
            .execute_program_repl_command(tid, "zigma.node.execute_workflow(\"vision_lora\")")
            .expect("repl workflow");
        assert!(matches!(
            pkt.payload,
            TunnelPacketPayload::ExecuteWorkflow { ref workflow_id, .. } if workflow_id == "vision_lora"
        ));

        let cb = daemon
            .execute_node_cli_command(
                tid,
                "tunnel --trigger-client-callback --event=\"checkpoint_saved\"",
            )
            .expect("cli callback");
        assert!(matches!(
            cb.payload,
            TunnelPacketPayload::TriggerClientCallback { ref event_tag, .. } if event_tag == "checkpoint_saved"
        ));
    }

    #[tokio::test]
    async fn grpc_duplex_tunnel_enforces_auth_and_roundtrips_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);

        let hub = TunnelHub::new_empty();
        let token = "zigma-test-secret-token";
        let grpc_svc = ZigmaTunnelGrpcService::new(
            Arc::clone(&hub),
            "test-node-01",
            addr.to_string(),
            "Metal",
            "Apple M4",
        )
        .with_auth_token(token);

        let server_handle = tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(ZigmaTunnelServiceServer::new(grpc_svc))
                .serve(addr)
                .await;
        });

        tokio::time::sleep(std::time::Duration::from_millis(80)).await;

        let endpoint = format!("http://{}", addr);
        let mut client = ZigmaTunnelServiceClient::connect(endpoint)
            .await
            .expect("connect");

        // 1. Unauthenticated request must fail with UNAUTHENTICATED
        let (_unauth_tx, unauth_rx) = mpsc::channel::<TunnelFrame>(4);
        let unauth_stream = stream::unfold(unauth_rx, |mut rx| async move {
            rx.recv().await.map(|f| (f, rx))
        });
        let unauth_res = client.open_duplex_tunnel(Request::new(unauth_stream)).await;
        assert!(unauth_res.is_err());
        assert_eq!(
            unauth_res.err().map(|s| s.code()),
            Some(tonic::Code::Unauthenticated)
        );

        // 2. Authenticated duplex stream succeeds and receives Node-side StateSyncSnapshot ack
        let (tx, rx) = mpsc::channel::<TunnelFrame>(16);
        let out_stream =
            stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|f| (f, rx)) });
        let mut req = Request::new(out_stream);
        let bearer: MetadataValue<_> = format!("Bearer {}", token).parse().expect("header");
        req.metadata_mut().insert("authorization", bearer);

        let mut inbound = client
            .open_duplex_tunnel(req)
            .await
            .expect("open duplex")
            .into_inner();

        let hs_pkt = TunnelPacket {
            packet_id: 1,
            tunnel_id: "zt-live-test-01".to_string(),
            origin: TunnelEndpoint::ProgramEnd,
            timestamp_hms: "00:00:00".to_string(),
            unix_ms: 0,
            wire_bytes: 0,
            redacted_pii_count: 0,
            payload: TunnelPacketPayload::Handshake {
                sdk_version: "zigma-test-1.0".to_string(),
                pid: 1234,
                auth_token_hash: hash_auth_token_for_handshake(token),
            },
        };
        let hs_frame =
            packet_to_proto_frame(&hs_pkt, Some(token.as_bytes()), 1).expect("encode hs");
        tx.send(hs_frame).await.expect("send hs");

        let reply = tokio::time::timeout(std::time::Duration::from_secs(3), inbound.message())
            .await
            .expect("timeout")
            .expect("grpc ok")
            .expect("some frame");
        let (tid, origin, payload) = proto_frame_to_payload(&reply).expect("decode reply");
        assert_eq!(tid, "zt-live-test-01");
        assert_eq!(origin, TunnelEndpoint::NodeEnd);
        assert!(matches!(
            payload,
            TunnelPacketPayload::StateSyncSnapshot { .. }
        ));

        // Verify the inbound peer was auto-registered on the Node hub
        assert!(hub.get_connection("zt-live-test-01").is_some());

        server_handle.abort();
    }

    #[tokio::test]
    async fn json_duplex_socket_requires_valid_handshake_token() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);

        let hub = TunnelHub::new_empty();
        let token = "zigma-json-token";
        let daemon = NodeTunnelDaemon::new(
            Arc::clone(&hub),
            "json-node",
            addr.to_string(),
            "CPU",
            "Test",
        )
        .with_auth_token(token);

        let server_handle = tokio::spawn(async move {
            let _ = daemon.serve_json_duplex_socket(addr).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;

        let mut sock = TcpStream::connect(addr).await.expect("connect");
        let bad_cmd = serde_json::json!({
            "tunnel_id": "zt-json-01",
            "payload": {
                "ExecuteWorkflow": { "workflow_id": "unauthorized", "params": {} }
            }
        });
        sock.write_all(format!("{}\n", bad_cmd).as_bytes())
            .await
            .expect("write");

        let mut reader = BufReader::new(sock);
        let mut resp = String::new();
        reader.read_line(&mut resp).await.expect("read error");
        assert!(resp.contains("authentication failed"));
        assert!(hub.get_connection("zt-json-01").is_none());

        server_handle.abort();
    }
}
