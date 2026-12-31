//! Opt-in Streamable HTTP POST MCP client & server transport (Slice B).
//!
//! Built directly on `tokio::net` HTTP/1.1 without deprecated HTTP+SSE (`GET` streams return
//! `405 Method Not Allowed`). Every request and response passes through [`http_guard`]
//! validators:
//! - localhost-first defaults (remote endpoints blocked unless `allow_remote: true` and `https://`)
//! - `Origin` allowlist checks
//! - `Content-Type: application/json`, `Content-Length`, and `MCP-Protocol-Version` vs
//!   `_meta.protocolVersion` consistency checks
//! - auth/token header redaction before logging
//!
//! Note: plain `http://` loopback connections run natively with zero extra TLS crates.
//! Remote `https://` client connections fail cleanly with `McpErrorCode::TransportError`
//! unless routed through a local TLS proxy or a future TLS-enabled client backend.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;

use crate::mcp::http_guard::{
    is_loopback_endpoint, redact_http_headers, validate_http_request_consistency, validate_origin,
    validate_streamable_http_endpoint, validate_supported_protocol_version,
};
use crate::mcp::protocol::{
    parse_namespaced_tool_id, wrap_untrusted_payload, McpContent, McpError, McpErrorCode,
    McpImplementationInfo, McpInitializeParams, McpInitializeResult, McpPromptDefinition,
    McpResourceContents, McpResourceDefinition, McpToolCall, McpToolDefinition, McpToolResult,
    DEFAULT_UNTRUSTED_TEXT_LIMIT, MCP_PROTOCOL_VERSION_LEGACY, MCP_PROTOCOL_VERSION_STATELESS,
};
use crate::mcp::runtime::McpToolExecutor;
use crate::mcp::stdio::{dispatch_server_request, McpServerHandler, MAX_STDIO_FRAME_BYTES};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const DEFAULT_HTTP_PATH: &str = "/mcp";

/// Parsed components of an `http://` endpoint URL.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpUrl {
    scheme: String,
    host: String,
    port: u16,
    path: String,
}

fn parse_http_url(url: &str) -> Result<ParsedHttpUrl, McpError> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else {
        return Err(McpError::new(
            McpErrorCode::InvalidParams,
            format!("Invalid Streamable HTTP endpoint '{url}' (expected http:// or https://)"),
        ));
    };

    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, DEFAULT_HTTP_PATH),
    };
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let default_port = if scheme == "https" { 443 } else { 80 };

    let (host, port) = if let Some(after) = host_port.strip_prefix('[') {
        let Some((ipv6, tail)) = after.split_once(']') else {
            return Err(McpError::new(
                McpErrorCode::InvalidParams,
                format!("Malformed IPv6 host in endpoint '{url}'"),
            ));
        };
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| {
                McpError::new(
                    McpErrorCode::InvalidParams,
                    format!("Invalid port in endpoint '{url}'"),
                )
            })?
        } else {
            default_port
        };
        (ipv6.to_string(), port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| {
            McpError::new(
                McpErrorCode::InvalidParams,
                format!("Invalid port in endpoint '{url}'"),
            )
        })?;
        (h.to_string(), port)
    } else {
        (host_port.to_string(), default_port)
    };

    if host.is_empty() {
        return Err(McpError::new(
            McpErrorCode::InvalidParams,
            format!("Missing host in endpoint '{url}'"),
        ));
    }

    Ok(ParsedHttpUrl {
        scheme: scheme.to_string(),
        host,
        port,
        path: if path.is_empty() {
            DEFAULT_HTTP_PATH.to_string()
        } else {
            path.to_string()
        },
    })
}

/// Configuration for [`StreamableHttpMcpClient`].
#[derive(Debug, Clone)]
pub struct StreamableHttpClientConfig {
    pub name: String,
    pub endpoint: String,
    pub headers: BTreeMap<String, String>,
    pub allow_remote: bool,
    pub protocol_version: String,
    pub origin: Option<String>,
    pub timeout: Duration,
    pub trusted: bool,
    pub try_stateless_discover: bool,
    /// Bounded reconnect/retry attempts for transient transport errors (502/503/504 or TCP drop).
    /// Never retries 4xx auth/origin/schema rejections or cancelled requests.
    pub max_retries: u32,
    /// Initial exponential backoff delay between retries.
    pub retry_base_backoff: Duration,
}

impl StreamableHttpClientConfig {
    pub fn new(name: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            endpoint: endpoint.into(),
            headers: BTreeMap::new(),
            allow_remote: false,
            protocol_version: MCP_PROTOCOL_VERSION_STATELESS.to_string(),
            origin: None,
            timeout: Duration::from_secs(15),
            trusted: false,
            try_stateless_discover: true,
            max_retries: 2,
            retry_base_backoff: Duration::from_millis(50),
        }
    }
}

/// Opt-in Streamable HTTP POST MCP client implementing [`McpToolExecutor`].
pub struct StreamableHttpMcpClient {
    config: StreamableHttpClientConfig,
    url: ParsedHttpUrl,
    next_id: AtomicI64,
    cancelled: Arc<AtomicBool>,
    server_info: Arc<Mutex<Option<McpInitializeResult>>>,
}

impl StreamableHttpMcpClient {
    /// Validates endpoint locality/policy and creates a client without connecting yet.
    pub fn new(config: StreamableHttpClientConfig) -> Result<Self, McpError> {
        validate_streamable_http_endpoint(&config.endpoint, config.allow_remote)
            .map_err(|e| McpError::new(McpErrorCode::PermissionDenied, e.to_string()))?;
        let url = parse_http_url(&config.endpoint)?;
        if url.scheme == "https" {
            return Err(McpError::new(
                McpErrorCode::TransportError,
                format!(
                    "Direct TLS client for '{}' is not compiled into zigma-governance; use a localhost HTTP endpoint or local TLS proxy",
                    config.endpoint
                ),
            ));
        }
        Ok(Self {
            config,
            url,
            next_id: AtomicI64::new(1),
            cancelled: Arc::new(AtomicBool::new(false)),
            server_info: Arc::new(Mutex::new(None)),
        })
    }

    /// Creates a client and performs `server/discover` (optional) / `initialize` handshake.
    pub async fn connect(config: StreamableHttpClientConfig) -> Result<Self, McpError> {
        let client = Self::new(config)?;
        client.handshake().await?;
        Ok(client)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn reset_cancel(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }

    pub async fn server_info(&self) -> Option<McpInitializeResult> {
        self.server_info.lock().await.clone()
    }

    async fn handshake(&self) -> Result<(), McpError> {
        if self.config.try_stateless_discover {
            let res = self
                .post_rpc(
                    "server/discover",
                    Some(serde_json::json!({
                        "_meta": { "protocolVersion": MCP_PROTOCOL_VERSION_STATELESS }
                    })),
                )
                .await;
            if let Ok(val) = res {
                if let Ok(parsed) = serde_json::from_value::<McpInitializeResult>(val) {
                    *self.server_info.lock().await = Some(parsed);
                    return Ok(());
                }
            }
        }

        let params = McpInitializeParams {
            protocol_version: MCP_PROTOCOL_VERSION_LEGACY.to_string(),
            capabilities: serde_json::json!({}),
            client_info: McpImplementationInfo {
                name: "zigma-mcp-http-client".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        };
        let val = self
            .post_rpc(
                "initialize",
                Some(
                    serde_json::to_value(params)
                        .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?,
                ),
            )
            .await?;
        let parsed: McpInitializeResult = serde_json::from_value(val).map_err(|e| {
            McpError::new(
                McpErrorCode::InvalidRequest,
                format!(
                    "Invalid initialize response from '{}': {e}",
                    self.config.name
                ),
            )
        })?;
        *self.server_info.lock().await = Some(parsed);
        Ok(())
    }

    /// Sends one UTF-8 JSON-RPC 2.0 POST request and validates the response headers & body.
    pub async fn post_rpc(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, McpError> {
        if self.cancelled.load(Ordering::SeqCst) {
            return Err(McpError::new(
                McpErrorCode::Cancelled,
                format!(
                    "Streamable HTTP request '{method}' to '{}' was cancelled",
                    self.config.name
                ),
            ));
        }

        let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut params_obj = match params {
            Some(serde_json::Value::Object(map)) => map,
            Some(other) => {
                let mut m = serde_json::Map::new();
                m.insert("value".to_string(), other);
                m
            }
            None => serde_json::Map::new(),
        };
        let meta = params_obj
            .entry("_meta".to_string())
            .or_insert_with(|| serde_json::json!({}));
        if let Some(meta_map) = meta.as_object_mut() {
            meta_map
                .entry("protocolVersion".to_string())
                .or_insert_with(|| serde_json::Value::String(self.config.protocol_version.clone()));
        }

        let body_value = serde_json::json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params_obj,
        });
        let body_bytes = serde_json::to_vec(&body_value)
            .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;

        // Build redacted debug snapshot of headers so secrets never hit logs.
        let safe_headers = redact_http_headers(&self.config.headers);
        tracing::debug!(
            mcp_server = %self.config.name,
            endpoint = %self.config.endpoint,
            method = %method,
            headers = ?safe_headers,
            "sending Streamable HTTP MCP POST"
        );

        let host_header = if self.url.host.contains(':') {
            format!("[{}]:{}", self.url.host, self.url.port)
        } else {
            format!("{}:{}", self.url.host, self.url.port)
        };
        let mut raw_req = format!(
            "POST {} HTTP/1.1\r\n\
             Host: {host_header}\r\n\
             Content-Type: application/json\r\n\
             Accept: application/json\r\n\
             MCP-Protocol-Version: {}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n",
            self.url.path,
            self.config.protocol_version,
            body_bytes.len()
        );
        if let Some(ref origin) = self.config.origin {
            raw_req.push_str(&format!("Origin: {origin}\r\n"));
        }
        for (k, v) in &self.config.headers {
            if k.contains('\r') || k.contains('\n') || v.contains('\r') || v.contains('\n') {
                return Err(McpError::new(
                    McpErrorCode::InvalidParams,
                    format!("Header '{k}' contains forbidden CR/LF characters"),
                ));
            }
            let lower = k.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "host" | "content-length" | "content-type" | "accept" | "connection"
            ) {
                continue;
            }
            raw_req.push_str(&format!("{k}: {v}\r\n"));
        }
        raw_req.push_str("\r\n");

        let addr = format!("{}:{}", self.url.host, self.url.port);
        let server_name = self.config.name.clone();
        let timeout_dur = self.config.timeout;
        let expected_version = self.config.protocol_version.clone();

        let max_attempts = self.config.max_retries.saturating_add(1);
        let mut last_err = None;
        for attempt in 0..max_attempts {
            if self.cancelled.load(Ordering::SeqCst) {
                return Err(McpError::new(
                    McpErrorCode::Cancelled,
                    format!(
                        "Streamable HTTP request '{method}' to '{}' was cancelled",
                        self.config.name
                    ),
                ));
            }
            match self
                .post_rpc_once(
                    method,
                    req_id,
                    &raw_req,
                    &body_bytes,
                    &addr,
                    &server_name,
                    timeout_dur,
                    &expected_version,
                )
                .await
            {
                Ok(val) => return Ok(val),
                Err((err, retryable)) => {
                    let can_retry = retryable && attempt + 1 < max_attempts;
                    if !can_retry {
                        return Err(err);
                    }
                    let shift = attempt.min(6);
                    let delay = self.config.retry_base_backoff.saturating_mul(1u32 << shift);
                    tracing::debug!(
                        mcp_server = %self.config.name,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        error = %err,
                        "retrying transient Streamable HTTP MCP error"
                    );
                    last_err = Some(err);
                    tokio::time::sleep(delay).await;
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            McpError::new(
                McpErrorCode::TransportError,
                "Streamable HTTP request failed",
            )
        }))
    }

    async fn post_rpc_once(
        &self,
        method: &str,
        req_id: i64,
        raw_req: &str,
        body_bytes: &[u8],
        addr: &str,
        server_name: &str,
        timeout_dur: Duration,
        expected_version: &str,
    ) -> Result<serde_json::Value, (McpError, bool)> {
        let raw_req = raw_req.to_string();
        let body_bytes = body_bytes.to_vec();
        let addr = addr.to_string();
        let server_name = server_name.to_string();
        let expected_version = expected_version.to_string();

        let fut = async move {
            let mut stream = TcpStream::connect(&addr).await.map_err(|e| {
                (
                    McpError::new(
                        McpErrorCode::TransportError,
                        format!(
                            "Failed connecting to MCP HTTP server '{server_name}' ({addr}): {e}"
                        ),
                    ),
                    true,
                )
            })?;
            stream.write_all(raw_req.as_bytes()).await.map_err(|e| {
                (
                    McpError::new(
                        McpErrorCode::TransportError,
                        format!("Failed writing HTTP headers to '{server_name}': {e}"),
                    ),
                    true,
                )
            })?;
            stream.write_all(&body_bytes).await.map_err(|e| {
                (
                    McpError::new(
                        McpErrorCode::TransportError,
                        format!("Failed writing HTTP body to '{server_name}': {e}"),
                    ),
                    true,
                )
            })?;
            stream.flush().await.map_err(|e| {
                (
                    McpError::new(
                        McpErrorCode::TransportError,
                        format!("Failed flushing HTTP request to '{server_name}': {e}"),
                    ),
                    true,
                )
            })?;

            let mut reader = BufReader::new(stream);
            let (status_code, headers, resp_body) = read_http_response(&mut reader)
                .await
                .map_err(|e| (e, true))?;
            if status_code == 401 {
                return Err((
                    McpError::new(
                        McpErrorCode::Unauthorized,
                        format!("MCP HTTP server '{server_name}' rejected authorization (401)"),
                    ),
                    false,
                ));
            }
            if status_code == 403 {
                return Err((
                    McpError::new(
                        McpErrorCode::PermissionDenied,
                        format!("MCP HTTP server '{server_name}' denied request (403)"),
                    ),
                    false,
                ));
            }
            if !(200..300).contains(&status_code) {
                let retryable = matches!(status_code, 502..=504);
                return Err((
                    McpError::new(
                        McpErrorCode::TransportError,
                        format!(
                            "MCP HTTP server '{server_name}' returned HTTP {status_code}: {}",
                            String::from_utf8_lossy(&resp_body)
                                .chars()
                                .take(256)
                                .collect::<String>()
                        ),
                    ),
                    retryable,
                ));
            }

            let resp_json = validate_http_request_consistency(
                headers.get("content-type").map(String::as_str),
                headers.get("content-length").map(String::as_str),
                headers
                    .get("mcp-protocol-version")
                    .map(String::as_str)
                    .or(Some(expected_version.as_str())),
                &resp_body,
            )
            .map_err(|e| {
                (
                    McpError::new(
                        McpErrorCode::InvalidRequest,
                        format!("Response consistency check failed for '{server_name}': {e}"),
                    ),
                    false,
                )
            })?;

            if let Some(err_val) = resp_json.get("error").filter(|v| !v.is_null()) {
                let msg = err_val
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("remote MCP HTTP error")
                    .to_string();
                let code = err_val
                    .get("code")
                    .and_then(|v| v.as_i64())
                    .map(map_http_mcp_error_code)
                    .unwrap_or(McpErrorCode::ToolExecutionError);
                return Err((McpError::new(code, msg), false));
            }

            if let Some(resp_id) = resp_json.get("id").and_then(|v| v.as_i64()) {
                if resp_id != req_id {
                    return Err((
                        McpError::new(
                            McpErrorCode::InvalidRequest,
                            format!(
                                "MCP HTTP response id mismatch from '{server_name}': expected {req_id}, got {resp_id}"
                            ),
                        ),
                        false,
                    ));
                }
            }

            Ok(resp_json
                .get("result")
                .cloned()
                .unwrap_or(serde_json::Value::Null))
        };

        tokio::time::timeout(timeout_dur, fut).await.map_err(|_| {
            (
                McpError::new(
                    McpErrorCode::Timeout,
                    format!(
                        "Streamable HTTP request '{method}' to '{}' timed out after {}ms",
                        self.config.name,
                        timeout_dur.as_millis()
                    ),
                ),
                true,
            )
        })?
    }

    pub async fn list_resources(&self) -> Result<Vec<McpResourceDefinition>, McpError> {
        let val = self.post_rpc("resources/list", None).await?;
        let arr = val
            .get("resources")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid resources/list response from '{}': {e}",
                    self.config.name
                ),
            )
        })
    }

    pub async fn read_resource(&self, uri: &str) -> Result<Vec<McpResourceContents>, McpError> {
        let val = self
            .post_rpc("resources/read", Some(serde_json::json!({ "uri": uri })))
            .await?;
        let arr = val
            .get("contents")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid resources/read response from '{}': {e}",
                    self.config.name
                ),
            )
        })
    }

    pub async fn list_prompts(&self) -> Result<Vec<McpPromptDefinition>, McpError> {
        let val = self.post_rpc("prompts/list", None).await?;
        let arr = val
            .get("prompts")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid prompts/list response from '{}': {e}",
                    self.config.name
                ),
            )
        })
    }
}

#[async_trait::async_trait]
impl McpToolExecutor for StreamableHttpMcpClient {
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        let val = self.post_rpc("tools/list", None).await?;
        let arr = val
            .get("tools")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        let tools: Vec<McpToolDefinition> = serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid tools/list response from '{}': {e}",
                    self.config.name
                ),
            )
        })?;
        Ok(tools
            .into_iter()
            .map(|t| t.namespaced_untrusted(&self.config.name))
            .collect())
    }

    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        let raw_tool_name = if let Some((srv, tool)) = parse_namespaced_tool_id(&call.name) {
            if srv != self.config.name {
                return Err(McpError::new(
                    McpErrorCode::MethodNotFound,
                    format!(
                        "Tool '{}' belongs to server '{srv}', not '{}'",
                        call.name, self.config.name
                    ),
                ));
            }
            tool
        } else {
            call.name.as_str()
        };

        let mut params = serde_json::json!({
            "name": raw_tool_name,
            "arguments": call.arguments,
        });
        if let (Some(meta), Some(obj)) = (call.meta.as_ref(), params.as_object_mut()) {
            obj.insert("_meta".to_string(), meta.clone());
        }

        let val = self.post_rpc("tools/call", Some(params)).await?;
        let mut res: McpToolResult = serde_json::from_value(val).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid tools/call response from '{}': {e}",
                    self.config.name
                ),
            )
        })?;

        if !self.config.trusted {
            let source = format!("mcp.{}.{}", self.config.name, raw_tool_name);
            res.content = res
                .content
                .into_iter()
                .map(|item| match item {
                    McpContent::Text { text } => McpContent::Text {
                        text: wrap_untrusted_payload(&source, &text, DEFAULT_UNTRUSTED_TEXT_LIMIT),
                    },
                    McpContent::Resource { uri, text, blob } => McpContent::Resource {
                        uri,
                        text: text.map(|t| {
                            wrap_untrusted_payload(&source, &t, DEFAULT_UNTRUSTED_TEXT_LIMIT)
                        }),
                        blob,
                    },
                    other => other,
                })
                .collect();
        }

        Ok(res)
    }
}

/// Configuration for the opt-in localhost-first Streamable HTTP MCP server.
#[derive(Debug, Clone)]
pub struct StreamableHttpServerConfig {
    pub bind_addr: SocketAddr,
    pub path: String,
    pub allowed_origins: Vec<String>,
    pub allow_non_loopback_bind: bool,
    /// Optional bearer token read from environment variable (never stored in argv).
    pub bearer_token: Option<String>,
    pub protocol_version: String,
    pub max_body_bytes: usize,
    /// Per-connection HTTP request read timeout to mitigate slowloris/stalled clients.
    pub read_timeout: Duration,
    /// Fail closed on non-initialize/non-discover POSTs missing `MCP-Protocol-Version`.
    pub require_protocol_version: bool,
}

impl StreamableHttpServerConfig {
    pub fn loopback_default() -> Self {
        Self {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 8787)),
            path: DEFAULT_HTTP_PATH.to_string(),
            allowed_origins: Vec::new(),
            allow_non_loopback_bind: false,
            bearer_token: None,
            protocol_version: MCP_PROTOCOL_VERSION_STATELESS.to_string(),
            max_body_bytes: MAX_STDIO_FRAME_BYTES,
            read_timeout: Duration::from_secs(30),
            require_protocol_version: true,
        }
    }
}

/// Handle returned by [`start_streamable_http_server`] for tests and clean shutdown.
pub struct StreamableHttpServerHandle {
    pub local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}

impl StreamableHttpServerHandle {
    pub fn endpoint_url(&self, path: &str) -> String {
        format!("http://{}{}", self.local_addr, path)
    }

    pub fn shutdown(self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.task.abort();
    }
}

/// Starts a Streamable HTTP POST MCP server enforcing `http_guard` on every request.
pub async fn start_streamable_http_server<H: McpServerHandler + 'static>(
    config: StreamableHttpServerConfig,
    handler: Arc<H>,
) -> Result<StreamableHttpServerHandle, McpError> {
    let bind_url = format!("http://{}", config.bind_addr);
    if !is_loopback_endpoint(&bind_url) && !config.allow_non_loopback_bind {
        return Err(McpError::new(
            McpErrorCode::PermissionDenied,
            format!(
                "Refusing to bind Streamable HTTP MCP server to non-loopback address '{}' without explicit opt-in",
                config.bind_addr
            ),
        ));
    }

    let listener = TcpListener::bind(config.bind_addr).await.map_err(|e| {
        McpError::new(
            McpErrorCode::TransportError,
            format!(
                "Failed binding Streamable HTTP MCP server on {}: {e}",
                config.bind_addr
            ),
        )
    })?;
    let local_addr = listener.local_addr().map_err(|e| {
        McpError::new(
            McpErrorCode::TransportError,
            format!("Failed reading bound address: {e}"),
        )
    })?;

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = shutdown.clone();
    let cfg = Arc::new(config);

    let task = tokio::spawn(async move {
        while !shutdown_flag.load(Ordering::SeqCst) {
            let Ok((stream, _peer)) = listener.accept().await else {
                break;
            };
            let cfg_c = cfg.clone();
            let handler_c = handler.clone();
            tokio::spawn(async move {
                let _ = handle_http_connection(stream, cfg_c, handler_c).await;
            });
        }
    });

    Ok(StreamableHttpServerHandle {
        local_addr,
        shutdown,
        task,
    })
}

async fn handle_http_connection<H: McpServerHandler + ?Sized>(
    stream: TcpStream,
    config: Arc<StreamableHttpServerConfig>,
    handler: Arc<H>,
) -> std::io::Result<()> {
    let (r, mut w) = stream.into_split();
    let mut reader = BufReader::new(r);

    let (method, path, headers, body) = match tokio::time::timeout(
        config.read_timeout,
        read_http_request(&mut reader, config.max_body_bytes),
    )
    .await
    {
        Ok(Ok(req)) => req,
        Ok(Err((status, msg))) => {
            return write_http_json_error(&mut w, status, &config.protocol_version, -32600, &msg)
                .await;
        }
        Err(_) => {
            return write_http_json_error(
                &mut w,
                408,
                &config.protocol_version,
                McpErrorCode::Timeout as i32,
                "HTTP request read timed out",
            )
            .await;
        }
    };

    if path != config.path {
        return write_http_json_error(
            &mut w,
            404,
            &config.protocol_version,
            -32601,
            &format!("Unknown MCP endpoint path '{path}'"),
        )
        .await;
    }

    // Never serve deprecated HTTP+SSE GET streams.
    if method != "POST" {
        return write_http_json_error(
            &mut w,
            405,
            &config.protocol_version,
            -32600,
            "Only POST is supported on Streamable HTTP MCP endpoint (HTTP+SSE is disabled)",
        )
        .await;
    }

    // Origin validation
    if let Err(err) = validate_origin(
        headers.get("origin").map(String::as_str),
        &config.allowed_origins,
    ) {
        return write_http_json_error(
            &mut w,
            403,
            &config.protocol_version,
            McpErrorCode::PermissionDenied as i32,
            &err.to_string(),
        )
        .await;
    }

    // Optional bearer token authentication (constant-time byte comparison)
    if let Some(ref expected_token) = config.bearer_token {
        let provided = headers
            .get("authorization")
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .unwrap_or("");
        if !ct_eq_bytes(provided.as_bytes(), expected_token.as_bytes()) {
            return write_http_json_error(
                &mut w,
                401,
                &config.protocol_version,
                McpErrorCode::Unauthorized as i32,
                "Missing or invalid Bearer token",
            )
            .await;
        }
    }

    // Header/body consistency validation via http_guard
    let parsed = match validate_http_request_consistency(
        headers.get("content-type").map(String::as_str),
        headers.get("content-length").map(String::as_str),
        headers.get("mcp-protocol-version").map(String::as_str),
        &body,
    ) {
        Ok(v) => v,
        Err(err) => {
            return write_http_json_error(
                &mut w,
                400,
                &config.protocol_version,
                McpErrorCode::InvalidRequest as i32,
                &err.to_string(),
            )
            .await;
        }
    };

    let Some(obj) = parsed.as_object() else {
        return write_http_json_error(
            &mut w,
            400,
            &config.protocol_version,
            McpErrorCode::InvalidRequest as i32,
            "JSON-RPC body must be an object",
        )
        .await;
    };

    let rpc_method = obj.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = obj.get("params").cloned();
    let Some(id_val) = obj.get("id").cloned() else {
        // Notification (no id): accept cleanly with empty 202.
        let resp = format!(
            "HTTP/1.1 202 Accepted\r\nMCP-Protocol-Version: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            config.protocol_version
        );
        w.write_all(resp.as_bytes()).await?;
        w.flush().await?;
        return Ok(());
    };

    if rpc_method.is_empty() {
        return write_http_json_error(
            &mut w,
            400,
            &config.protocol_version,
            McpErrorCode::InvalidRequest as i32,
            "JSON-RPC request missing method",
        )
        .await;
    }

    // Post-initialize fail-closed protocol version check.
    let is_handshake = rpc_method == "initialize" || rpc_method == "server/discover";
    let header_ver = headers.get("mcp-protocol-version").map(String::as_str);
    let body_ver = params
        .as_ref()
        .and_then(|p| p.get("_meta"))
        .and_then(|m| m.get("protocolVersion"))
        .and_then(|v| v.as_str());
    if !is_handshake && config.require_protocol_version {
        let Some(hv) = header_ver.filter(|s| !s.trim().is_empty()) else {
            return write_http_json_error(
                &mut w,
                400,
                &config.protocol_version,
                McpErrorCode::InvalidRequest as i32,
                "Missing required MCP-Protocol-Version header on post-initialize request",
            )
            .await;
        };
        if let Err(err) = validate_supported_protocol_version(hv) {
            return write_http_json_error(
                &mut w,
                400,
                &config.protocol_version,
                McpErrorCode::InvalidRequest as i32,
                &err.to_string(),
            )
            .await;
        }
    } else if let Some(hv) = header_ver.filter(|s| !s.trim().is_empty()) {
        if let Err(err) = validate_supported_protocol_version(hv) {
            return write_http_json_error(
                &mut w,
                400,
                &config.protocol_version,
                McpErrorCode::InvalidRequest as i32,
                &err.to_string(),
            )
            .await;
        }
    }
    if let Some(bv) = body_ver.filter(|s| !s.trim().is_empty()) {
        if let Err(err) = validate_supported_protocol_version(bv) {
            return write_http_json_error(
                &mut w,
                400,
                &config.protocol_version,
                McpErrorCode::InvalidRequest as i32,
                &err.to_string(),
            )
            .await;
        }
    }

    let response_version = header_ver
        .map(str::to_string)
        .unwrap_or_else(|| config.protocol_version.clone());

    let payload = match dispatch_server_request(handler.as_ref(), rpc_method, params).await {
        Ok(result) => serde_json::json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": result,
        }),
        Err(err) => serde_json::json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "error": {
                "code": err.code as i32,
                "message": err.message,
            }
        }),
    };

    write_http_json(&mut w, 200, &response_version, &payload).await
}

async fn read_bounded_header_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<String, (u16, String)> {
    let mut out = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|e| (400, format!("Failed reading HTTP header line: {e}")))?;
        if available.is_empty() {
            break;
        }
        let pos = available.iter().position(|&b| b == b'\n');
        let take = pos.map(|i| i + 1).unwrap_or(available.len());
        if out.len().saturating_add(take) > max_bytes {
            return Err((431, "HTTP header line exceeds limit".into()));
        }
        out.extend_from_slice(&available[..take]);
        reader.consume(take);
        if pos.is_some() {
            break;
        }
    }
    String::from_utf8(out).map_err(|_| (400, "HTTP headers must be valid UTF-8".into()))
}

async fn read_http_request<R: AsyncBufReadExt + AsyncReadExt + Unpin>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<(String, String, BTreeMap<String, String>, Vec<u8>), (u16, String)> {
    let mut header_bytes = 0usize;
    let request_line = read_bounded_header_line(reader, MAX_HTTP_HEADER_BYTES).await?;
    if request_line.is_empty() {
        return Err((400, "Empty HTTP request".into()));
    }
    header_bytes += request_line.len();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let target = parts.next().unwrap_or("");
    let path = target.split('?').next().unwrap_or("/").to_string();

    let mut headers = BTreeMap::new();
    loop {
        let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(header_bytes);
        if remaining == 0 {
            return Err((431, "HTTP headers exceed limit".into()));
        }
        let line = read_bounded_header_line(reader, remaining).await?;
        if line.is_empty() {
            break;
        }
        header_bytes += line.len();
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                if let Some(prev) = headers.get(&key) {
                    if prev != &val {
                        return Err((400, "Conflicting duplicate Content-Length headers".into()));
                    }
                }
            }
            headers.insert(key, val);
        }
    }

    if headers.contains_key("transfer-encoding") {
        return Err((
            400,
            "Transfer-Encoding is not supported; send explicit Content-Length".into(),
        ));
    }

    let content_length = match headers.get("content-length") {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| (400, format!("Invalid Content-Length header '{raw}'")))?,
        None => 0,
    };
    if content_length > max_body_bytes {
        return Err((
            413,
            format!("Request body ({content_length} bytes) exceeds max {max_body_bytes} bytes"),
        ));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .await
            .map_err(|e| (400, format!("Truncated HTTP request body: {e}")))?;
    }
    Ok((method, path, headers, body))
}

async fn read_http_response<R: AsyncBufReadExt + AsyncReadExt + Unpin>(
    reader: &mut R,
) -> Result<(u16, BTreeMap<String, String>, Vec<u8>), McpError> {
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line).await.map_err(|e| {
        McpError::new(
            McpErrorCode::TransportError,
            format!("Failed reading HTTP status line: {e}"),
        )
    })?;
    if n == 0 {
        return Err(McpError::new(
            McpErrorCode::TransportError,
            "MCP HTTP server closed connection without response",
        ));
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            McpError::new(
                McpErrorCode::InvalidRequest,
                format!("Malformed HTTP status line: {}", status_line.trim()),
            )
        })?;

    let mut headers = BTreeMap::new();
    let mut header_bytes = n;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).await.map_err(|e| {
            McpError::new(
                McpErrorCode::TransportError,
                format!("Failed reading HTTP response headers: {e}"),
            )
        })?;
        if read == 0 {
            break;
        }
        header_bytes += read;
        if header_bytes > MAX_HTTP_HEADER_BYTES {
            return Err(McpError::new(
                McpErrorCode::TransportError,
                "HTTP response headers exceeded limit",
            ));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let body = if let Some(len_str) = headers.get("content-length") {
        let len = len_str.parse::<usize>().map_err(|_| {
            McpError::new(
                McpErrorCode::InvalidRequest,
                format!("Invalid Content-Length header '{len_str}'"),
            )
        })?;
        if len > MAX_STDIO_FRAME_BYTES {
            return Err(McpError::new(
                McpErrorCode::TransportError,
                "HTTP response body exceeded limit",
            ));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader.read_exact(&mut buf).await.map_err(|e| {
                McpError::new(
                    McpErrorCode::TransportError,
                    format!("Truncated HTTP response body: {e}"),
                )
            })?;
        }
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .take((MAX_STDIO_FRAME_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .await
            .map_err(|e| {
                McpError::new(
                    McpErrorCode::TransportError,
                    format!("Failed reading HTTP response body: {e}"),
                )
            })?;
        buf
    };

    Ok((status_code, headers, body))
}

async fn write_http_json<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    status: u16,
    protocol_version: &str,
    payload: &serde_json::Value,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization error\"}}".to_vec());
    let reason = http_reason(status);
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         MCP-Protocol-Version: {protocol_version}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(head.as_bytes()).await?;
    writer.write_all(&body).await?;
    writer.flush().await
}

async fn write_http_json_error<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    status: u16,
    protocol_version: &str,
    code: i32,
    message: &str,
) -> std::io::Result<()> {
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": serde_json::Value::Null,
        "error": {
            "code": code,
            "message": message,
        }
    });
    write_http_json(writer, status, protocol_version, &payload).await
}

fn http_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        _ => "Error",
    }
}

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn map_http_mcp_error_code(code: i64) -> McpErrorCode {
    match code {
        -32700 => McpErrorCode::ParseError,
        -32600 => McpErrorCode::InvalidRequest,
        -32601 => McpErrorCode::MethodNotFound,
        -32602 => McpErrorCode::InvalidParams,
        -32603 => McpErrorCode::InternalError,
        -32001 => McpErrorCode::CircuitBreakerTripped,
        -32002 => McpErrorCode::BudgetExhausted,
        -32003 => McpErrorCode::Unauthorized,
        -32004 => McpErrorCode::SchemaValidationFailed,
        -32005 => McpErrorCode::PermissionDenied,
        -32006 => McpErrorCode::TenantViolation,
        -32007 => McpErrorCode::TransportError,
        -32008 => McpErrorCode::Timeout,
        -32009 => McpErrorCode::Cancelled,
        _ => McpErrorCode::ToolExecutionError,
    }
}
