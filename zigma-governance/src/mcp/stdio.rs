//! Strict UTF-8 JSON-RPC 2.0 `stdio` MCP client and server transports.
//!
//! Security guarantees:
//! - Client clears host environment (`env_clear()`) before spawning subprocesses;
//!   only explicitly configured `env` pairs and `inherit_env` names are forwarded.
//! - Subprocess `stderr` is drained into a bounded buffer and never mixed into `stdout`.
//! - Both client and server enforce a maximum frame size and strict newline-delimited UTF-8 JSON-RPC 2.0.
//! - Every request supports timeouts and cooperative cancellation.
//! - External tool definitions and results returned by `StdioMcpClient` are marked untrusted.

use std::collections::{BTreeMap, VecDeque};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::mcp::protocol::{
    parse_namespaced_tool_id, wrap_untrusted_payload, McpContent, McpError, McpErrorCode,
    McpImplementationInfo, McpInitializeParams, McpInitializeResult, McpPromptDefinition,
    McpResourceContents, McpResourceDefinition, McpServerCapabilities, McpToolCall,
    McpToolDefinition, McpToolResult, RequestId, DEFAULT_UNTRUSTED_TEXT_LIMIT,
    MCP_PROTOCOL_VERSION_LEGACY, MCP_PROTOCOL_VERSION_STATELESS,
};
use crate::mcp::runtime::McpToolExecutor;

/// Maximum JSON-RPC message line length accepted on `stdio` (16 MiB).
pub const MAX_STDIO_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Maximum stderr lines retained in memory per subprocess for diagnostics.
const MAX_STDERR_LINES: usize = 64;

/// Scoped launch configuration for a `stdio` MCP subprocess.
#[derive(Debug, Clone)]
pub struct StdioServerLaunch {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub cwd: Option<String>,
    pub env: BTreeMap<String, String>,
    pub inherit_env: Vec<String>,
    pub timeout: Duration,
    /// When `true`, tries `server/discover` (`2026-07-28`) first and falls back to `initialize`.
    pub try_stateless_discover: bool,
    /// When `false`, descriptions and responses are marked/wrapped as untrusted.
    pub trusted: bool,
}

impl StdioServerLaunch {
    pub fn new(name: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            command: command.into(),
            args: Vec::new(),
            cwd: None,
            env: BTreeMap::new(),
            inherit_env: Vec::new(),
            timeout: Duration::from_secs(15),
            try_stateless_discover: false,
            trusted: false,
        }
    }
}

struct StdioIo {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Managed `stdio` MCP subprocess client implementing [`McpToolExecutor`].
pub struct StdioMcpClient {
    server_name: String,
    trusted: bool,
    timeout: Duration,
    io: Arc<Mutex<StdioIo>>,
    child: Arc<Mutex<Child>>,
    stderr_tail: Arc<std::sync::Mutex<VecDeque<String>>>,
    next_id: AtomicI64,
    cancelled: Arc<AtomicBool>,
    server_info: Arc<Mutex<Option<McpInitializeResult>>>,
}

impl StdioMcpClient {
    /// Spawns a `stdio` MCP server subprocess with a strictly scoped environment and
    /// completes the protocol handshake (`initialize`, with optional `server/discover` probe).
    pub async fn spawn(config: StdioServerLaunch) -> Result<Self, McpError> {
        if config.command.trim().is_empty() {
            return Err(McpError::new(
                McpErrorCode::InvalidParams,
                "stdio MCP server command must not be empty",
            ));
        }

        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            // Strict env isolation: never pass the full host environment implicitly.
            .env_clear();

        if let Some(ref cwd) = config.cwd {
            cmd.current_dir(cwd);
        }
        for key in &config.inherit_env {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        for (k, v) in &config.env {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn().map_err(|e| {
            McpError::new(
                McpErrorCode::TransportError,
                format!(
                    "Failed spawning MCP server '{}' ({}): {e}",
                    config.name, config.command
                ),
            )
        })?;

        let stdin = child.stdin.take().ok_or_else(|| {
            McpError::new(
                McpErrorCode::TransportError,
                format!("MCP server '{}' missing stdin pipe", config.name),
            )
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            McpError::new(
                McpErrorCode::TransportError,
                format!("MCP server '{}' missing stdout pipe", config.name),
            )
        })?;
        let stderr = child.stderr.take();

        let stderr_tail = Arc::new(std::sync::Mutex::new(VecDeque::with_capacity(
            MAX_STDERR_LINES,
        )));
        if let Some(stderr_pipe) = stderr {
            let tail = stderr_tail.clone();
            let sname = config.name.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr_pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(mcp_server = %sname, "mcp stderr: {line}");
                    if let Ok(mut buf) = tail.lock() {
                        if buf.len() >= MAX_STDERR_LINES {
                            let _ = buf.pop_front();
                        }
                        buf.push_back(line);
                    }
                }
            });
        }

        let client = Self {
            server_name: config.name,
            trusted: config.trusted,
            timeout: config.timeout,
            io: Arc::new(Mutex::new(StdioIo {
                stdin,
                stdout: BufReader::new(stdout),
            })),
            child: Arc::new(Mutex::new(child)),
            stderr_tail,
            next_id: AtomicI64::new(1),
            cancelled: Arc::new(AtomicBool::new(false)),
            server_info: Arc::new(Mutex::new(None)),
        };

        client.handshake(config.try_stateless_discover).await?;
        Ok(client)
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn reset_cancel(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }

    pub fn recent_stderr(&self) -> Vec<String> {
        self.stderr_tail
            .lock()
            .map(|b| b.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub async fn server_info(&self) -> Option<McpInitializeResult> {
        self.server_info.lock().await.clone()
    }

    /// Gracefully terminates the subprocess.
    pub async fn shutdown(&self) {
        self.cancel();
        let mut child = self.child.lock().await;
        let _ = child.kill().await;
    }

    async fn handshake(&self, try_stateless_discover: bool) -> Result<(), McpError> {
        if try_stateless_discover {
            let discover_res = self
                .request(
                    "server/discover",
                    Some(serde_json::json!({
                        "_meta": { "protocolVersion": MCP_PROTOCOL_VERSION_STATELESS }
                    })),
                )
                .await;
            if let Ok(val) = discover_res {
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
                name: "zigma-mcp-client".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        };
        let val = self
            .request(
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
                    self.server_name
                ),
            )
        })?;
        *self.server_info.lock().await = Some(parsed);
        let _ = self.notify("notifications/initialized", None).await;
        Ok(())
    }

    pub async fn notify(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<(), McpError> {
        let mut payload = serde_json::json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let (Some(p), Some(obj)) = (params, payload.as_object_mut()) {
            obj.insert("params".to_string(), p);
        }
        let mut line = serde_json::to_string(&payload)
            .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
        line.push('\n');

        let mut io = self.io.lock().await;
        io.stdin.write_all(line.as_bytes()).await.map_err(|e| {
            McpError::new(
                McpErrorCode::TransportError,
                format!("Failed writing notification to '{}': {e}", self.server_name),
            )
        })?;
        io.stdin.flush().await.map_err(|e| {
            McpError::new(
                McpErrorCode::TransportError,
                format!(
                    "Failed flushing notification to '{}': {e}",
                    self.server_name
                ),
            )
        })?;
        Ok(())
    }

    pub async fn request(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, McpError> {
        if self.cancelled.load(Ordering::SeqCst) {
            return Err(McpError::new(
                McpErrorCode::Cancelled,
                format!(
                    "MCP request '{method}' to '{}' was cancelled",
                    self.server_name
                ),
            ));
        }

        let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        });
        if let (Some(p), Some(obj)) = (params, payload.as_object_mut()) {
            obj.insert("params".to_string(), p);
        }
        let mut line = serde_json::to_string(&payload)
            .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
        line.push('\n');

        let timeout_server_name = self.server_name.clone();
        let server_name = self.server_name.clone();
        let cancelled = self.cancelled.clone();
        let io_arc = self.io.clone();
        let timeout_dur = self.timeout;

        let fut = async move {
            let mut io = io_arc.lock().await;
            io.stdin.write_all(line.as_bytes()).await.map_err(|e| {
                McpError::new(
                    McpErrorCode::TransportError,
                    format!("Failed writing to MCP server '{server_name}': {e}"),
                )
            })?;
            io.stdin.flush().await.map_err(|e| {
                McpError::new(
                    McpErrorCode::TransportError,
                    format!("Failed flushing MCP server '{server_name}': {e}"),
                )
            })?;

            loop {
                if cancelled.load(Ordering::SeqCst) {
                    return Err(McpError::new(
                        McpErrorCode::Cancelled,
                        format!("MCP request '{method}' to '{server_name}' was cancelled"),
                    ));
                }
                let mut raw = Vec::new();
                let bytes_read = read_bounded_line(&mut io.stdout, &mut raw, MAX_STDIO_FRAME_BYTES)
                    .await
                    .map_err(|e| {
                        McpError::new(
                            McpErrorCode::TransportError,
                            format!("Failed reading from MCP server '{server_name}': {e}"),
                        )
                    })?;
                if bytes_read == 0 {
                    return Err(McpError::new(
                        McpErrorCode::TransportError,
                        format!("MCP server '{server_name}' closed stdout unexpectedly"),
                    ));
                }
                let text = std::str::from_utf8(&raw).map_err(|_| {
                    McpError::new(
                        McpErrorCode::ParseError,
                        format!("MCP server '{server_name}' emitted non-UTF-8 stdout frame"),
                    )
                })?;
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                    McpError::new(
                        McpErrorCode::ParseError,
                        format!("MCP server '{server_name}' emitted malformed JSON-RPC frame: {e}"),
                    )
                })?;
                let Some(obj) = val.as_object() else {
                    continue;
                };
                // Skip server-initiated notifications without an id.
                if !obj.contains_key("id") {
                    continue;
                }
                if obj.get("id").and_then(|v| v.as_i64()) != Some(req_id) {
                    continue;
                }
                if let Some(err_val) = obj.get("error").filter(|v| !v.is_null()) {
                    let msg = err_val
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("remote MCP error")
                        .to_string();
                    let code = err_val
                        .get("code")
                        .and_then(|v| v.as_i64())
                        .map(map_error_code)
                        .unwrap_or(McpErrorCode::ToolExecutionError);
                    return Err(McpError::new(code, msg));
                }
                return Ok(obj
                    .get("result")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null));
            }
        };

        tokio::time::timeout(timeout_dur, fut).await.map_err(|_| {
            McpError::new(
                McpErrorCode::Timeout,
                format!(
                    "MCP request '{method}' to '{timeout_server_name}' timed out after {}ms",
                    timeout_dur.as_millis()
                ),
            )
        })?
    }

    pub async fn list_resources(&self) -> Result<Vec<McpResourceDefinition>, McpError> {
        let val = self.request("resources/list", None).await?;
        let arr = val
            .get("resources")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid resources/list response from '{}': {e}",
                    self.server_name
                ),
            )
        })
    }

    pub async fn read_resource(&self, uri: &str) -> Result<Vec<McpResourceContents>, McpError> {
        let val = self
            .request("resources/read", Some(serde_json::json!({ "uri": uri })))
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
                    self.server_name
                ),
            )
        })
    }

    pub async fn list_prompts(&self) -> Result<Vec<McpPromptDefinition>, McpError> {
        let val = self.request("prompts/list", None).await?;
        let arr = val
            .get("prompts")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid prompts/list response from '{}': {e}",
                    self.server_name
                ),
            )
        })
    }
}

#[async_trait::async_trait]
impl McpToolExecutor for StdioMcpClient {
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        let val = self.request("tools/list", None).await?;
        let arr = val
            .get("tools")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        let tools: Vec<McpToolDefinition> = serde_json::from_value(arr).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid tools/list response from '{}': {e}",
                    self.server_name
                ),
            )
        })?;
        Ok(tools
            .into_iter()
            .map(|t| t.namespaced_untrusted(&self.server_name))
            .collect())
    }

    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        let raw_tool_name = if let Some((srv, tool)) = parse_namespaced_tool_id(&call.name) {
            if srv != self.server_name {
                return Err(McpError::new(
                    McpErrorCode::MethodNotFound,
                    format!(
                        "Tool '{}' belongs to server '{srv}', not '{}'",
                        call.name, self.server_name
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

        let val = self.request("tools/call", Some(params)).await?;
        let mut res: McpToolResult = serde_json::from_value(val).map_err(|e| {
            McpError::new(
                McpErrorCode::ParseError,
                format!(
                    "Invalid tools/call response from '{}': {e}",
                    self.server_name
                ),
            )
        })?;

        if !self.trusted {
            let source = format!("mcp.{}.{}", self.server_name, raw_tool_name);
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

/// Trait implemented by an MCP server (such as Zigma's read-only `stdio` server).
#[async_trait::async_trait]
pub trait McpServerHandler: Send + Sync {
    fn server_info(&self) -> McpImplementationInfo;
    fn instructions(&self) -> Option<String> {
        None
    }
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError>;
    async fn call_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError>;
    async fn list_resources(&self) -> Result<Vec<McpResourceDefinition>, McpError> {
        Ok(Vec::new())
    }
    async fn read_resource(&self, uri: &str) -> Result<Vec<McpResourceContents>, McpError> {
        Err(McpError::new(
            McpErrorCode::MethodNotFound,
            format!("Resource '{uri}' not found"),
        ))
    }
    async fn list_prompts(&self) -> Result<Vec<McpPromptDefinition>, McpError> {
        Ok(Vec::new())
    }
}

/// Strict UTF-8 newline-delimited JSON-RPC 2.0 MCP server loop.
///
/// Never emits non-JSON-RPC output on the writer stream.
pub async fn serve_stdio_loop<R, W, H>(
    reader: R,
    mut writer: W,
    handler: Arc<H>,
) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
    H: McpServerHandler + ?Sized,
{
    let mut reader = reader;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = read_bounded_line(&mut reader, &mut buf, MAX_STDIO_FRAME_BYTES).await?;
        if n == 0 {
            break;
        }
        let text = match std::str::from_utf8(&buf) {
            Ok(t) => t.trim(),
            Err(_) => {
                write_json_rpc_error(
                    &mut writer,
                    serde_json::Value::Null,
                    McpError::new(McpErrorCode::ParseError, "Invalid UTF-8 frame"),
                )
                .await?;
                continue;
            }
        };
        if text.is_empty() {
            continue;
        }
        let val: serde_json::Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(e) => {
                write_json_rpc_error(
                    &mut writer,
                    serde_json::Value::Null,
                    McpError::new(McpErrorCode::ParseError, format!("Invalid JSON: {e}")),
                )
                .await?;
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            write_json_rpc_error(
                &mut writer,
                serde_json::Value::Null,
                McpError::new(McpErrorCode::InvalidRequest, "Expected JSON object"),
            )
            .await?;
            continue;
        };

        let id_opt = obj.get("id").cloned();
        let method = obj.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = obj.get("params").cloned();

        // Notifications have no `id` and produce no response.
        let Some(id_val) = id_opt else {
            continue;
        };
        if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") || method.is_empty() {
            write_json_rpc_error(
                &mut writer,
                id_val,
                McpError::new(
                    McpErrorCode::InvalidRequest,
                    "Missing jsonrpc '2.0' or method",
                ),
            )
            .await?;
            continue;
        }

        let response = dispatch_server_request(handler.as_ref(), method, params).await;
        match response {
            Ok(result) => {
                let mut line = serde_json::to_string(&serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": result,
                }))
                .unwrap_or_else(|_| "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization failed\"}}".into());
                line.push('\n');
                writer.write_all(line.as_bytes()).await?;
                writer.flush().await?;
            }
            Err(err) => {
                write_json_rpc_error(&mut writer, id_val, err).await?;
            }
        }
    }
    Ok(())
}

pub(crate) async fn dispatch_server_request<H: McpServerHandler + ?Sized>(
    handler: &H,
    method: &str,
    params: Option<serde_json::Value>,
) -> Result<serde_json::Value, McpError> {
    match method {
        "initialize" | "server/discover" => {
            let protocol_version = if method == "server/discover" {
                MCP_PROTOCOL_VERSION_STATELESS
            } else {
                MCP_PROTOCOL_VERSION_LEGACY
            };
            let tools_cap = if !handler.list_tools().await?.is_empty() {
                Some(serde_json::json!({ "listChanged": false }))
            } else {
                None
            };
            let resources_cap = if !handler.list_resources().await?.is_empty() {
                Some(serde_json::json!({ "subscribe": false, "listChanged": false }))
            } else {
                None
            };
            let prompts_cap = if !handler.list_prompts().await?.is_empty() {
                Some(serde_json::json!({ "listChanged": false }))
            } else {
                None
            };
            let res = McpInitializeResult {
                protocol_version: protocol_version.to_string(),
                capabilities: McpServerCapabilities {
                    tools: tools_cap,
                    resources: resources_cap,
                    prompts: prompts_cap,
                    experimental: None,
                },
                server_info: handler.server_info(),
                instructions: handler.instructions(),
            };
            serde_json::to_value(res)
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))
        }
        "ping" => Ok(serde_json::json!({})),
        "tools/list" => {
            let tools = handler.list_tools().await?;
            Ok(serde_json::json!({ "tools": tools }))
        }
        "tools/call" => {
            let p = params.ok_or_else(|| {
                McpError::new(McpErrorCode::InvalidParams, "tools/call requires params")
            })?;
            let call: McpToolCall = serde_json::from_value(p).map_err(|e| {
                McpError::new(
                    McpErrorCode::InvalidParams,
                    format!("Invalid tools/call: {e}"),
                )
            })?;
            let res = handler.call_tool(&call).await?;
            serde_json::to_value(res)
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))
        }
        "resources/list" => {
            let resources = handler.list_resources().await?;
            Ok(serde_json::json!({ "resources": resources }))
        }
        "resources/read" => {
            let uri = params
                .as_ref()
                .and_then(|p| p.get("uri"))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    McpError::new(McpErrorCode::InvalidParams, "resources/read requires uri")
                })?;
            let contents = handler.read_resource(uri).await?;
            Ok(serde_json::json!({ "contents": contents }))
        }
        "prompts/list" => {
            let prompts = handler.list_prompts().await?;
            Ok(serde_json::json!({ "prompts": prompts }))
        }
        other => Err(McpError::new(
            McpErrorCode::MethodNotFound,
            format!("Unsupported MCP method '{other}'"),
        )),
    }
}

async fn write_json_rpc_error<W: AsyncWrite + Unpin>(
    writer: &mut W,
    id: serde_json::Value,
    err: McpError,
) -> std::io::Result<()> {
    let mut line = serde_json::to_string(&serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": err.code as i32,
            "message": err.message,
        }
    }))
    .unwrap_or_else(|_| "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"error serialization failed\"}}".into());
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<usize> {
    out.clear();
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        let pos = available.iter().position(|&b| b == b'\n');
        let take = pos.map(|i| i + 1).unwrap_or(available.len());
        if total.saturating_add(take) > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("JSON-RPC frame exceeds maximum length of {max_bytes} bytes"),
            ));
        }
        out.extend_from_slice(&available[..take]);
        reader.consume(take);
        total += take;
        if pos.is_some() {
            return Ok(total);
        }
    }
}

fn map_error_code(code: i64) -> McpErrorCode {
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

#[allow(dead_code)]
fn _request_id_unused(_id: RequestId) {}
