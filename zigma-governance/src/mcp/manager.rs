//! Unified MCP client manager overseeing `stdio` and Streamable HTTP transports.
//!
//! Connects configured servers from [`McpWorkspaceConfig`], discovers namespaced tools
//! (`mcp.<server>.<tool>`), routes calls by server prefix, and cleanly shuts down managed
//! subprocesses.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::mcp::protocol::{
    parse_namespaced_tool_id, McpError, McpErrorCode, McpInitializeResult, McpServerEntryConfig,
    McpServerTransportConfig, McpToolCall, McpToolDefinition, McpToolResult, McpWorkspaceConfig,
};
use crate::mcp::runtime::McpToolExecutor;
use crate::mcp::stdio::{StdioMcpClient, StdioServerLaunch};
use crate::mcp::streamable_http::{StreamableHttpClientConfig, StreamableHttpMcpClient};

enum ManagedClient {
    Stdio(Arc<StdioMcpClient>),
    Http(Arc<StreamableHttpMcpClient>),
}

impl ManagedClient {
    fn as_executor(&self) -> Arc<dyn McpToolExecutor> {
        match self {
            Self::Stdio(c) => c.clone() as Arc<dyn McpToolExecutor>,
            Self::Http(c) => c.clone() as Arc<dyn McpToolExecutor>,
        }
    }
}

/// Manages multiple named MCP clients (`stdio` and Streamable HTTP) as one [`McpToolExecutor`].
#[derive(Default)]
pub struct McpClientManager {
    clients: BTreeMap<String, ManagedClient>,
}

impl McpClientManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Connects all enabled servers in `config`, recording non-fatal connection errors per server.
    pub async fn connect_from_config(
        config: &McpWorkspaceConfig,
        auth_token_env: Option<&str>,
    ) -> (Self, Vec<(String, McpError)>) {
        let mut mgr = Self::new();
        let mut errors = Vec::new();
        for entry in config.servers.iter().filter(|s| s.enabled) {
            if let Err(err) = mgr.connect_entry(entry, auth_token_env).await {
                errors.push((entry.name.clone(), err));
            }
        }
        (mgr, errors)
    }

    /// Connects a single server entry and registers it under `entry.name`.
    pub async fn connect_entry(
        &mut self,
        entry: &McpServerEntryConfig,
        auth_token_env: Option<&str>,
    ) -> Result<(), McpError> {
        let timeout = Duration::from_millis(entry.timeout_ms.max(100));
        match &entry.transport {
            McpServerTransportConfig::Stdio {
                command,
                args,
                cwd,
                env,
                inherit_env,
            } => {
                let mut launch = StdioServerLaunch::new(&entry.name, command);
                launch.args = args.clone();
                launch.cwd = cwd.clone();
                launch.env = env.clone();
                launch.inherit_env = inherit_env.clone();
                launch.timeout = timeout;
                launch.trusted = entry.trusted;
                let client = Arc::new(StdioMcpClient::spawn(launch).await?);
                self.clients
                    .insert(entry.name.clone(), ManagedClient::Stdio(client));
            }
            McpServerTransportConfig::StreamableHttp {
                endpoint,
                headers,
                allow_remote,
                protocol_era,
            } => {
                let mut hcfg = StreamableHttpClientConfig::new(&entry.name, endpoint);
                hcfg.headers = headers.clone();
                if let Some(env_name) = auth_token_env.map(str::trim).filter(|k| !k.is_empty()) {
                    if let Ok(tok) = std::env::var(env_name) {
                        if !tok.is_empty() {
                            hcfg.headers
                                .entry("Authorization".to_string())
                                .or_insert_with(|| format!("Bearer {tok}"));
                        }
                    }
                }
                hcfg.allow_remote = *allow_remote;
                hcfg.protocol_version = protocol_era.clone();
                hcfg.timeout = timeout;
                hcfg.trusted = entry.trusted;
                let client = Arc::new(StreamableHttpMcpClient::connect(hcfg).await?);
                self.clients
                    .insert(entry.name.clone(), ManagedClient::Http(client));
            }
        }
        Ok(())
    }

    pub fn server_names(&self) -> Vec<String> {
        self.clients.keys().cloned().collect()
    }

    pub fn get_executor(&self, server_name: &str) -> Option<Arc<dyn McpToolExecutor>> {
        self.clients
            .get(server_name)
            .map(ManagedClient::as_executor)
    }

    pub fn transport_label(&self, server_name: &str) -> Option<&'static str> {
        self.clients.get(server_name).map(|c| match c {
            ManagedClient::Stdio(_) => "stdio",
            ManagedClient::Http(_) => "streamable_http",
        })
    }

    pub async fn server_info(&self, server_name: &str) -> Option<McpInitializeResult> {
        match self.clients.get(server_name)? {
            ManagedClient::Stdio(c) => c.server_info().await,
            ManagedClient::Http(c) => c.server_info().await,
        }
    }

    pub fn recent_stderr(&self, server_name: &str) -> Vec<String> {
        match self.clients.get(server_name) {
            Some(ManagedClient::Stdio(c)) => c.recent_stderr(),
            _ => Vec::new(),
        }
    }

    /// Gracefully shuts down every managed `stdio` subprocess and cancels in-flight HTTP calls.
    pub async fn shutdown_all(&self) {
        for client in self.clients.values() {
            match client {
                ManagedClient::Stdio(c) => c.shutdown().await,
                ManagedClient::Http(c) => c.cancel(),
            }
        }
    }
}

#[async_trait::async_trait]
impl McpToolExecutor for McpClientManager {
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        let mut all = Vec::new();
        for (name, client) in &self.clients {
            match client.as_executor().list_tools().await {
                Ok(tools) => all.extend(tools),
                Err(err) => {
                    tracing::warn!(mcp_server = %name, error = %err, "failed listing MCP tools");
                }
            }
        }
        Ok(all)
    }

    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        let Some((server, _)) = parse_namespaced_tool_id(&call.name) else {
            return Err(McpError::new(
                McpErrorCode::MethodNotFound,
                format!(
                    "McpClientManager requires namespaced tool ID 'mcp.<server>.<tool>', got '{}'",
                    call.name
                ),
            ));
        };
        let Some(client) = self.clients.get(server) else {
            return Err(McpError::new(
                McpErrorCode::MethodNotFound,
                format!(
                    "No connected MCP server named '{server}' for '{}'",
                    call.name
                ),
            ));
        };
        client.as_executor().execute_tool(call).await
    }
}
