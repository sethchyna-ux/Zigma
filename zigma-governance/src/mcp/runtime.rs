use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::mcp::protocol::{
    McpContent, McpError, McpErrorCode, McpToolCall, McpToolDefinition, McpToolResult,
};

pub type BoxToolFn = Arc<
    dyn Fn(
            serde_json::Value,
        ) -> Pin<Box<dyn Future<Output = Result<McpToolResult, McpError>> + Send>>
        + Send
        + Sync,
>;

/// Trait defining decoupled MCP tool execution.
/// Decouples LLM reasoning engines from operational tool integration code.
#[async_trait::async_trait]
pub trait McpToolExecutor: Send + Sync {
    /// Return the list of available MCP tool definitions.
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError>;

    /// Execute a tool invocation through the standardized MCP interface.
    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError>;
}

/// In-memory decoupled MCP tool registry and dispatcher.
#[derive(Default, Clone)]
pub struct InMemoryMcpRegistry {
    tools: Arc<RwLock<HashMap<String, (McpToolDefinition, BoxToolFn)>>>,
}

impl InMemoryMcpRegistry {
    pub fn new() -> Self {
        Self {
            tools: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Register a tool with its schema definition and async execution closure.
    pub async fn register_tool<F, Fut>(&self, definition: McpToolDefinition, handler: F)
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<McpToolResult, McpError>> + Send + 'static,
    {
        let boxed_handler: BoxToolFn = Arc::new(move |args| Box::pin(handler(args)));
        let mut map = self.tools.write().await;
        map.insert(definition.name.clone(), (definition, boxed_handler));
    }

    /// Check if a tool is registered.
    pub async fn has_tool(&self, name: &str) -> bool {
        let map = self.tools.read().await;
        map.contains_key(name)
    }

    /// Unregister a tool.
    pub async fn unregister_tool(&self, name: &str) -> bool {
        let mut map = self.tools.write().await;
        map.remove(name).is_some()
    }
}

#[async_trait::async_trait]
impl McpToolExecutor for InMemoryMcpRegistry {
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        let map = self.tools.read().await;
        Ok(map.values().map(|(def, _)| def.clone()).collect())
    }

    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        let handler = {
            let map = self.tools.read().await;
            match map.get(&call.name) {
                Some((_, h)) => h.clone(),
                None => {
                    return Err(McpError::new(
                        McpErrorCode::MethodNotFound,
                        format!("Tool '{}' not found in decoupled MCP registry", call.name),
                    ))
                }
            }
        };

        // Execute the decoupled tool function
        tracing::debug!(tool = %call.name, "Executing decoupled MCP tool");
        match handler(call.arguments.clone()).await {
            Ok(result) => Ok(result),
            Err(err) => {
                tracing::warn!(tool = %call.name, error = %err, "MCP tool execution returned error");
                Ok(McpToolResult {
                    content: vec![McpContent::text(format!(
                        "Tool execution failed: {}",
                        err.message
                    ))],
                    is_error: true,
                })
            }
        }
    }
}

/// Decoupled MCP Runtime connecting the reasoning engine to one or more tool providers.
pub struct DecoupledMcpRuntime {
    executors: Vec<Arc<dyn McpToolExecutor>>,
}

impl DecoupledMcpRuntime {
    pub fn new() -> Self {
        Self {
            executors: Vec::new(),
        }
    }

    pub fn with_executor(mut self, executor: Arc<dyn McpToolExecutor>) -> Self {
        self.executors.push(executor);
        self
    }

    pub fn add_executor(&mut self, executor: Arc<dyn McpToolExecutor>) {
        self.executors.push(executor);
    }

    /// Discover all tools advertised across all registered decoupled executors.
    pub async fn discover_all_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        let mut all_tools = Vec::new();
        for executor in &self.executors {
            let tools = executor.list_tools().await?;
            all_tools.extend(tools);
        }
        Ok(all_tools)
    }

    /// Dispatch a tool call through the decoupled runtime by finding the responsible executor.
    pub async fn dispatch_call(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        for executor in &self.executors {
            let tools = executor.list_tools().await?;
            if tools.iter().any(|t| t.name == call.name) {
                return executor.execute_tool(call).await;
            }
        }

        Err(McpError::new(
            McpErrorCode::MethodNotFound,
            format!("No registered MCP executor handles tool '{}'", call.name),
        ))
    }
}

impl Default for DecoupledMcpRuntime {
    fn default() -> Self {
        Self::new()
    }
}
