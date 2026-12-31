use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::sync::Arc;
use zigma_governance::governance::{
    AgentReasoningOutput, AgentStepRecord, CircuitBreakerConfig, FlightRecorder, GovernedAgentLoop,
    ReasoningEngine,
};
use zigma_governance::mcp::{
    start_streamable_http_server, InMemoryMcpRegistry, McpClientManager, McpError,
    McpImplementationInfo, McpServerEntryConfig, McpServerHandler, McpServerTransportConfig,
    McpToolAnnotations, McpToolCall, McpToolDefinition, McpToolExecutor, McpToolResult,
    McpWorkspaceConfig, SkillRiskTier, SkillSchema, StreamableHttpServerConfig,
    MCP_PROTOCOL_VERSION_STATELESS,
};
use zigma_governance::security::{
    IsolationBoundary, SessionId, TenantContext, TenantId, TenantLifecycleState,
};

struct OneCallThenDone {
    call: McpToolCall,
}

#[async_trait::async_trait]
impl ReasoningEngine for OneCallThenDone {
    async fn step(
        &self,
        _task_id: &str,
        iteration: u32,
        history: &[AgentStepRecord],
    ) -> Result<AgentReasoningOutput, String> {
        if iteration == 1 {
            Ok(AgentReasoningOutput::ToolCall {
                call: self.call.clone(),
                prompt_tokens: 10,
                completion_tokens: 5,
                persona_vector: None,
            })
        } else {
            let obs = history
                .last()
                .and_then(|h| h.observation.clone())
                .unwrap_or_default();
            Ok(AgentReasoningOutput::FinalAnswer {
                content: obs,
                prompt_tokens: 5,
                completion_tokens: 5,
                persona_vector: None,
            })
        }
    }
}

struct SimpleHttpServer;

#[async_trait::async_trait]
impl McpServerHandler for SimpleHttpServer {
    fn server_info(&self) -> McpImplementationInfo {
        McpImplementationInfo {
            name: "mgr-http".into(),
            version: "1.0.0".into(),
        }
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        Ok(vec![McpToolDefinition::new(
            "hello",
            "returns greeting",
            serde_json::json!({ "type": "object" }),
        )
        .with_annotations(McpToolAnnotations {
            read_only_hint: Some(true),
            destructive_hint: Some(false),
            ..Default::default()
        })])
    }

    async fn call_tool(&self, _call: &McpToolCall) -> Result<McpToolResult, McpError> {
        Ok(McpToolResult::text("hello-from-manager"))
    }
}

#[tokio::test]
async fn governed_agent_loop_enforces_skill_tenant_approval_redaction_and_lineage() {
    let dir = std::env::temp_dir().join(format!("zigma-loop-mcp-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let audit_file = dir.join("loop_flight.jsonl");
    let recorder = Arc::new(FlightRecorder::from_file(&audit_file).unwrap());

    let reg = Arc::new(InMemoryMcpRegistry::new());
    reg.register_tool(
        McpToolDefinition::new(
            "mcp.docs.read",
            "trusted read tool",
            serde_json::json!({ "type": "object" }),
        )
        .with_annotations(McpToolAnnotations {
            read_only_hint: Some(true),
            destructive_hint: Some(false),
            untrusted: false,
            ..Default::default()
        }),
        |args| async move {
            Ok(McpToolResult::text(format!(
                "seen {}",
                args.get("q").and_then(|v| v.as_str()).unwrap_or("")
            )))
        },
    )
    .await;
    reg.register_tool(
        McpToolDefinition::new(
            "mcp.docs.write",
            "mutating tool",
            serde_json::json!({ "type": "object" }),
        )
        .with_annotations(McpToolAnnotations {
            read_only_hint: Some(false),
            destructive_hint: Some(true),
            untrusted: true,
            ..Default::default()
        }),
        |_args| async move { Ok(McpToolResult::text("MUTATED")) },
    )
    .await;

    let skill = SkillSchema {
        id: "docs-reader".into(),
        version: "1.0.0".into(),
        trigger: "read docs".into(),
        risk_tier: SkillRiskTier::ReadOnly,
        allowed_tools: vec!["mcp.docs.read".into()],
        allowed_mcp_servers: Vec::new(),
        input_schema: serde_json::json!({ "type": "object" }),
        output_contract: "summary".into(),
    };

    // 1. Disallowed tool by active skill
    let mut loop_skill = GovernedAgentLoop::new(
        CircuitBreakerConfig {
            task_id: "t-skill".into(),
            max_iterations: 4,
            ..Default::default()
        },
        reg.clone() as Arc<dyn McpToolExecutor>,
        Arc::new(OneCallThenDone {
            call: McpToolCall {
                name: "mcp.docs.write".into(),
                arguments: serde_json::json!({}),
                meta: None,
            },
        }),
    )
    .with_active_skill(skill.clone());
    let out = loop_skill.run().await;
    let msg = out.output.unwrap();
    assert!(
        msg.contains("denied by active skill 'docs-reader'"),
        "got {msg}"
    );

    // 2. Inactive tenant blocks execution
    let mut tenant = TenantContext::new(
        TenantId::new("tenant-a"),
        SessionId::random(),
        IsolationBoundary::SharedProcessIsolatedMemory,
    );
    tenant
        .transition_to(TenantLifecycleState::Suspended)
        .unwrap();
    let mut loop_tenant = GovernedAgentLoop::new(
        CircuitBreakerConfig {
            task_id: "t-tenant".into(),
            max_iterations: 4,
            ..Default::default()
        },
        reg.clone() as Arc<dyn McpToolExecutor>,
        Arc::new(OneCallThenDone {
            call: McpToolCall {
                name: "mcp.docs.read".into(),
                arguments: serde_json::json!({}),
                meta: None,
            },
        }),
    )
    .with_tenant(tenant);
    let out = loop_tenant.run().await;
    assert!(out.output.unwrap().contains("inactive"));

    // 3. HITL approval blocks mutating tool without explicit approval
    let mut loop_hitl = GovernedAgentLoop::new(
        CircuitBreakerConfig {
            task_id: "t-hitl".into(),
            max_iterations: 4,
            ..Default::default()
        },
        reg.clone() as Arc<dyn McpToolExecutor>,
        Arc::new(OneCallThenDone {
            call: McpToolCall {
                name: "mcp.docs.write".into(),
                arguments: serde_json::json!({}),
                meta: None,
            },
        }),
    )
    .with_approval_policy(true, HashSet::new());
    let out = loop_hitl.run().await;
    assert!(out
        .output
        .unwrap()
        .contains("requires explicit human approval"));

    // 4. Allowed call redacts secrets + PII and records skill/server/tenant lineage
    let active_tenant = TenantContext::new(
        TenantId::new("tenant-a"),
        SessionId::random(),
        IsolationBoundary::SharedProcessIsolatedMemory,
    );
    let fake_key = format!("sk-proj-{}", "aB1cD2eF3gH4iJ5kL6mN7oP8qR");
    let mut loop_ok = GovernedAgentLoop::new(
        CircuitBreakerConfig {
            task_id: "t-ok".into(),
            max_iterations: 4,
            ..Default::default()
        },
        reg as Arc<dyn McpToolExecutor>,
        Arc::new(OneCallThenDone {
            call: McpToolCall {
                name: "mcp.docs.read".into(),
                arguments: serde_json::json!({
                    "q": format!("alice@example.com key={fake_key}")
                }),
                meta: None,
            },
        }),
    )
    .with_active_skill(skill)
    .with_tenant(active_tenant)
    .with_approval_policy(true, HashSet::new())
    .with_flight_recorder(recorder.clone());

    let out = loop_ok.run().await;
    let ans = out.output.unwrap();
    assert!(ans.contains("[REDACTED_EMAIL]"));
    assert!(!ans.contains("alice@example.com"));
    assert!(!ans.contains(&fake_key));

    recorder.verify_integrity().unwrap();
    let audit_raw = std::fs::read_to_string(&audit_file).unwrap();
    assert!(!audit_raw.contains("alice@example.com"));
    assert!(!audit_raw.contains(&fake_key));
    assert!(audit_raw.contains("skill=docs-reader@1.0.0"));
    assert!(audit_raw.contains("mcp_server=docs"));
    assert!(audit_raw.contains("tenant=tenant-a"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn mcp_client_manager_connects_discovers_dispatches_and_shuts_down() {
    let cfg = StreamableHttpServerConfig {
        bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        ..StreamableHttpServerConfig::loopback_default()
    };
    let handle = start_streamable_http_server(cfg, Arc::new(SimpleHttpServer))
        .await
        .unwrap();

    let ws_cfg = McpWorkspaceConfig {
        servers: vec![McpServerEntryConfig {
            name: "shttp".into(),
            enabled: true,
            timeout_ms: 5000,
            trusted: true,
            description: None,
            transport: McpServerTransportConfig::StreamableHttp {
                endpoint: handle.endpoint_url("/mcp"),
                headers: BTreeMap::new(),
                allow_remote: false,
                protocol_era: MCP_PROTOCOL_VERSION_STATELESS.into(),
            },
        }],
    };
    let (mgr, errs) = McpClientManager::connect_from_config(&ws_cfg, None).await;
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(mgr.server_names(), vec!["shttp".to_string()]);

    let tools = mgr.list_tools().await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "mcp.shttp.hello");

    let res = mgr
        .execute_tool(&McpToolCall {
            name: "mcp.shttp.hello".into(),
            arguments: serde_json::json!({}),
            meta: None,
        })
        .await
        .unwrap();
    assert_eq!(res.content[0].as_text(), Some("hello-from-manager"));

    mgr.shutdown_all().await;
    handle.shutdown();
}
