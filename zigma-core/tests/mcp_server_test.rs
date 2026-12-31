use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use zigma_core::agent::{AgentAction, AutomationBudget, PermissionGate, PermissionTier};
use zigma_core::mcp::{
    serve_stdio_loop, McpErrorCode, McpServerHandler, McpToolCall, SkillRiskTier,
};
use zigma_core::mcp_server::ZigmaReadOnlyMcpServer;
use zigma_core::training::byte_patch::{ByteModeConfig, InputCodec};
use zigma_core::training::checkpoint::{CheckpointManager, ResumeState, TrainingCheckpoint};
use zigma_core::training::denoise::{DenoiseConfig, DenoiseMode};
use zigma_core::training::model::TransformerConfig;
use zigma_core::training::trainer::TrainerConfig;

#[tokio::test]
async fn read_only_mcp_server_serves_tools_resources_and_blocks_escape() {
    let ws = std::env::temp_dir().join(format!("zigma-mcp-srv-{}", uuid::Uuid::new_v4()));
    let data_dir = ws.join("data");
    let ckpt_dir = ws.join("checkpoints");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(data_dir.join("corpus.txt"), "hello world").unwrap();

    // Write a byte-patch checkpoint so zigma_checkpoint_metadata reports byte_mode
    let cfg = TransformerConfig {
        vocab_size: 261,
        d_model: 8,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 16,
        max_seq_len: 16,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
    };
    let ckpt = TrainingCheckpoint {
        step: 5,
        epoch: 1,
        loss: 1.5,
        validation_loss: None,
        learning_rate: 3e-4,
        dataset_cursor: 0,
        config: cfg,
        weights: std::collections::HashMap::new(),
        optimizer_m: std::collections::HashMap::new(),
        optimizer_v: std::collections::HashMap::new(),
        timestamp_utc: "2026-12-19T00:00:00Z".into(),
        resume: ResumeState {
            version: 2,
            trainer: Some(TrainerConfig {
                byte_patch: ByteModeConfig {
                    codec: InputCodec::BytePatch,
                    denoise: DenoiseConfig {
                        mode: DenoiseMode::PatchSpan,
                        mask_ratio: 0.2,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                tokenizer_id: Some("byte-patch:v1:261".into()),
                ..Default::default()
            }),
            ..Default::default()
        },
    };
    let mgr = CheckpointManager::new(&ckpt_dir).unwrap();
    let saved = mgr.save(&ckpt).unwrap();
    let rel_ckpt = saved.strip_prefix(&ws).unwrap().display().to_string();

    let server =
        Arc::new(ZigmaReadOnlyMcpServer::new(ws.clone()).with_run_dir(ws.join(".zigma/runs")));

    let tools = server.list_tools().await.unwrap();
    assert_eq!(tools.len(), 6);
    assert!(tools
        .iter()
        .all(|t| t.annotations.as_ref().and_then(|a| a.read_only_hint) == Some(true)));

    let resources = server.list_resources().await.unwrap();
    assert_eq!(resources.len(), 3);

    // Over stdio duplex
    let (client_io, server_io) = tokio::io::duplex(32 * 1024);
    let (sr, sw) = tokio::io::split(server_io);
    let task = tokio::spawn(serve_stdio_loop(BufReader::new(sr), sw, server.clone()));
    let (cr, mut cw) = tokio::io::split(client_io);
    let mut lines = BufReader::new(cr).lines();

    let req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "zigma_dataset_hygiene",
            "arguments": { "dir": "data" }
        }
    });
    cw.write_all(format!("{req}\n").as_bytes()).await.unwrap();
    let resp: serde_json::Value =
        serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(parsed["raw_text_files"], 1);

    // Checkpoint metadata includes byte_mode
    let ckpt_res = server
        .call_tool(&McpToolCall {
            name: "zigma_checkpoint_metadata".into(),
            arguments: serde_json::json!({ "path": rel_ckpt }),
            meta: None,
        })
        .await
        .unwrap();
    let ckpt_json: serde_json::Value =
        serde_json::from_str(ckpt_res.content[0].as_text().unwrap()).unwrap();
    assert_eq!(ckpt_json["byte_mode"]["codec"], "byte-patch");

    // Path traversal blocked
    let esc_err = server
        .call_tool(&McpToolCall {
            name: "zigma_dataset_hygiene".into(),
            arguments: serde_json::json!({ "dir": "../../etc" }),
            meta: None,
        })
        .await
        .unwrap_err();
    assert_eq!(esc_err.code, McpErrorCode::PermissionDenied);

    // Unknown / mutating tool blocked
    let mut_err = server
        .call_tool(&McpToolCall {
            name: "zigma_delete_checkpoint".into(),
            arguments: serde_json::json!({}),
            meta: None,
        })
        .await
        .unwrap_err();
    assert_eq!(mut_err.code, McpErrorCode::MethodNotFound);

    drop(cw);
    drop(lines);
    let _ = task.await;
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn permission_tiers_never_auto_approve_mutating_network_or_secret_mcp_calls() {
    let gate = PermissionGate::new(AutomationBudget {
        allow_tier2_auto: true,
        ..Default::default()
    });

    let ro = AgentAction::InvokeMcpTool {
        server: "docs".into(),
        tool: "search".into(),
        mutating: false,
        network_egress: false,
        touches_secrets: false,
    };
    assert_eq!(ro.tier(), PermissionTier::Tier1ReadOnly);

    for (mutating, network_egress, touches_secrets) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let act = AgentAction::InvokeMcpTool {
            server: "ext".into(),
            tool: "run".into(),
            mutating,
            network_egress,
            touches_secrets,
        };
        assert_eq!(act.tier(), PermissionTier::Tier3Destructive);
        assert!(matches!(
            gate.evaluate(&act, false),
            zigma_core::agent::PermissionDecision::NeedsApproval { .. }
        ));
    }

    assert_eq!(
        AgentAction::ActivateSkill {
            skill_id: "ro".into(),
            risk_tier: SkillRiskTier::ReadOnly
        }
        .tier(),
        PermissionTier::Tier1ReadOnly
    );
    assert_eq!(
        AgentAction::ActivateSkill {
            skill_id: "mut".into(),
            risk_tier: SkillRiskTier::Mutating
        }
        .tier(),
        PermissionTier::Tier2BoundedAutomation
    );
    assert_eq!(
        AgentAction::ActivateSkill {
            skill_id: "priv".into(),
            risk_tier: SkillRiskTier::Privileged
        }
        .tier(),
        PermissionTier::Tier3Destructive
    );
}

#[tokio::test]
async fn read_only_mcp_server_serves_over_streamable_http() {
    use std::net::SocketAddr;
    use zigma_core::mcp::{
        start_streamable_http_server, McpToolExecutor, StreamableHttpClientConfig,
        StreamableHttpMcpClient, StreamableHttpServerConfig,
    };

    let ws = std::env::temp_dir().join(format!("zigma-mcp-http-srv-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(ws.join("data")).unwrap();
    std::fs::write(ws.join("data/sample.txt"), "hello").unwrap();

    let server =
        Arc::new(ZigmaReadOnlyMcpServer::new(ws.clone()).with_run_dir(ws.join(".zigma/runs")));
    let cfg = StreamableHttpServerConfig {
        bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        ..StreamableHttpServerConfig::loopback_default()
    };
    let handle = start_streamable_http_server(cfg, server).await.unwrap();
    let mut ccfg = StreamableHttpClientConfig::new("zigma-local", handle.endpoint_url("/mcp"));
    ccfg.trusted = true;
    let client = StreamableHttpMcpClient::connect(ccfg).await.unwrap();
    let tools = client.list_tools().await.unwrap();
    assert_eq!(tools.len(), 6);

    let res = client
        .execute_tool(&McpToolCall {
            name: "mcp.zigma-local.zigma_dataset_hygiene".into(),
            arguments: serde_json::json!({ "dir": "data" }),
            meta: None,
        })
        .await
        .unwrap();
    let txt = res.content[0].as_text().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(txt).unwrap();
    assert_eq!(parsed["raw_text_files"], 1);

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&ws);
}
