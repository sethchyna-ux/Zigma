use crate::args::Args;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use zigma_core::agent::{
    evaluate_telemetry_window, run_preflight_check, search_workspace_text, AgentContextPacket,
    PreflightConfig, RepeatedFailureDetector, WatchdogSeverity, WorkerCapabilitySnapshot,
};
use zigma_core::db::ZirconDb;
use zigma_core::training::distributed::DistributedCoordinatorClient;

async fn probe_worker_snapshot(
    worker: Option<&str>,
    explicit_token: Option<&str>,
) -> WorkerCapabilitySnapshot {
    let rpc_token = crate::commands::discover_rpc_token(explicit_token);
    let Some(raw_ep) = worker.filter(|w| !w.trim().is_empty()) else {
        return WorkerCapabilitySnapshot {
            endpoint: None,
            reachable: false,
            rpc_token_configured: rpc_token.is_some(),
            ..Default::default()
        };
    };
    let endpoint = if raw_ep.starts_with("http://") || raw_ep.starts_with("https://") {
        raw_ep.to_string()
    } else {
        format!("http://{raw_ep}")
    };
    match DistributedCoordinatorClient::connect_with_token(&endpoint, rpc_token.clone()).await {
        Ok(mut client) => match client.probe_worker().await {
            Ok(resp) => WorkerCapabilitySnapshot {
                endpoint: Some(endpoint),
                reachable: true,
                arch: (!resp.gpu_arch.is_empty()).then_some(resp.gpu_arch),
                native_bf16: Some(resp.supports_native_bf16),
                vram_mib: Some(resp.vram_bytes / (1024 * 1024)),
                free_vram_mib: None,
                rpc_token_configured: rpc_token.is_some(),
                allowed_model_dir_configured: true,
                probed_at_ms: Some(zigma_core::db::now_ms()),
                notes: Vec::new(),
            },
            Err(err) => WorkerCapabilitySnapshot {
                endpoint: Some(endpoint),
                reachable: false,
                rpc_token_configured: rpc_token.is_some(),
                probed_at_ms: Some(zigma_core::db::now_ms()),
                notes: vec![format!("ProbeWorker RPC failed: {err}")],
                ..Default::default()
            },
        },
        Err(err) => WorkerCapabilitySnapshot {
            endpoint: Some(endpoint),
            reachable: false,
            rpc_token_configured: rpc_token.is_some(),
            probed_at_ms: Some(zigma_core::db::now_ms()),
            notes: vec![format!("Worker connect failed: {err}")],
            ..Default::default()
        },
    }
}

pub(crate) async fn run(args: &Args) -> anyhow::Result<bool> {
    let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    if let Some(handled) = run_skills_and_mcp_commands(args, &workspace_root).await? {
        return Ok(handled);
    }

    if !args.agent_watchdog && !args.agent_preflight && !args.agent_chat {
        return Ok(false);
    }

    let db = ZirconDb::open_default().ok();
    let worker_snap = probe_worker_snapshot(
        args.arch_worker.as_deref(),
        args.rpc_token.as_deref(),
    )
    .await;

    if args.agent_preflight {
        let dataset_path = args
            .vision_data
            .clone()
            .or_else(|| args.image_dir.clone())
            .or_else(|| args.video_dir.clone())
            .or_else(|| args.data.clone());
        let run_kind = if args.train_video_lora {
            "video_lora"
        } else if args.train_image_lora {
            "image_lora"
        } else if args.train_vision {
            "vlm"
        } else {
            "text"
        };
        let is_sdxl = args
            .base_model
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().contains("sdxl"));
        let pf_cfg = PreflightConfig {
            run_kind: run_kind.into(),
            model_path: args.base_model.clone(),
            dataset_path,
            output_path: args.lora_output.clone(),
            is_sdxl,
            base_storage_f16: args.base_storage_f16,
            allow_cuda_sdxl: args.allow_cuda_sdxl,
            learning_rate: args.learning_rate,
            grad_clip_norm: args.grad_clip,
            micro_batches: args.micro_batches,
            resolution: Some(args.resolution),
            worker: Some(worker_snap),
        };
        let report = run_preflight_check(&pf_cfg);
        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!(
                "=== Zigma Agent Pre-Flight Check ({}) ===",
                if report.passed { "PASSED" } else { "BLOCKED" }
            );
            if report.alerts.is_empty() {
                println!("No issues detected.");
            } else {
                for alert in &report.alerts {
                    println!("[{:?}] {} — {}", alert.severity, alert.title, alert.detail);
                    for rec in &alert.recommendations {
                        println!("    -> {rec}");
                    }
                }
            }
        }
        return Ok(true);
    }

    if args.agent_watchdog {
        let packet = AgentContextPacket::assemble(
            &workspace_root,
            db.as_ref(),
            args.agent_run_id.as_deref(),
            worker_snap,
            Vec::new(),
            &["proto/zgeneration.proto"],
        );
        let alerts = evaluate_telemetry_window(&packet.telemetry_window);
        if args.agent_json {
            let safe_ctx: serde_json::Value =
                serde_json::from_str(&packet.to_safe_json_pretty().map_err(anyhow::Error::msg)?)?;
            let payload = serde_json::json!({
                "context": safe_ctx,
                "alerts": alerts,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!("{}", packet.to_prompt_markdown());
            println!(
                "=== Live Telemetry Watchdog ({} alert(s)) ===",
                alerts.len()
            );
            if alerts.is_empty() {
                println!("Telemetry window healthy (no anomalies detected).");
            } else {
                for a in &alerts {
                    let badge = match a.severity {
                        WatchdogSeverity::Critical => "CRITICAL",
                        WatchdogSeverity::Warning => "WARNING",
                        WatchdogSeverity::Info => "INFO",
                    };
                    println!("[{badge}] {} — {}", a.title, a.detail);
                    for r in &a.recommendations {
                        println!("    -> {r}");
                    }
                }
            }
        }
        return Ok(true);
    }

    // Interactive terminal Agent REPL (--agent-chat)
    println!("================================================================================");
    println!("                   ZIGMA AGENT — INTERACTIVE TERMINAL SESSION                   ");
    println!("================================================================================");
    println!("Commands: /context | /watchdog | /search <query> | /runs | /quit");
    println!("Or type a question directly (uses --base-model if provided).");

    let mut detector = RepeatedFailureDetector::new(2);
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let input = raw.trim();
        if input.is_empty() {
            print!("zigma-agent> ");
            let _ = stdout.flush();
            continue;
        }
        if matches!(input, "/quit" | "/exit" | "quit" | "exit") {
            break;
        }
        if input == "/context" {
            let pkt = AgentContextPacket::assemble(
                &workspace_root,
                db.as_ref(),
                args.agent_run_id.as_deref(),
                worker_snap.clone(),
                Vec::new(),
                &[],
            );
            println!("{}", pkt.to_prompt_markdown());
        } else if input == "/watchdog" {
            let pkt = AgentContextPacket::assemble(
                &workspace_root,
                db.as_ref(),
                args.agent_run_id.as_deref(),
                worker_snap.clone(),
                Vec::new(),
                &[],
            );
            let alerts = evaluate_telemetry_window(&pkt.telemetry_window);
            if alerts.is_empty() {
                println!("[WATCHDOG] No anomalies in latest telemetry window.");
            } else {
                for a in alerts {
                    println!("[{:?}] {} — {}", a.severity, a.title, a.detail);
                }
            }
        } else if input == "/runs" {
            if let Some(ref db) = db {
                if let Ok(runs) = db.list_recent_runs(10) {
                    for (r, count) in runs {
                        println!(
                            "- {} | preset={} | status={} | steps={} | backend={}",
                            r.run_id, r.preset, r.status, count, r.backend
                        );
                    }
                }
            } else {
                println!("ZirconDb unavailable.");
            }
        } else if let Some(query) = input.strip_prefix("/search ") {
            match search_workspace_text(&workspace_root, query.trim(), 20) {
                Ok(hits) if hits.is_empty() => println!("No matches for '{}'.", query.trim()),
                Ok(hits) => {
                    for h in hits {
                        println!("{}:{}: {}", h.path, h.line, h.snippet);
                    }
                }
                Err(err) => println!("Search error: {err}"),
            }
        } else if let Some(ref model_path) = args.base_model {
            let pkt = AgentContextPacket::assemble(
                &workspace_root,
                db.as_ref(),
                args.agent_run_id.as_deref(),
                worker_snap.clone(),
                Vec::new(),
                &[],
            );
            let params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                model_path: model_path.clone(),
                tokenizer_path: args.tokenizer_path.clone(),
                prompt: format!("{}\nUser: {input}\nAssistant:", pkt.to_prompt_markdown()),
                system_prompt: Some("You are Zigma Agent, a Rust/ML systems engineer.".into()),
                max_new_tokens: 256,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                seed: args.seed,
                stop_sequence: Some("\nUser:".into()),
                repeat_penalty: args.repeat_penalty,
            };
            match zigma_core::inference::model_loader::run_safetensors_llm_generation(
                &params,
                |piece| {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                },
            ) {
                Ok(_) => {
                    println!();
                    detector.record_success("cli_agent_chat");
                }
                Err(err) => {
                    eprintln!("\n[AGENT ERROR] {err}");
                    if let Some(esc) = detector.record_failure("cli_agent_chat", &err, Some(&pkt)) {
                        eprintln!(
                            "[ESCALATION] Repeated failure ({}x): {}",
                            esc.consecutive_count, esc.diagnosis
                        );
                        for opt in esc.fix_options {
                            eprintln!("  -> {opt}");
                        }
                    }
                }
            }
        } else {
            println!("Pass --base-model <path.gguf|.safetensors> for LLM chat, or use /context, /watchdog, /runs, /search <q>.");
        }
        print!("zigma-agent> ");
        let _ = stdout.flush();
    }

    Ok(true)
}

fn load_mcp_workspace_config(
    args: &Args,
    workspace_root: &std::path::Path,
) -> anyhow::Result<zigma_core::mcp::McpWorkspaceConfig> {
    if let Some(ref path) = args.mcp_config {
        return zigma_core::mcp::McpWorkspaceConfig::load_from_path(path)
            .map_err(anyhow::Error::msg);
    }
    let default_path = workspace_root.join(".zigma/mcp.json");
    if default_path.is_file() {
        return zigma_core::mcp::McpWorkspaceConfig::load_from_path(&default_path)
            .map_err(anyhow::Error::msg);
    }
    Ok(zigma_core::mcp::McpWorkspaceConfig::default())
}

async fn run_skills_and_mcp_commands(
    args: &Args,
    workspace_root: &std::path::Path,
) -> anyhow::Result<Option<bool>> {
    use std::sync::Arc;
    use zigma_core::governance::{CircuitBreakerConfig, FlightRecorder};
    use zigma_core::mcp::{
        parse_namespaced_tool_id, serve_stdio_loop, start_streamable_http_server,
        DiagnosticSeverity, GovernedCallContext, GovernedMcpGateway, McpClientManager, McpContent,
        McpToolCall, McpToolExecutor, SkillRegistry, StreamableHttpServerConfig,
    };
    use zigma_core::mcp_server::{ReadOnlyMcpExecutor, ZigmaReadOnlyMcpServer};
    use zigma_core::security::{IsolationBoundary, SessionId, TenantContext, TenantId};

    if args.skills_list {
        let mut reg = SkillRegistry::new();
        reg.reload(workspace_root);
        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&reg.skills)?);
        } else if reg.skills.is_empty() {
            println!("No skills discovered in .zigma/skills, .agents/skills, or ~/.zigma/skills.");
        } else {
            print!("{}", reg.compact_catalog());
            println!(
                "({} skill(s), {} error(s), {} warning(s))",
                reg.skills.len(),
                reg.error_count(),
                reg.warning_count()
            );
        }
        return Ok(Some(true));
    }

    if args.skills_validate {
        let mut reg = SkillRegistry::new();
        reg.reload(workspace_root);
        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&reg.diagnostics)?);
        } else {
            println!(
                "Validated {} skill(s): {} error(s), {} warning(s).",
                reg.skills.len(),
                reg.error_count(),
                reg.warning_count()
            );
            for d in &reg.diagnostics {
                let badge = match d.severity {
                    DiagnosticSeverity::Error => "ERROR",
                    DiagnosticSeverity::Warning => "WARN",
                };
                println!("[{badge}] {} ({}): {}", d.skill_id, d.field, d.message);
            }
        }
        if reg.error_count() > 0 {
            anyhow::bail!("Skill validation failed with {} error(s)", reg.error_count());
        }
        return Ok(Some(true));
    }

    if let Some(ref skill_id) = args.skill_show {
        let mut reg = SkillRegistry::new();
        reg.reload(workspace_root);
        let activated = reg.activate(skill_id).map_err(anyhow::Error::msg)?;
        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&activated)?);
        } else {
            println!("{}", activated.prompt_block);
        }
        return Ok(Some(true));
    }

    if args.mcp_serve_stdio {
        let handler = Arc::new(ZigmaReadOnlyMcpServer::new(workspace_root.to_path_buf()));
        let stdin = tokio::io::BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        serve_stdio_loop(stdin, stdout, handler).await?;
        return Ok(Some(true));
    }

    if args.mcp_serve_http {
        let bind_addr: std::net::SocketAddr = args
            .mcp_http_bind
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid --mcp-http-bind '{}': {e}", args.mcp_http_bind))?;
        let bearer_token = args
            .mcp_auth_token_env
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .and_then(|env_name| std::env::var(env_name).ok())
            .filter(|v| !v.is_empty());
        let cfg = StreamableHttpServerConfig {
            bind_addr,
            path: args.mcp_http_path.clone(),
            allowed_origins: args.mcp_allowed_origins.clone(),
            allow_non_loopback_bind: args.mcp_allow_non_loopback,
            bearer_token,
            ..StreamableHttpServerConfig::loopback_default()
        };
        let handler = Arc::new(ZigmaReadOnlyMcpServer::new(workspace_root.to_path_buf()));
        let handle = start_streamable_http_server(cfg, handler)
            .await
            .map_err(anyhow::Error::msg)?;
        eprintln!(
            "Zigma read-only MCP Streamable HTTP server listening on {}",
            handle.endpoint_url(&args.mcp_http_path)
        );
        let _ = tokio::signal::ctrl_c().await;
        handle.shutdown();
        return Ok(Some(true));
    }

    if let Some(ref server_name) = args.mcp_test_server {
        let cfg = load_mcp_workspace_config(args, workspace_root)?;
        let entry = cfg
            .servers
            .iter()
            .find(|s| s.name == *server_name)
            .ok_or_else(|| anyhow::anyhow!("MCP server '{server_name}' not found in config"))?;
        let mut mgr = McpClientManager::new();
        mgr.connect_entry(entry, args.mcp_auth_token_env.as_deref())
            .await
            .map_err(anyhow::Error::msg)?;
        let tools = match mgr.get_executor(&entry.name) {
            Some(exec) => exec.list_tools().await.map_err(anyhow::Error::msg)?,
            None => Vec::new(),
        };
        let info = mgr.server_info(&entry.name).await;
        let stderr = mgr.recent_stderr(&entry.name);
        let transport = mgr.transport_label(&entry.name).unwrap_or("unknown");
        mgr.shutdown_all().await;
        let mut payload = serde_json::json!({
            "server": entry.name,
            "transport": transport,
            "server_info": info,
            "tool_count": tools.len(),
            "tools": tools.iter().map(|t| &t.name).collect::<Vec<_>>(),
        });
        if transport == "stdio" {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("stderr_tail".to_string(), serde_json::json!(stderr));
            }
        }
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(Some(true));
    }

    if args.mcp_list_tools {
        let local = Arc::new(ZigmaReadOnlyMcpServer::new(workspace_root.to_path_buf()));
        let mut all_tools = zigma_core::mcp::McpServerHandler::list_tools(local.as_ref())
            .await
            .map_err(anyhow::Error::msg)?;
        let cfg = load_mcp_workspace_config(args, workspace_root)?;
        let (mgr, errs) =
            McpClientManager::connect_from_config(&cfg, args.mcp_auth_token_env.as_deref()).await;
        for (name, err) in errs {
            eprintln!("[MCP WARN] Skipping server '{name}': {err}");
        }
        if let Ok(remote_tools) = mgr.list_tools().await {
            all_tools.extend(remote_tools);
        }
        mgr.shutdown_all().await;
        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&all_tools)?);
        } else {
            for t in &all_tools {
                let ro = t
                    .annotations
                    .as_ref()
                    .and_then(|a| a.read_only_hint)
                    .unwrap_or(false);
                let untrusted = t
                    .annotations
                    .as_ref()
                    .map(|a| a.untrusted)
                    .unwrap_or(false);
                println!(
                    "- {} [read_only={ro}, untrusted={untrusted}] {}",
                    t.name,
                    t.description.as_deref().unwrap_or("")
                );
            }
        }
        return Ok(Some(true));
    }

    if let Some(ref tool_name) = args.mcp_call {
        let arguments: serde_json::Value = match args.mcp_args.as_deref() {
            Some(raw) => serde_json::from_str(raw)
                .map_err(|e| anyhow::anyhow!("Invalid --mcp-args JSON: {e}"))?,
            None => serde_json::json!({}),
        };
        let tenant = TenantContext::new(
            TenantId::new("cli-local"),
            SessionId::random(),
            IsolationBoundary::SharedProcessIsolatedMemory,
        );
        let audit_path = workspace_root.join(".zigma/audit/mcp_flight_recorder.jsonl");
        if let Some(parent) = audit_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let recorder = FlightRecorder::from_file(&audit_path).ok().map(Arc::new);
        let breaker_cfg = CircuitBreakerConfig {
            task_id: format!("cli-mcp-{tool_name}"),
            max_iterations: 4,
            ..Default::default()
        };
        let call = McpToolCall {
            name: tool_name.clone(),
            arguments,
            meta: None,
        };
        let ctx = GovernedCallContext {
            tenant: &tenant,
            task_id: "cli-mcp",
            session_id: tenant.session_id.as_str(),
            active_skill: None,
            explicitly_approved: args.mcp_approve,
        };

        let result = if let Some((srv_name, _)) = parse_namespaced_tool_id(tool_name) {
            let cfg = load_mcp_workspace_config(args, workspace_root)?;
            let entry = cfg
                .servers
                .iter()
                .find(|s| s.name == srv_name && s.enabled)
                .ok_or_else(|| {
                    anyhow::anyhow!("Enabled MCP server '{srv_name}' not found in config")
                })?;
            let mut mgr = McpClientManager::new();
            mgr.connect_entry(entry, args.mcp_auth_token_env.as_deref())
                .await
                .map_err(anyhow::Error::msg)?;
            let exec = mgr
                .get_executor(&entry.name)
                .ok_or_else(|| anyhow::anyhow!("MCP client '{}' unavailable", entry.name))?;
            let mut gw = GovernedMcpGateway::new(exec, breaker_cfg);
            if let Some(rec) = recorder {
                gw = gw.with_flight_recorder(rec);
            }
            let res = gw.execute_governed(&ctx, &call).await;
            mgr.shutdown_all().await;
            res.map_err(anyhow::Error::msg)?
        } else {
            let local = Arc::new(ReadOnlyMcpExecutor(Arc::new(ZigmaReadOnlyMcpServer::new(
                workspace_root.to_path_buf(),
            ))));
            let mut gw = GovernedMcpGateway::new(local as Arc<dyn McpToolExecutor>, breaker_cfg);
            if let Some(rec) = recorder {
                gw = gw.with_flight_recorder(rec);
            }
            gw.execute_governed(&ctx, &call)
                .await
                .map_err(anyhow::Error::msg)?
        };

        if args.agent_json {
            println!("{}", serde_json::to_string_pretty(&result)?);
        } else {
            for item in &result.content {
                if let Some(t) = McpContent::as_text(item) {
                    println!("{t}");
                }
            }
        }
        return Ok(Some(true));
    }

    Ok(None)
}
