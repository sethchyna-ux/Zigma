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
    if !args.agent_watchdog && !args.agent_preflight && !args.agent_chat {
        return Ok(false);
    }

    let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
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
