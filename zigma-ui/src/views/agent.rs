use super::fill_available_width;
use crate::agent_state::{
    default_system_prompt, now_ms, scan_local_agent_models, AgentChatSession, AgentMessage,
    AgentRole,
};
use crate::bridge::{AgentTurnLaunch, Bridge, BridgeCommand};
use crate::file_dialog;
use crate::state::UiState;
use crate::theme::palette;
use crate::ui_kit::{section_card, status_pill, surface_header, CardTone};
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, TextEdit};
use std::path::PathBuf;

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    if let Some(path) = file_dialog::take("agent_local_model") {
        state.agent.local_model_path = path.display().to_string();
    }
    if let Some(path) = file_dialog::take("agent_local_tokenizer") {
        state.agent.local_tokenizer_path = path.display().to_string();
    }

    // Resizable Left Sidebar: Chat Sessions, Model/API Backend, Persona & MCP Tools
    egui::Panel::left("agent_chat_sidebar")
        .resizable(true)
        .default_size(280.0)
        .size_range(210.0..=440.0)
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    fill_available_width(ui);
                    ui.horizontal(|ui| {
                        ui.heading("🤖 Zigma Agent");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .button("➕ New")
                                .on_hover_text("Start a new conversation")
                                .clicked()
                                && !state.agent.is_generating
                            {
                                let idx = state.agent.store.sessions.len() + 1;
                                let sys = default_system_prompt(&state.agent.persona);
                                state.agent.store.sessions.insert(
                                    0,
                                    AgentChatSession::new(format!("Chat {idx}"), sys),
                                );
                                state.agent.active_session_idx = 0;
                                state.agent.store.save_default();
                            }
                        });
                    });
                    ui.separator();

                    // Saved Chat Sessions
                    ui.label(RichText::new("Conversations").strong().small());
                    let mut delete_idx: Option<usize> = None;
                    let session_count = state.agent.store.sessions.len();
                    for idx in 0..session_count {
                        let is_active = state.agent.active_session_idx == idx;
                        let title = state.agent.store.sessions[idx].title.clone();
                        let msg_count = state.agent.store.sessions[idx].messages.len();
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(
                                    is_active,
                                    format!("{title} ({msg_count})"),
                                )
                                .clicked()
                                && !state.agent.is_generating
                            {
                                state.agent.active_session_idx = idx;
                            }
                            if session_count > 1 && !state.agent.is_generating {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("🗑").clicked() {
                                            delete_idx = Some(idx);
                                        }
                                    },
                                );
                            }
                        });
                    }
                    if let Some(d_idx) = delete_idx {
                        state.agent.store.sessions.remove(d_idx);
                        if state.agent.active_session_idx >= state.agent.store.sessions.len() {
                            state.agent.active_session_idx =
                                state.agent.store.sessions.len().saturating_sub(1);
                        }
                        state.agent.store.save_default();
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // Backend Selection
                    ui.label(RichText::new("Model Backend").strong().small());
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(
                            &mut state.agent.backend_mode,
                            "local".into(),
                            "⚡ Local",
                        );
                        ui.selectable_value(
                            &mut state.agent.backend_mode,
                            "remote_node".into(),
                            "📡 Remote Node",
                        );
                        ui.selectable_value(
                            &mut state.agent.backend_mode,
                            "openai_compat".into(),
                            "🌐 API",
                        );
                    });

                    ui.add_space(4.0);
                    if state.agent.backend_mode == "local" {
                        ui.horizontal(|ui| {
                            ui.label("Model:");
                            if ui.small_button("Browse…").clicked() {
                                file_dialog::pick_file(
                                    ui.ctx(),
                                    "agent_local_model",
                                    Some("Select Local LLM (.gguf, .safetensors, .zigma)"),
                                    &[("Models", &["gguf", "safetensors", "zigma"])],
                                );
                            }
                            if ui.small_button("↻").on_hover_text("Rescan models/ & checkpoints/").clicked() {
                                state.agent.discovered_models = scan_local_agent_models();
                            }
                        });
                        ui.add(
                            TextEdit::singleline(&mut state.agent.local_model_path)
                                .desired_width(f32::INFINITY)
                                .hint_text("models/qwen2.5-3b-instruct-q4_k_m.gguf"),
                        );
                        if !state.agent.discovered_models.is_empty() {
                            egui::ComboBox::from_id_salt("agent_discovered_models")
                                .width(ui.available_width())
                                .selected_text("Pick discovered model…")
                                .show_ui(ui, |ui| {
                                    for m in &state.agent.discovered_models {
                                        if ui
                                            .selectable_label(state.agent.local_model_path == *m, m)
                                            .clicked()
                                        {
                                            state.agent.local_model_path = m.clone();
                                        }
                                    }
                                });
                        }
                        ui.horizontal(|ui| {
                            ui.label("Tokenizer (opt):");
                            if ui.small_button("Browse…").clicked() {
                                file_dialog::pick_file(
                                    ui.ctx(),
                                    "agent_local_tokenizer",
                                    Some("Select Tokenizer JSON"),
                                    &[("JSON", &["json"])],
                                );
                            }
                        });
                        ui.add(
                            TextEdit::singleline(&mut state.agent.local_tokenizer_path)
                                .desired_width(f32::INFINITY)
                                .hint_text("auto-detected from GGUF or sibling"),
                        );
                    } else if state.agent.backend_mode == "remote_node" {
                        ui.label("Cluster Node Endpoint:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.remote_node_endpoint)
                                .desired_width(f32::INFINITY)
                                .hint_text("http://192.168.1.9:50051"),
                        );
                        if !state.cluster_nodes.is_empty() {
                            ui.horizontal_wrapped(|ui| {
                                for node in &state.cluster_nodes {
                                    let active =
                                        state.agent.remote_node_endpoint == node.endpoint;
                                    if ui.selectable_label(active, &node.label).clicked() {
                                        state.agent.remote_node_endpoint = node.endpoint.clone();
                                    }
                                }
                            });
                        }
                        ui.label("Remote Model Filename:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.remote_model_name)
                                .desired_width(f32::INFINITY)
                                .hint_text("cora_qwen_q4_k_m.gguf"),
                        );
                        ui.label(
                            RichText::new("Runs on Pixel / Arch via gRPC GenerateText with zero Mac M4 GPU/RAM contention.")
                                .small()
                                .weak(),
                        );
                    } else {
                        ui.label("API Base URL:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.api_base_url)
                                .desired_width(f32::INFINITY)
                                .hint_text("http://127.0.0.1:11434/v1"),
                        );
                        ui.horizontal(|ui| {
                            if ui.small_button("Ollama").clicked() {
                                state.agent.api_base_url = "http://127.0.0.1:11434/v1".into();
                            }
                            if ui.small_button("LM Studio").clicked() {
                                state.agent.api_base_url = "http://127.0.0.1:1234/v1".into();
                            }
                            if ui.small_button("OpenAI").clicked() {
                                state.agent.api_base_url = "https://api.openai.com/v1".into();
                            }
                        });
                        ui.label("Model Name:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.api_model)
                                .desired_width(f32::INFINITY)
                                .hint_text("qwen2.5:7b / llama3.2 / gpt-4o-mini"),
                        );
                        ui.label("API Key (optional / env OPENAI_API_KEY):");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.api_key)
                                .password(true)
                                .desired_width(f32::INFINITY)
                                .hint_text("sk-… (blank for local Ollama)"),
                        );
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // Persona & MCP Tools
                    ui.label(RichText::new("Persona & Zigma MCP Tools").strong().small());
                    ui.checkbox(
                        &mut state.agent.tools_enabled,
                        "Enable Zigma Tools (models, GGUF, DB, Studio)",
                    );
                    ui.checkbox(
                        &mut state.agent.attach_active_context,
                        "Auto-attach Context Packet (Zigma DB + Git)",
                    );
                    ui.checkbox(
                        &mut state.agent.permission_gate.budget.allow_tier2_auto,
                        "Auto-approve Tier-2 bounded checks",
                    );

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(RichText::new("🧠 Continuous Learning").strong().small());
                    ui.checkbox(
                        &mut state.agent.auto_learn_enabled,
                        "Auto-learn from everyday tasks",
                    )
                    .on_hover_text(
                        "Automatically recalls relevant past lessons into prompts and records completed task workflows to .zigma/agent_memory.jsonl",
                    );
                    ui.label(
                        RichText::new(format!(
                            "Episodes: {} | Tools: {} | SFT Ready: {}",
                            state.agent.learning_stats.total_episodes,
                            state.agent.learning_stats.tool_workflows_learned,
                            state.agent.learning_stats.golden_sft_ready
                        ))
                        .small()
                        .weak(),
                    );
                    ui.horizontal(|ui| {
                        if ui
                            .small_button("📦 Export SFT")
                            .on_hover_text(
                                "Distill high-scoring everyday tasks into .zigma/continuous_learning/agent_sft.txt",
                            )
                            .clicked()
                        {
                            bridge.send(BridgeCommand::ExportAgentSftDataset);
                            state.agent.status_line = "Exporting learned tasks to SFT dataset…".into();
                        }
                        if ui
                            .small_button("🚀 Fine-Tune")
                            .on_hover_text(
                                "Load .zigma/continuous_learning/agent_sft.txt into Training view",
                            )
                            .clicked()
                        {
                            state.training.data =
                                ".zigma/continuous_learning/agent_sft.txt".to_string();
                            state.view = crate::state::View::Training;
                        }
                    });
                    if !state.agent.last_sft_export_note.is_empty() {
                        ui.label(
                            RichText::new(&state.agent.last_sft_export_note)
                                .small()
                                .color(Color32::from_rgb(135, 225, 165)),
                        );
                    }
                    ui.add_space(4.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui
                            .small_button("🛡 Run Watchdog")
                            .on_hover_text("Assemble Context Packet from Zigma DB + Git and scan for anomalies off the render thread")
                            .clicked()
                        {
                            let request_id = state.agent.next_watchdog_req_id();
                            let run_id = state.attached_process.as_ref().map(|p| p.run_id.clone());
                            let worker = (!state.worker_endpoint.trim().is_empty())
                                .then(|| state.worker_endpoint.trim().to_string());
                            bridge.send(BridgeCommand::RunAgentWatchdog {
                                request_id,
                                active_run_id: run_id,
                                worker_endpoint: worker,
                            });
                            state.agent.status_line = "Running Watchdog & Context Snapshot…".into();
                        }
                        if ui
                            .small_button("🧪 Cargo Check")
                            .on_hover_text("Queue Tier-2 bounded `cargo check` verification")
                            .clicked()
                        {
                            let action = zigma_core::agent::AgentAction::RunCargoVerify {
                                subcommand: "check".into(),
                            };
                            match state.agent.permission_gate.evaluate(&action, false) {
                                zigma_core::agent::PermissionDecision::Allowed => {
                                    let turn_id = state.agent.active_turn_id;
                                    bridge.send(BridgeCommand::RunApprovedAgentAction {
                                        turn_id,
                                        action,
                                    });
                                }
                                zigma_core::agent::PermissionDecision::NeedsApproval { .. } => {
                                    let run_id =
                                        state.attached_process.as_ref().map(|p| p.run_id.clone());
                                    state.agent.pending_approval =
                                        Some(crate::agent_state::PendingAgentApproval {
                                            action,
                                            target_run_id: run_id,
                                        });
                                }
                                zigma_core::agent::PermissionDecision::Denied { reason } => {
                                    state.agent.status_line = format!("Denied: {reason}");
                                }
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Temp:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.temperature).desired_width(48.0),
                        );
                        ui.label("Max Tok:");
                        ui.add(
                            TextEdit::singleline(&mut state.agent.max_tokens).desired_width(56.0),
                        );
                    });

                    ui.horizontal_wrapped(|ui| {
                        for (id, label) in [
                            ("engineer", "🛠 Engineer"),
                            ("director", "🎨 Director"),
                            ("trainer", "📈 Trainer"),
                        ] {
                            let active = state.agent.persona == id;
                            if ui.selectable_label(active, label).clicked() {
                                state.agent.persona = id.into();
                                if let Some(sess) = state.agent.active_session_mut() {
                                    sess.system_prompt = default_system_prompt(id);
                                }
                                state.agent.store.save_default();
                            }
                        }
                    });

                    if let Some(sess) = state.agent.active_session_mut() {
                        ui.label(RichText::new("System Prompt:").small().weak());
                        if ui
                            .add(
                                TextEdit::multiline(&mut sess.system_prompt)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(3),
                            )
                            .changed()
                        {
                            state.agent.store.save_default();
                        }
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // Progressive Disclosure Skills Panel (SKILL.md)
                    let enabled_count = state.agent.skills.iter().filter(|s| s.enabled).count();
                    let total_skills = state.agent.skills.len();
                    egui::CollapsingHeader::new(
                        RichText::new(format!(
                            "📚 Skills ({enabled_count}/{total_skills})"
                        ))
                        .strong()
                        .small(),
                    )
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.small(
                                RichText::new("Progressive disclosure (SKILL.md)")
                                    .weak(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("🔄 Rescan").clicked() {
                                        let ws = std::env::current_dir()
                                            .unwrap_or_else(|_| PathBuf::from("."));
                                        let (skills, diags) =
                                            crate::agent_skills::discover_skills_with_diagnostics(
                                                &ws,
                                            );
                                        let errs = diags
                                            .iter()
                                            .filter(|d| {
                                                d.severity
                                                    == crate::agent_skills::DiagnosticSeverity::Error
                                            })
                                            .count();
                                        let warns = diags.len().saturating_sub(errs);
                                        state.agent.skills = skills;
                                        state.agent.skills_status = Some(format!(
                                            "Found {} skill(s) ({errs} err, {warns} warn)",
                                            state.agent.skills.len()
                                        ));
                                    }
                                },
                            );
                        });

                        let mut trigger_skill: Option<String> = None;
                        for skill in &mut state.agent.skills {
                            ui.horizontal(|ui| {
                                let risk_badge = match skill.schema.risk_tier {
                                    crate::agent_skills::SkillRiskTier::ReadOnly => "RO",
                                    crate::agent_skills::SkillRiskTier::Mutating => "MUT",
                                    crate::agent_skills::SkillRiskTier::Privileged => "PRIV",
                                };
                                let hover = if skill.scripts.is_empty() {
                                    format!(
                                        "{} (id={} v{}, risk={}, src={})",
                                        skill.description,
                                        skill.schema.id,
                                        skill.schema.version,
                                        skill.schema.risk_tier,
                                        skill.source
                                    )
                                } else {
                                    format!(
                                        "{} (id={} v{}, risk={}, src={}) · scripts: {}",
                                        skill.description,
                                        skill.schema.id,
                                        skill.schema.version,
                                        skill.schema.risk_tier,
                                        skill.source,
                                        skill.scripts.join(", ")
                                    )
                                };
                                let err_tag = if skill.has_errors { " ⚠" } else { "" };
                                ui.checkbox(
                                    &mut skill.enabled,
                                    format!("{} [{risk_badge}]{err_tag}", skill.name),
                                )
                                .on_hover_text(hover);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("▶")
                                            .on_hover_text(format!(
                                                "Trigger /skill {} in composer",
                                                skill.name
                                            ))
                                            .clicked()
                                        {
                                            trigger_skill = Some(skill.name.clone());
                                        }
                                    },
                                );
                            });
                        }
                        if let Some(sname) = trigger_skill {
                            state.agent.composer_input = format!("/skill {sname} ");
                        }

                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(RichText::new("➕ New SKILL.md").small())
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.add(
                                    TextEdit::singleline(&mut state.agent.new_skill_name)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("skill-slug (e.g. lora-recipe)"),
                                );
                                ui.add(
                                    TextEdit::singleline(&mut state.agent.new_skill_desc)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Short 1-line description"),
                                );
                                if ui.small_button("Create .zigma/skills/…").clicked() {
                                    let ws = std::env::current_dir()
                                        .unwrap_or_else(|_| PathBuf::from("."));
                                    match crate::agent_skills::scaffold_new_skill(
                                        &ws,
                                        &state.agent.new_skill_name,
                                        &state.agent.new_skill_desc,
                                    ) {
                                        Ok(path) => {
                                            state.agent.new_skill_name.clear();
                                            state.agent.new_skill_desc.clear();
                                            state.agent.skills =
                                                crate::agent_skills::discover_skills(&ws);
                                            state.agent.skills_status =
                                                Some(format!("Created {}", path.display()));
                                        }
                                        Err(e) => {
                                            state.agent.skills_status = Some(format!("⚠️ {e}"));
                                        }
                                    }
                                }
                            });
                        if let Some(ref st) = state.agent.skills_status {
                            ui.small(RichText::new(st).color(Color32::from_rgb(130, 210, 170)));
                        }
                    });

                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(
                        RichText::new("🔌 MCP (stdio + Streamable HTTP)").strong().small(),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let mcp_path = PathBuf::from(".zigma/mcp.json");
                        match zigma_core::mcp::McpWorkspaceConfig::load_from_path(&mcp_path) {
                            Ok(cfg) => {
                                let enabled = cfg.servers.iter().filter(|s| s.enabled).count();
                                ui.horizontal(|ui| {
                                    ui.small(format!(
                                        ".zigma/mcp.json ({enabled}/{} enabled)",
                                        cfg.servers.len()
                                    ));
                                    if ui.small_button("🔍 Discover").clicked() {
                                        bridge.send(BridgeCommand::DiscoverMcpTools {
                                            turn_id: state.agent.active_turn_id,
                                        });
                                    }
                                });
                                for srv in &cfg.servers {
                                    let tlabel = match &srv.transport {
                                        zigma_core::mcp::McpServerTransportConfig::Stdio { .. } => "stdio",
                                        zigma_core::mcp::McpServerTransportConfig::StreamableHttp { .. } => "http",
                                    };
                                    let trust = if srv.trusted { "trusted" } else { "untrusted" };
                                    ui.small(format!(
                                        "• {} [{tlabel}, {trust}{}]",
                                        srv.name,
                                        if srv.enabled { "" } else { ", disabled" }
                                    ));
                                }
                            }
                            Err(_) => {
                                ui.small(
                                    RichText::new("No .zigma/mcp.json configured (built-in read-only server available via --mcp-serve-stdio / --mcp-serve-http).")
                                        .weak(),
                                );
                            }
                        }
                        ui.small(
                            RichText::new("External mutating, network-egress, secret-touching, and untrusted MCP calls always require explicit approval.")
                                .weak(),
                        );
                    });

                    ui.add_space(6.0);
                    if ui
                        .button(
                            RichText::new(format!(
                                "🛡 Maintenance Windows ({})",
                                state.agent.db_scheduled_tasks.len()
                            ))
                            .small()
                            .strong()
                            .color(if state.agent.show_maintenance_panel {
                                palette::CYAN
                            } else {
                                palette::TEXT_PRIMARY
                            }),
                        )
                        .on_hover_text(
                            "Open SQLite-backed Scheduled Tasks & Maintenance Windows dashboard",
                        )
                        .clicked()
                    {
                        state.agent.show_maintenance_panel = !state.agent.show_maintenance_panel;
                        if state.agent.show_maintenance_panel && !state.agent.db_schedules_loaded {
                            state.agent.db_schedules_busy = true;
                            bridge.send(BridgeCommand::LoadDbScheduledTasks);
                        }
                    }

                    ui.add_space(4.0);
                    let active_scheds = state
                        .agent
                        .schedule_store
                        .tasks
                        .iter()
                        .filter(|t| t.enabled)
                        .count();
                    egui::CollapsingHeader::new(
                        RichText::new(format!(
                            "⏰ Scheduler ({active_scheds}/{})",
                            state.agent.schedule_store.tasks.len()
                        ))
                        .strong()
                        .small(),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let now = now_ms();
                        let mut toggle_id: Option<(String, bool)> = None;
                        let mut delete_id: Option<String> = None;

                        if state.agent.schedule_store.tasks.is_empty() {
                            ui.small(
                                RichText::new("No scheduled tasks. Ask the agent to schedule one or add below.")
                                    .weak(),
                            );
                        } else {
                            for task in &state.agent.schedule_store.tasks {
                                let status_str = if !task.enabled {
                                    "paused/done".to_string()
                                } else {
                                    let rem = (task.next_fire_ms - now).max(0) / 1_000;
                                    format!("in {rem}s")
                                };
                                ui.horizontal(|ui| {
                                    ui.small(format!(
                                        "{} {} ({}, {status_str}, #{} )",
                                        if task.enabled { "🟢" } else { "⏸" },
                                        task.name,
                                        task.kind_summary(),
                                        task.run_count
                                    ))
                                    .on_hover_text(format!(
                                        "id: {}\n{}",
                                        task.id,
                                        task.action_summary()
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("🗑").clicked() {
                                                delete_id = Some(task.id.clone());
                                            }
                                            let lbl = if task.enabled { "⏸" } else { "▶" };
                                            if ui.small_button(lbl).clicked() {
                                                toggle_id = Some((task.id.clone(), !task.enabled));
                                            }
                                        },
                                    );
                                });
                            }
                        }

                        if let Some((id, en)) = toggle_id {
                            match state.agent.schedule_store.set_enabled(&id, en, now) {
                                Ok(_) => {
                                    state.agent.schedule_store.save_default();
                                    state.agent.sched_status = None;
                                }
                                Err(e) => state.agent.sched_status = Some(format!("⚠️ {e}")),
                            }
                        }
                        if let Some(id) = delete_id {
                            state.agent.schedule_store.remove_task(&id);
                            state.agent.schedule_store.save_default();
                        }

                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(RichText::new("➕ Add Schedule").small())
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.add(
                                    TextEdit::singleline(&mut state.agent.new_sched_name)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Name (e.g. Check loss)"),
                                );
                                ui.horizontal(|ui| {
                                    ui.selectable_value(
                                        &mut state.agent.new_sched_mode,
                                        "once".into(),
                                        "In (s)",
                                    );
                                    ui.selectable_value(
                                        &mut state.agent.new_sched_mode,
                                        "every".into(),
                                        "Every (s)",
                                    );
                                    ui.selectable_value(
                                        &mut state.agent.new_sched_mode,
                                        "cron".into(),
                                        "Cron",
                                    );
                                });
                                ui.add(
                                    TextEdit::singleline(&mut state.agent.new_sched_value)
                                        .desired_width(f32::INFINITY)
                                        .hint_text(if state.agent.new_sched_mode == "cron" {
                                            "*/5 * * * *"
                                        } else {
                                            "60"
                                        }),
                                );
                                ui.add(
                                    TextEdit::singleline(&mut state.agent.new_sched_prompt)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Agent prompt when triggered"),
                                );
                                if ui.small_button("Create Schedule").clicked() {
                                    use crate::agent_scheduler::{ScheduleKind, ScheduledAction};
                                    let val = state.agent.new_sched_value.trim();
                                    let kind_res = match state.agent.new_sched_mode.as_str() {
                                        "once" => val
                                            .parse::<u64>()
                                            .map_err(|_| "Enter delay seconds (>= 1)".to_string())
                                            .and_then(|s| {
                                                if s == 0 {
                                                    Err("Delay must be >= 1s".to_string())
                                                } else {
                                                    let delta = i64::try_from(s)
                                                        .unwrap_or(86_400)
                                                        .saturating_mul(1_000);
                                                    Ok(ScheduleKind::OneShot {
                                                        fire_at_ms: now.saturating_add(delta),
                                                    })
                                                }
                                            }),
                                        "cron" => Ok(ScheduleKind::Cron {
                                            expr: val.to_string(),
                                        }),
                                        _ => val
                                            .parse::<u64>()
                                            .map_err(|_| "Enter interval seconds (>= 1)".to_string())
                                            .map(|every_seconds| ScheduleKind::Interval {
                                                every_seconds,
                                            }),
                                    };
                                    let prompt = state.agent.new_sched_prompt.trim().to_string();
                                    if prompt.is_empty() {
                                        state.agent.sched_status =
                                            Some("⚠️ Prompt cannot be empty.".into());
                                    } else if let Ok(kind) = kind_res {
                                        match state.agent.schedule_store.add_task(
                                            state.agent.new_sched_name.clone(),
                                            kind,
                                            ScheduledAction::AgentPrompt { prompt },
                                            None,
                                            now,
                                        ) {
                                            Ok(_) => {
                                                state.agent.schedule_store.save_default();
                                                state.agent.new_sched_name.clear();
                                                state.agent.new_sched_prompt.clear();
                                                state.agent.sched_status =
                                                    Some("Schedule saved.".into());
                                            }
                                            Err(e) => {
                                                state.agent.sched_status = Some(format!("⚠️ {e}"))
                                            }
                                        }
                                    } else if let Err(e) = kind_res {
                                        state.agent.sched_status = Some(format!("⚠️ {e}"));
                                    }
                                }
                            });
                        if let Some(ref st) = state.agent.sched_status {
                            ui.small(RichText::new(st).color(Color32::from_rgb(130, 210, 170)));
                        }
                    });
                });
        });

    // Main Chat / Maintenance Windows Area
    egui::CentralPanel::default().show(ui, |ui| {
        fill_available_width(ui);

        if state.agent.show_maintenance_panel {
            if !state.agent.db_schedules_loaded && !state.agent.db_schedules_busy {
                state.agent.db_schedules_busy = true;
                bridge.send(BridgeCommand::LoadDbScheduledTasks);
            }
            draw_scheduled_tasks_panel(ui, state, bridge);
            return;
        }

        // Auto-sized Bottom Composer Panel so wrapped quick chips never push the composer off-screen.
        egui::Panel::bottom("agent_chat_composer_pane")
            .resizable(false)
            .show(ui, |ui| {
                fill_available_width(ui);
                ui.add_space(4.0);

                // Quick Action Prompt Chips
                ui.horizontal_wrapped(|ui| {
                    for (label, prompt) in [
                        ("📊 Training Status", "Check my active training status and latest loss/tok/s."),
                        ("🖥 Cluster Health", "Probe all my Zigma cluster nodes and report status & latency."),
                        ("📦 Checkpoints", "List my saved training checkpoints."),
                        ("📂 Models", "List all local models in my Zigma workspace."),
                        ("🏷 Tokenizers", "List my registered labeled tokenizers."),
                        ("🎨 Craft Image Prompt", "Craft a cinematic cyberpunk photography prompt and push it into Image Studio for me."),
                    ] {
                        if ui.small_button(label).clicked() && !state.agent.is_generating {
                            state.agent.composer_input = prompt.into();
                            submit_user_message(state, bridge);
                        }
                    }
                });

                ui.add_space(4.0);

                // Slash Command Autocomplete Bar when typing `/`
                let trimmed_start = state.agent.composer_input.trim_start();
                let mut slash_suggestions: Vec<(&'static str, String, &'static str)> = Vec::new();
                if trimmed_start.starts_with('/') && !trimmed_start.contains('\n') {
                    let query = trimmed_start.to_ascii_lowercase();
                    for (cmd, desc) in [
                        ("/help", "List available slash commands"),
                        ("/status", "Check active training status & loss"),
                        ("/nodes", "Probe all Zigma cluster nodes"),
                        ("/models", "List local workspace models"),
                        ("/checkpoints", "List saved training checkpoints"),
                        ("/skills", "List discovered SKILL.md skills"),
                        ("/schedule", "List agent scheduled tasks"),
                        ("/mcp", "Show configured .zigma/mcp.json servers"),
                        ("/clear", "Clear current chat messages"),
                    ] {
                        if query == "/" || cmd.starts_with(&query) {
                            slash_suggestions.push((cmd, format!("{cmd} "), desc));
                        }
                    }
                    for sk in &state.agent.skills {
                        let cmd = format!("/skill {}", sk.name);
                        if query == "/"
                            || cmd.to_ascii_lowercase().starts_with(&query)
                            || query.starts_with("/skill")
                                && sk
                                    .name
                                    .to_ascii_lowercase()
                                    .contains(query.trim_start_matches("/skill").trim())
                        {
                            slash_suggestions.push(("skill", format!("{cmd} "), "Activate skill"));
                        }
                    }
                }
                if !slash_suggestions.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.small(RichText::new("Commands:").weak());
                        for (_, fill, desc) in slash_suggestions.iter().take(8) {
                            if ui
                                .small_button(fill.trim())
                                .on_hover_text(*desc)
                                .clicked()
                            {
                                state.agent.composer_input = fill.clone();
                                ui.ctx()
                                    .memory_mut(|m| m.request_focus(egui::Id::unique("agent_composer_input")));
                            }
                        }
                    });
                    ui.add_space(2.0);
                }

                // Composer Box
                let composer_id = egui::Id::unique("agent_composer_input");
                let composer_focused = ui.ctx().memory(|m| m.has_focus(composer_id));
                let mut send_triggered = false;
                if composer_focused {
                    ui.ctx().input_mut(|i| {
                        // Enter (or Cmd+Enter) sends; Shift+Enter inserts a newline.
                        if (i.key_pressed(egui::Key::Enter) && !i.modifiers.shift)
                            || (i.modifiers.command && i.key_pressed(egui::Key::Enter))
                        {
                            i.consume_key(i.modifiers, egui::Key::Enter);
                            send_triggered = true;
                        } else if !state.agent.composer_input.contains('\n') {
                            if i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp) {
                                state.agent.navigate_composer_history(-1);
                            } else if i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown) {
                                state.agent.navigate_composer_history(1);
                            } else if !slash_suggestions.is_empty()
                                && i.consume_key(egui::Modifiers::NONE, egui::Key::Tab)
                            {
                                state.agent.composer_input = slash_suggestions[0].1.clone();
                            }
                        }
                    });
                }

                ui.horizontal(|ui| {
                    let _input_resp = ui.add(
                        TextEdit::multiline(&mut state.agent.composer_input)
                            .id(composer_id)
                            .desired_width((ui.available_width() - 105.0).max(120.0))
                            .desired_rows(3)
                            .hint_text("Message Zigma Agent… (Enter to send, Shift+Enter newline, ↑/↓ history, / commands)"),
                    );
                    ui.vertical(|ui| {
                        if !state.agent.is_generating {
                            if ui
                                .add_sized(
                                    [92.0, 34.0],
                                    egui::Button::new(RichText::new("▶ Send").strong()),
                                )
                                .clicked()
                            {
                                send_triggered = true;
                            }
                        } else if ui
                            .add_sized(
                                [92.0, 34.0],
                                egui::Button::new(
                                    RichText::new("⏹ Stop").color(Color32::from_rgb(245, 120, 120)),
                                ),
                            )
                            .clicked()
                        {
                            let _ = state.agent.next_turn_id();
                            state.agent.is_generating = false;
                            state.agent.streaming_buffer.clear();
                            bridge.send(BridgeCommand::CancelAgentTurn);
                            state.agent.status_line = "Cancelled by user.".into();
                        }
                    });
                });

                if send_triggered && !state.agent.is_generating {
                    submit_user_message(state, bridge);
                }
            });

        // Header Bar
        let last_assistant_reply = state.agent.active_session().and_then(|s| {
            s.messages
                .iter()
                .rev()
                .find(|m| m.role == AgentRole::Assistant && !m.content.trim().is_empty())
                .map(|m| m.content.clone())
        });
        ui.horizontal(|ui| {
            let title = state
                .agent
                .active_session()
                .map(|s| s.title.clone())
                .unwrap_or_else(|| "Zigma Agent".into());
            ui.heading(title);
            ui.add_space(6.0);
            if ui
                .selectable_label(!state.agent.show_maintenance_panel, "💬 Chat")
                .clicked()
            {
                state.agent.show_maintenance_panel = false;
            }
            if ui
                .selectable_label(
                    state.agent.show_maintenance_panel,
                    format!(
                        "⏰ Scheduled Tasks ({})",
                        state.agent.db_scheduled_tasks.len()
                    ),
                )
                .clicked()
            {
                state.agent.show_maintenance_panel = true;
                if !state.agent.db_schedules_loaded && !state.agent.db_schedules_busy {
                    state.agent.db_schedules_busy = true;
                    bridge.send(BridgeCommand::LoadDbScheduledTasks);
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("🧹 Clear Chat").clicked() && !state.agent.is_generating {
                    if let Some(sess) = state.agent.active_session_mut() {
                        sess.messages.clear();
                        sess.updated_at_ms = now_ms();
                    }
                    state.agent.store.save_default();
                }

                let speak_resp = ui
                    .add_enabled(
                        last_assistant_reply.is_some(),
                        egui::Button::new("🔊 Speak").small(),
                    )
                    .on_hover_text(
                        "Speak the latest assistant reply using Voice Studio's active TTS engine",
                    )
                    .on_disabled_hover_text(
                        "Send a message to enable speaking the latest assistant reply",
                    );
                if speak_resp.clicked() {
                    if let Some(ref reply_text) = last_assistant_reply {
                        speak_agent_text(state, bridge, reply_text.clone());
                    }
                }

                ui.separator();
                ui.scope(|ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    ui.label(
                        RichText::new(&state.agent.status_line)
                            .small()
                            .color(Color32::from_rgb(135, 210, 245)),
                    );
                });
            });
        });
        ui.separator();

        // Early-Warning Watchdog Alerts & Repeated-Failure Escalation & Tier-2/3 Approval Banners
        if let Some(pending_summary) = state
            .agent
            .pending_approval
            .as_ref()
            .map(|p| (p.action.tier(), p.action.summary()))
        {
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(45, 36, 18))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "🔐 Approval Required ({:?}): {}",
                                pending_summary.0, pending_summary.1
                            ))
                            .strong()
                            .color(Color32::from_rgb(250, 210, 110)),
                        );
                        if ui.small_button("✅ Approve").clicked() {
                            if let Some(claimed) = state.agent.take_pending_approval() {
                                let turn_id = state.agent.active_turn_id;
                                bridge.send(BridgeCommand::RunApprovedAgentAction {
                                    turn_id,
                                    action: claimed.action,
                                });
                            }
                        }
                        if ui.small_button("❌ Reject").clicked() {
                            let _ = state.agent.take_pending_approval();
                            state.agent.status_line = "Action rejected by user.".into();
                        }
                    });
                });
            ui.add_space(4.0);
        }

        // Interactive External MCP Tool Approval Cards (Approve Once / Deny / Scoped Retry)
        let mcp_cards = state.agent.pending_mcp_approvals.clone();
        for card in mcp_cards {
            let tier_badge = match card.risk_tier {
                crate::agent_skills::SkillRiskTier::ReadOnly => "RO",
                crate::agent_skills::SkillRiskTier::Mutating => "MUT",
                crate::agent_skills::SkillRiskTier::Privileged => "PRIV",
            };
            let mut flags = Vec::new();
            if card.annotations.untrusted {
                flags.push("untrusted");
            }
            if card.annotations.destructive_hint.unwrap_or(false) {
                flags.push("mutating");
            }
            if card.annotations.network_egress {
                flags.push("network");
            }
            if card.annotations.touches_secrets {
                flags.push("secret");
            }
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(42, 34, 24))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "🔐 MCP Approval [{tier_badge}] {} ({})",
                                card.tool_id, card.server_name
                            ))
                            .strong()
                            .color(Color32::from_rgb(250, 210, 110)),
                        );
                        if !flags.is_empty() {
                            ui.small(
                                RichText::new(format!("[{}]", flags.join(", ")))
                                    .color(Color32::from_rgb(255, 160, 120)),
                            );
                        }
                        ui.small(
                            RichText::new(format!(
                                "attempt {}/{}",
                                card.attempt_count, card.max_attempts
                            ))
                            .weak(),
                        );
                    });
                    if !card.redacted_args_summary.is_empty() {
                        ui.small(
                            RichText::new(format!("args (redacted): {}", card.redacted_args_summary))
                                .monospace()
                                .weak(),
                        );
                    }
                    ui.horizontal(|ui| {
                        match &card.status {
                            crate::agent_state::McpApprovalStatus::Pending => {
                                if ui.small_button("✅ Approve Once").clicked() {
                                    if let Some(claimed) = state.agent.claim_mcp_approval(card.id) {
                                        bridge.send(BridgeCommand::ExecuteApprovedMcpCall {
                                            approval_id: claimed.id,
                                            turn_id: state.agent.active_turn_id,
                                            server_name: claimed.server_name,
                                            tool_id: claimed.tool_id,
                                            arguments_json: claimed.arguments_json,
                                        });
                                    }
                                }
                                if ui.small_button("❌ Deny").clicked() {
                                    state.agent.deny_mcp_approval(card.id);
                                    state.agent.status_line =
                                        format!("Denied MCP call '{}'.", card.tool_id);
                                }
                            }
                            crate::agent_state::McpApprovalStatus::Running => {
                                ui.small(
                                    RichText::new("⏳ Running through GovernedMcpGateway…")
                                        .color(Color32::from_rgb(130, 200, 250)),
                                );
                            }
                            crate::agent_state::McpApprovalStatus::Failed(err) => {
                                ui.small(
                                    RichText::new(format!("Failed: {err}"))
                                        .color(Color32::from_rgb(255, 130, 130)),
                                );
                                if card.can_retry() && ui.small_button("↻ Retry (Scoped)").clicked()
                                {
                                    state.agent.retry_mcp_approval(card.id);
                                }
                                if ui.small_button("❌ Dismiss").clicked() {
                                    state.agent.deny_mcp_approval(card.id);
                                }
                            }
                        }
                    });
                });
            ui.add_space(4.0);
        }

        if let Some(ref esc) = state.agent.escalation_report.clone() {
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(52, 22, 24))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "🚨 Repeated-Failure Escalation ({}x): {}",
                                esc.consecutive_count, esc.diagnosis
                            ))
                            .strong()
                            .color(Color32::from_rgb(255, 130, 130)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                state.agent.escalation_report = None;
                            }
                        });
                    });
                    for opt in &esc.fix_options {
                        ui.label(RichText::new(format!("  • {opt}")).small());
                    }
                });
            ui.add_space(4.0);
        }

        if !state.agent.watchdog_alerts.is_empty() {
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(38, 30, 20))
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "🛡 Watchdog Alerts ({}):",
                            state.agent.watchdog_alerts.len()
                        ))
                        .strong()
                        .small()
                        .color(Color32::from_rgb(245, 195, 100)),
                    );
                    for a in &state.agent.watchdog_alerts {
                        ui.label(
                            RichText::new(format!("• [{:?}] {} — {}", a.severity, a.title, a.detail))
                                .small(),
                        );
                    }
                });
            ui.add_space(4.0);
        }

        // Scrollable chat log fills all remaining vertical space above the bottom composer panel
        egui::ScrollArea::vertical()
            .id_salt("agent_chat_messages_scroll")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                fill_available_width(ui);
                let messages = state
                    .agent
                    .active_session()
                    .map(|s| s.messages.clone())
                    .unwrap_or_default();

                if messages.is_empty() && !state.agent.is_generating {
                    ui.add_space(24.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("Welcome to Zigma Agent")
                                .size(18.0)
                                .strong()
                                .color(Color32::from_rgb(140, 215, 255)),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "Chat with a local GGUF / Safetensors LLM or Ollama / OpenAI-compatible API.\n\
                                 Zigma Agent can inspect your models, tokenizers, datasets, Zigma DB runs, and send prompts straight to Image Studio.",
                            )
                            .weak(),
                        );
                    });
                }

                let mut feedback_click: Option<(usize, String, bool)> = None;
                for (idx, msg) in messages.iter().enumerate() {
                    let (header, accent, fill, border) = match msg.role {
                        AgentRole::User => (
                            "👤 You".to_string(),
                            palette::VIOLET,
                            palette::VIOLET_FILL,
                            CardTone::VioletProgram.border_color(),
                        ),
                        AgentRole::Assistant => (
                            "🤖 Zigma Agent".to_string(),
                            palette::CYAN,
                            palette::BG_CARD,
                            CardTone::CyanNode.border_color(),
                        ),
                        AgentRole::Tool => (
                            format!(
                                "🔧 Tool: {}",
                                msg.tool_name.as_deref().unwrap_or("mcp")
                            ),
                            if msg.is_error {
                                palette::CORAL
                            } else {
                                palette::AMBER
                            },
                            palette::BG_WELL,
                            if msg.is_error {
                                CardTone::CoralDanger.border_color()
                            } else {
                                CardTone::AmberWarn.border_color()
                            },
                        ),
                    };

                    egui::Frame::new()
                        .fill(fill)
                        .stroke(egui::Stroke::new(1.0, border))
                        .corner_radius(egui::CornerRadius::same(9))
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(header).strong().color(accent));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("📋 Copy")
                                            .on_hover_text("Copy message text")
                                            .clicked()
                                        {
                                            ui.ctx().copy_text(msg.content.clone());
                                        }
                                        if msg.role == AgentRole::Assistant {
                                            if ui
                                                .small_button("🔊 Speak")
                                                .on_hover_text("Speak this reply using Voice Studio's active TTS engine")
                                                .clicked()
                                            {
                                                speak_agent_text(state, bridge, msg.content.clone());
                                            }
                                            if let Some(ref ep_id) = msg.episode_id {
                                                let down_lbl = if msg.feedback == Some(-1) {
                                                    "👎 Noted"
                                                } else {
                                                    "👎"
                                                };
                                                if ui
                                                    .small_button(down_lbl)
                                                    .on_hover_text("Mark as caution (-1.0) so Agent avoids repeating this")
                                                    .clicked()
                                                {
                                                    feedback_click = Some((idx, ep_id.clone(), false));
                                                }
                                                let up_lbl = if msg.feedback == Some(1) {
                                                    "👍 Learned"
                                                } else {
                                                    "👍"
                                                };
                                                if ui
                                                    .small_button(up_lbl)
                                                    .on_hover_text("Reinforce (+1.0) & include in SFT continuous learning")
                                                    .clicked()
                                                {
                                                    feedback_click = Some((idx, ep_id.clone(), true));
                                                }
                                            }
                                        }
                                    },
                                );
                            });
                            ui.add_space(3.0);
                            if msg.role == AgentRole::Tool {
                                egui::CollapsingHeader::new(
                                    RichText::new("View tool output").small().weak(),
                                )
                                .id_salt(format!("tool_out_{idx}"))
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&msg.content).monospace().small(),
                                        )
                                        .wrap()
                                        .selectable(true),
                                    );
                                });
                            } else {
                                render_message_with_code_blocks(ui, &msg.content);
                            }
                        });
                    ui.add_space(6.0);
                }

                if let Some((msg_idx, episode_id, positive)) = feedback_click {
                    if let Some(sess) = state.agent.active_session_mut() {
                        if let Some(m) = sess.messages.get_mut(msg_idx) {
                            m.feedback = Some(if positive { 1 } else { -1 });
                        }
                    }
                    state.agent.store.save_default();
                    bridge.send(BridgeCommand::RateAgentEpisode {
                        episode_id,
                        positive,
                    });
                }

                if state.agent.is_generating {
                    egui::Frame::group(ui.style())
                        .fill(Color32::from_rgb(20, 30, 28))
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(
                                    RichText::new("🤖 Zigma Agent (streaming…)")
                                        .strong()
                                        .color(Color32::from_rgb(135, 235, 175)),
                                );
                            });
                            if !state.agent.streaming_buffer.is_empty() {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(RichText::new(&state.agent.streaming_buffer))
                                        .wrap()
                                        .selectable(true),
                                );
                            }
                        });
                }
            });
    });
}

fn draw_scheduled_tasks_panel(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    let active_count = state
        .agent
        .db_scheduled_tasks
        .iter()
        .filter(|t| t.enabled)
        .count();
    let total_count = state.agent.db_scheduled_tasks.len();

    // Top View Switcher Row
    ui.horizontal(|ui| {
        ui.heading(
            RichText::new("⏰ Scheduled Tasks & Maintenance Windows").color(palette::TEXT_PRIMARY),
        );
        ui.add_space(6.0);
        if ui
            .selectable_label(!state.agent.show_maintenance_panel, "💬 Chat")
            .clicked()
        {
            state.agent.show_maintenance_panel = false;
        }
        let _ = ui.selectable_label(
            state.agent.show_maintenance_panel,
            format!("⏰ Scheduled Tasks ({active_count}/{total_count})"),
        );
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            fill_available_width(ui);

            surface_header(
                ui,
                "GOVERNED AUTONOMOUS OPS · SQLITE + FLIGHT RECORDER",
                "Scheduled Tasks & Maintenance Windows",
                "Manage recurring health probes, governance drift audits, nightly GPU training windows, PII hygiene scrubs, and golden trajectory evaluations.",
                CardTone::VioletProgram,
                |ui| {
                    let (pill_text, pill_tone) = if state.agent.db_schedules_busy {
                        ("SYNCING…".to_string(), CardTone::CyanNode)
                    } else if total_count == 0 {
                        ("NO TASKS".to_string(), CardTone::AmberWarn)
                    } else {
                        (
                            format!("ACTIVE {active_count}/{total_count}"),
                            CardTone::EmeraldSecure,
                        )
                    };
                    status_pill(ui, &pill_text, pill_tone);
                },
            );

            ui.add_space(8.0);

            // Action Toolbar
            ui.horizontal_wrapped(|ui| {
                let busy = state.agent.db_schedules_busy;
                if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(
                            RichText::new("⚡ Seed Default Presets")
                                .strong()
                                .color(palette::CYAN),
                        ),
                    )
                    .on_hover_text(
                        "Idempotently seed all 5 recommended Zigma maintenance presets into zigma-db",
                    )
                    .clicked()
                {
                    state.agent.db_schedules_busy = true;
                    bridge.send(BridgeCommand::SeedDefaultScheduledTasks);
                }
                if ui
                    .add_enabled(!busy, egui::Button::new("↻ Refresh from DB"))
                    .clicked()
                {
                    state.agent.db_schedules_busy = true;
                    bridge.send(BridgeCommand::LoadDbScheduledTasks);
                }
                if ui
                    .add_enabled(!busy, egui::Button::new("🔍 Inspect Latest FlightRecorder"))
                    .clicked()
                {
                    state.agent.db_schedules_busy = true;
                    bridge.send(BridgeCommand::InspectLatestFlightRecord { task_id: None });
                }
                if let Some(ref note) = state.agent.db_schedule_note {
                    ui.add_space(6.0);
                    ui.label(RichText::new(note).small().color(palette::TEXT_SECONDARY));
                }
            });

            ui.add_space(8.0);

            // Time Window Controls (Night-Shift GPU Training)
            section_card(
                ui,
                "🌙 Night-Shift GPU Training Window (UTC)",
                CardTone::VioletProgram,
                |ui| {
                    let start_h = state.agent.night_shift_start_hour.min(23);
                    let end_h = state.agent.night_shift_end_hour.min(23);
                    let poll_m = state.agent.night_shift_poll_mins.clamp(1, 240);
                    let preview_win = zigma_core::scheduler::TimeWindow::new(
                        u16::from(start_h) * 60,
                        u16::from(end_h) * 60,
                        i64::from(poll_m) * 60_000,
                    );
                    let now_ts = now_ms();

                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Start (UTC):").small().color(palette::TEXT_SECONDARY));
                        ui.add(
                            egui::DragValue::new(&mut state.agent.night_shift_start_hour)
                                .range(0..=23)
                                .suffix(":00"),
                        );
                        ui.add_space(8.0);
                        ui.label(RichText::new("Stop (UTC):").small().color(palette::TEXT_SECONDARY));
                        ui.add(
                            egui::DragValue::new(&mut state.agent.night_shift_end_hour)
                                .range(0..=23)
                                .suffix(":00"),
                        );
                        ui.add_space(8.0);
                        ui.label(RichText::new("Poll every:").small().color(palette::TEXT_SECONDARY));
                        ui.add(
                            egui::DragValue::new(&mut state.agent.night_shift_poll_mins)
                                .range(1..=240)
                                .suffix(" min"),
                        );
                        ui.add_space(10.0);

                        match preview_win {
                            Ok(win) => {
                                if win.is_active_at(now_ts) {
                                    status_pill(ui, "WINDOW ACTIVE NOW", CardTone::EmeraldSecure);
                                } else {
                                    status_pill(ui, "OUTSIDE WINDOW (PAUSED)", CardTone::AmberWarn);
                                }
                            }
                            Err(_) => {
                                status_pill(ui, "START == STOP INVALID", CardTone::CoralDanger);
                            }
                        }

                        let can_apply = !state.agent.db_schedules_busy && start_h != end_h;
                        if ui
                            .add_enabled(
                                can_apply,
                                egui::Button::new(
                                    RichText::new("💾 Apply Night-Shift Window").strong(),
                                ),
                            )
                            .clicked()
                        {
                            state.agent.db_schedules_busy = true;
                            bridge.send(BridgeCommand::UpdateScheduledTaskWindow {
                                task_id: "default_night_shift_training".into(),
                                start_hour: state.agent.night_shift_start_hour,
                                end_hour: state.agent.night_shift_end_hour,
                                poll_minutes: state.agent.night_shift_poll_mins,
                            });
                        }
                    });
                    ui.small(
                        RichText::new(
                            "Overnight wrap-around supported (e.g. 22:00 → 06:00 UTC). Inside window: verifies latest checkpoint & marks resume-ready; outside window: gracefully pauses active runs.",
                        )
                        .color(palette::TEXT_MUTED),
                    );
                },
            );

            ui.add_space(8.0);

            // Scheduled Task Cards
            if state.agent.db_scheduled_tasks.is_empty() {
                section_card(ui, "Registered Maintenance Tasks", CardTone::Neutral, |ui| {
                    ui.label(
                        RichText::new(
                            "No scheduled tasks found in ZirconDb yet. Click '⚡ Seed Default Presets' above to populate the 5 recommended Zigma maintenance jobs.",
                        )
                        .color(palette::TEXT_SECONDARY),
                    );
                });
            } else {
                let tasks_snapshot = state.agent.db_scheduled_tasks.clone();
                let busy = state.agent.db_schedules_busy;

                for task in &tasks_snapshot {
                    let status_raw = task.last_status.as_deref().unwrap_or("never_run");
                    let (status_tone, breaker_label, breaker_tone) =
                        classify_scheduled_task_status(status_raw);
                    let border_accent = if !task.enabled {
                        palette::BORDER_SUBTLE
                    } else {
                        match status_tone {
                            CardTone::CoralDanger => palette::CORAL,
                            CardTone::AmberWarn => palette::AMBER,
                            CardTone::EmeraldSecure => palette::EMERALD,
                            _ => palette::CYAN_DIM,
                        }
                    };

                    egui::Frame::NONE
                        .fill(palette::BG_CARD)
                        .stroke(Stroke::new(1.0, border_accent))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());

                            // Card Header: Name + Preset Pill + Active/Paused Toggle + Actions
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(&task.name)
                                        .strong()
                                        .size(14.0)
                                        .color(palette::TEXT_PRIMARY),
                                );
                                status_pill(ui, &task.preset_kind, CardTone::VioletProgram);
                                status_pill(ui, breaker_label, breaker_tone);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add_enabled(
                                                !busy,
                                                egui::Button::new("📋 Flight Log").small(),
                                            )
                                            .on_hover_text(
                                                "Inspect latest FlightRecorder frame for this task",
                                            )
                                            .clicked()
                                        {
                                            state.agent.db_schedules_busy = true;
                                            bridge.send(BridgeCommand::InspectLatestFlightRecord {
                                                task_id: Some(task.task_id.clone()),
                                            });
                                        }
                                        if ui
                                            .add_enabled(
                                                !busy,
                                                egui::Button::new(
                                                    RichText::new("▶ Run Now")
                                                        .small()
                                                        .strong()
                                                        .color(palette::CYAN),
                                                ),
                                            )
                                            .on_hover_text(
                                                "Execute immediately through budget, circuit-breaker, and FlightRecorder gates",
                                            )
                                            .clicked()
                                        {
                                            state.agent.db_schedules_busy = true;
                                            bridge.send(BridgeCommand::RunDbScheduledTaskNow {
                                                task_id: task.task_id.clone(),
                                            });
                                        }
                                        let toggle_text = if task.enabled {
                                            RichText::new("🟢 Active")
                                                .small()
                                                .color(palette::EMERALD)
                                        } else {
                                            RichText::new("⏸ Paused")
                                                .small()
                                                .color(palette::AMBER)
                                        };
                                        if ui
                                            .add_enabled(!busy, egui::Button::new(toggle_text))
                                            .on_hover_text("Toggle task enabled / paused in ZirconDb")
                                            .clicked()
                                        {
                                            state.agent.db_schedules_busy = true;
                                            bridge.send(BridgeCommand::ToggleDbScheduledTask {
                                                task_id: task.task_id.clone(),
                                                enabled: !task.enabled,
                                            });
                                        }
                                    },
                                );
                            });

                            ui.add_space(4.0);

                            // Metadata Row: task_id, cadence, next run, last run
                            let next_utc =
                                zigma_core::scheduler::format_utc_timestamp_ms(task.next_run_at);
                            let last_utc = task
                                .last_run_at
                                .map(zigma_core::scheduler::format_utc_timestamp_ms)
                                .unwrap_or_else(|| "never".into());
                            ui.horizontal_wrapped(|ui| {
                                ui.small(
                                    RichText::new(format!("id: {}", task.task_id))
                                        .monospace()
                                        .color(palette::TEXT_MUTED),
                                );
                                ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                                ui.small(
                                    RichText::new(format!("cadence: {}", task.cron_or_interval))
                                        .monospace()
                                        .color(palette::CYAN),
                                );
                                ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                                ui.small(
                                    RichText::new(format!("next: {next_utc}"))
                                        .color(palette::TEXT_SECONDARY),
                                );
                                ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                                ui.small(
                                    RichText::new(format!("last: {last_utc}"))
                                        .color(palette::TEXT_MUTED),
                                );
                            });

                            ui.add_space(5.0);

                            // Status Badge + Budget Progress
                            let est_tokens = zigma_core::scheduler::estimate_payload_tokens(
                                &task.prompt_payload,
                            );
                            let cap = if task.budget_limit == 0 {
                                50_000u64
                            } else {
                                task.budget_limit
                            };
                            let frac = (est_tokens as f32 / cap.max(1) as f32).clamp(0.0, 1.0);
                            ui.horizontal_wrapped(|ui| {
                                status_pill(ui, status_raw, status_tone);
                                ui.add_space(8.0);
                                ui.small(
                                    RichText::new(format!("Budget: {est_tokens}/{cap} tok"))
                                        .monospace()
                                        .color(palette::TEXT_SECONDARY),
                                );
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width(110.0)
                                        .fill(if frac > 0.85 {
                                            palette::CORAL
                                        } else {
                                            palette::CYAN_DIM
                                        }),
                                );
                            });
                        });
                    ui.add_space(6.0);
                }
            }

            ui.add_space(6.0);

            // Latest FlightRecorder Outcome Inspector
            section_card(
                ui,
                "🛫 Latest FlightRecorder Audit Outcome",
                CardTone::CyanNode,
                |ui| {
                    if let Some(ref rec) = state.agent.latest_flight_record {
                        ui.horizontal_wrapped(|ui| {
                            if rec.chain_verified {
                                status_pill(ui, "SHA-256 CHAIN VERIFIED", CardTone::EmeraldSecure);
                            } else {
                                status_pill(ui, "CHAIN INTEGRITY ALERT", CardTone::CoralDanger);
                            }
                            status_pill(
                                ui,
                                if rec.success { "SUCCESS" } else { "FAILED / GATED" },
                                if rec.success {
                                    CardTone::EmeraldSecure
                                } else {
                                    CardTone::CoralDanger
                                },
                            );
                            ui.small(
                                RichText::new(format!(
                                    "frame #{}/{} · {} · {} ms",
                                    rec.sequence_number,
                                    rec.total_frames,
                                    rec.timestamp_utc,
                                    rec.duration_ms
                                ))
                                .monospace()
                                .color(palette::TEXT_SECONDARY),
                            );
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.small(
                                RichText::new(format!("task: {}", rec.task_id))
                                    .monospace()
                                    .color(palette::CYAN),
                            );
                            ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                            ui.small(
                                RichText::new(format!("phase: {}", rec.phase))
                                    .color(palette::TEXT_SECONDARY),
                            );
                            ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                            ui.small(
                                RichText::new(format!("tool: {}", rec.tool_name))
                                    .monospace()
                                    .color(palette::VIOLET),
                            );
                            ui.small(RichText::new("·").color(palette::TEXT_MUTED));
                            ui.small(
                                RichText::new(format!("record: {}", rec.record_id))
                                    .monospace()
                                    .color(palette::TEXT_MUTED),
                            );
                        });
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(&rec.reasoning)
                                .small()
                                .color(palette::TEXT_PRIMARY),
                        );
                        if !rec.sanitized_result.is_empty() {
                            ui.add_space(4.0);
                            egui::Frame::NONE
                                .fill(palette::BG_WELL)
                                .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    let preview: String =
                                        rec.sanitized_result.chars().take(1_200).collect();
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(preview)
                                                .small()
                                                .monospace()
                                                .color(palette::TEXT_SECONDARY),
                                        )
                                        .wrap()
                                        .selectable(true),
                                    );
                                });
                        }
                    } else {
                        ui.small(
                            RichText::new(
                                "No FlightRecorder audit frames loaded yet. Trigger '▶ Run Now' on a task or click '🔍 Inspect Latest FlightRecorder'.",
                            )
                            .color(palette::TEXT_MUTED),
                        );
                    }
                },
            );
        });
}

fn classify_scheduled_task_status(status: &str) -> (CardTone, &'static str, CardTone) {
    let low = status.trim().to_ascii_lowercase();
    if low.starts_with("circuit_tripped") || low.starts_with("gated_circuit_breaker") {
        (
            CardTone::CoralDanger,
            "CIRCUIT TRIPPED",
            CardTone::CoralDanger,
        )
    } else if low.starts_with("gated_budget") {
        (CardTone::AmberWarn, "BUDGET GATED", CardTone::AmberWarn)
    } else if low.starts_with("failed") || low.starts_with("eval_failed") {
        (CardTone::CoralDanger, "BREAKER WATCH", CardTone::AmberWarn)
    } else if low.starts_with("alert") {
        (CardTone::AmberWarn, "DRIFT / ALERT", CardTone::AmberWarn)
    } else if low.starts_with("ok") {
        (
            CardTone::EmeraldSecure,
            "BREAKER CLOSED",
            CardTone::EmeraldSecure,
        )
    } else {
        (CardTone::Neutral, "BREAKER CLOSED", CardTone::CyanNode)
    }
}

fn speak_agent_text(state: &UiState, bridge: &Bridge, text: String) {
    let ref_wav = (!state.voice.reference_wav_path.trim().is_empty())
        .then(|| PathBuf::from(state.voice.reference_wav_path.trim()));
    bridge.send(BridgeCommand::VoiceSpeakOnly {
        text,
        tts_backend: state.voice.tts_backend,
        tts_worker_endpoint: state.voice.tts_worker_endpoint.clone(),
        voice: if state.voice.tts_backend == crate::voice_state::VoiceTtsBackend::CandleKokoro {
            state.voice.clone_kokoro_voice.clone()
        } else {
            state.voice.selected_voice.clone()
        },
        rate_wpm: state.voice.speech_rate_wpm,
        speed: state.voice.clone_speed,
        exaggeration: state.voice.clone_exaggeration,
        cfg_weight: state.voice.clone_cfg_weight,
        reference_wav: ref_wav,
        reference_text: state.voice.reference_text.clone(),
        export_path: None,
    });
}

fn submit_user_message(state: &mut UiState, bridge: &Bridge) {
    let raw = state.agent.composer_input.trim().to_string();
    if raw.is_empty() || state.agent.is_generating {
        return;
    }
    state.agent.record_composer_history(&raw);

    if raw.eq_ignore_ascii_case("/clear") {
        state.agent.composer_input.clear();
        if let Some(sess) = state.agent.active_session_mut() {
            sess.messages.clear();
        }
        state.agent.store.save_default();
        return;
    }
    if matches!(
        raw.to_ascii_lowercase().as_str(),
        "/help" | "/skills" | "/schedule" | "/mcp"
    ) {
        state.agent.composer_input.clear();
        let reply = match raw.to_ascii_lowercase().as_str() {
            "/help" => "**Available Slash Commands:**\n\
                - `/status` — Check active training status & loss\n\
                - `/nodes` — Probe all Zigma cluster nodes\n\
                - `/models` — List local models\n\
                - `/checkpoints` — List saved checkpoints\n\
                - `/skills` — List discovered `SKILL.md` skills\n\
                - `/schedule` — List scheduled agent tasks\n\
                - `/mcp` — List configured `.zigma/mcp.json` servers\n\
                - `/skill <name> <task>` — Activate a skill and run a task\n\
                - `/clear` — Clear current chat\n\
                *(Tip: `Enter` sends, `Shift+Enter` inserts newline, `↑`/`↓` recalls input history.)*"
                .to_string(),
            "/schedule" => {
                state.agent.schedule_store =
                    crate::agent_scheduler::AgentScheduleStore::load_default();
                if state.agent.schedule_store.tasks.is_empty() {
                    "No scheduled tasks. Ask the agent to schedule one (e.g. *\"Check training loss every 60 seconds\"*) or add one in the left sidebar **⏰ Scheduler**.".to_string()
                } else {
                    let now = now_ms();
                    let list = state
                        .agent
                        .schedule_store
                        .tasks
                        .iter()
                        .map(|t| {
                            let st = if !t.enabled {
                                "paused/done".to_string()
                            } else {
                                format!("next in {}s", (t.next_fire_ms - now).max(0) / 1_000)
                            };
                            format!(
                                "- `{}` **{}** ({}, {}, runs={}) — {}",
                                t.id,
                                t.name,
                                t.kind_summary(),
                                st,
                                t.run_count,
                                t.action_summary()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    format!(
                        "**Scheduled Tasks ({}):**\n{list}",
                        state.agent.schedule_store.tasks.len()
                    )
                }
            }
            "/skills" => {
                let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                state.agent.skills = crate::agent_skills::discover_skills(&ws);
                if state.agent.skills.is_empty() {
                    "No skills found in `.zigma/skills/`.".to_string()
                } else {
                    let list = state
                        .agent
                        .skills
                        .iter()
                        .map(|s| format!("- `{}` — {}", s.name, s.description))
                        .collect::<Vec<_>>()
                        .join("\n");
                    format!("**Discovered Skills ({}):**\n{list}", state.agent.skills.len())
                }
            }
            _ => match zigma_core::mcp::McpWorkspaceConfig::load_from_path(std::path::Path::new(
                ".zigma/mcp.json",
            )) {
                Ok(cfg) if !cfg.servers.is_empty() => {
                    let list = cfg
                        .servers
                        .iter()
                        .map(|s| {
                            format!(
                                "- `{}` ({}, {})",
                                s.name,
                                if s.enabled { "enabled" } else { "disabled" },
                                if s.trusted { "trusted" } else { "untrusted" }
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    format!("**Configured `.zigma/mcp.json` Servers:**\n{list}")
                }
                Ok(_) => "`.zigma/mcp.json` has 0 servers configured.".to_string(),
                Err(e) => format!("No `.zigma/mcp.json` loaded: {e}"),
            },
        };
        if let Some(sess) = state.agent.active_session_mut() {
            sess.messages.push(AgentMessage {
                role: AgentRole::User,
                content: raw,
                tool_name: None,
                is_error: false,
                timestamp_ms: now_ms(),
                episode_id: None,
                feedback: None,
            });
            sess.messages.push(AgentMessage {
                role: AgentRole::Assistant,
                content: reply,
                tool_name: None,
                is_error: false,
                timestamp_ms: now_ms(),
                episode_id: None,
                feedback: None,
            });
            sess.updated_at_ms = now_ms();
        }
        state.agent.store.save_default();
        return;
    }
    let mut explicit_skill_body = String::new();
    let text = if let Some(rest) = raw
        .strip_prefix("/skill ")
        .or_else(|| raw.strip_prefix("/SKILL "))
    {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let skill_name = parts.next().unwrap_or("").trim();
        let task = parts.next().unwrap_or("").trim();
        if !state
            .agent
            .skills
            .iter()
            .any(|s| s.name.eq_ignore_ascii_case(skill_name))
        {
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            state.agent.skills = crate::agent_skills::discover_skills(&ws);
        }
        if let Some(skill) = state
            .agent
            .skills
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(skill_name))
        {
            if let Ok(full) = crate::agent_skills::load_skill_full(skill) {
                explicit_skill_body = format!(
                    "\n\n<active_skill name=\"{}\">\n{}\n</active_skill>\n",
                    skill.name, full
                );
            }
        } else {
            state.agent.composer_input.clear();
            state.agent.status_line = format!("Skill '{skill_name}' not found (try /skills).");
            return;
        }
        if task.is_empty() {
            format!("Apply the `{skill_name}` skill.")
        } else {
            task.to_string()
        }
    } else {
        match raw.to_ascii_lowercase().as_str() {
            "/status" => "Check my active training status and latest loss/tok/s.".to_string(),
            "/nodes" => "Probe all my Zigma cluster nodes and report status & latency.".to_string(),
            "/models" => "List all local models in my Zigma workspace.".to_string(),
            "/checkpoints" => "List my saved training checkpoints.".to_string(),
            _ => raw,
        }
    };
    state.agent.composer_input.clear();
    dispatch_agent_prompt(state, bridge, text, &explicit_skill_body);
}

pub fn dispatch_agent_prompt(
    state: &mut UiState,
    bridge: &Bridge,
    text: String,
    explicit_skill_body: &str,
) {
    if state.agent.is_generating {
        return;
    }

    if state.agent.store.sessions.is_empty() {
        state.agent.store.sessions.push(AgentChatSession::new(
            "Zigma Assistant",
            default_system_prompt(&state.agent.persona),
        ));
        state.agent.active_session_idx = 0;
    }

    let (system_prompt, history) = if let Some(sess) = state.agent.active_session_mut() {
        if sess.messages.is_empty()
            && (sess.title.starts_with("Chat ") || sess.title == "Zigma Assistant")
        {
            let preview: String = text.chars().take(28).collect();
            sess.title = if text.len() > 28 {
                format!("{preview}…")
            } else {
                preview
            };
        }
        sess.messages.push(AgentMessage {
            role: AgentRole::User,
            content: text,
            tool_name: None,
            is_error: false,
            timestamp_ms: now_ms(),
            episode_id: None,
            feedback: None,
        });
        sess.updated_at_ms = now_ms();
        (sess.system_prompt.clone(), sess.messages.clone())
    } else {
        return;
    };

    state.agent.store.save_default();
    state.agent.is_generating = true;
    state.agent.streaming_buffer.clear();
    state.agent.status_line = "Dispatching to Zigma Agent…".into();

    let temperature = state
        .agent
        .temperature
        .parse::<f32>()
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);
    let max_tokens = state
        .agent
        .max_tokens
        .parse::<usize>()
        .unwrap_or(512)
        .clamp(32, 4096);

    let mut effective_system_prompt = if state.agent.attach_active_context
        && !state.agent.attached_context_markdown.trim().is_empty()
    {
        format!(
            "{system_prompt}\n\n{}",
            state.agent.attached_context_markdown
        )
    } else {
        system_prompt
    };
    if state.agent.tools_enabled {
        let catalog =
            crate::agent_skills::format_progressive_disclosure_catalog(&state.agent.skills);
        if !catalog.is_empty() {
            effective_system_prompt.push_str(&catalog);
        }
    }
    if !explicit_skill_body.is_empty() {
        effective_system_prompt.push_str(explicit_skill_body);
    }

    let turn_id = state.agent.next_turn_id();
    bridge.send(BridgeCommand::SendAgentMessage(Box::new(AgentTurnLaunch {
        turn_id,
        backend_mode: state.agent.backend_mode.clone(),
        local_model_path: state.agent.local_model_path.clone(),
        local_tokenizer_path: (!state.agent.local_tokenizer_path.trim().is_empty())
            .then(|| PathBuf::from(state.agent.local_tokenizer_path.trim())),
        remote_node_endpoint: state.agent.remote_node_endpoint.clone(),
        remote_model_name: state.agent.remote_model_name.clone(),
        api_base_url: state.agent.api_base_url.clone(),
        api_model: state.agent.api_model.clone(),
        api_key: state.agent.api_key.clone(),
        system_prompt: effective_system_prompt,
        history,
        tools_enabled: state.agent.tools_enabled,
        auto_learn: state.agent.auto_learn_enabled,
        temperature,
        max_tokens,
    })));
}

fn render_message_with_code_blocks(ui: &mut egui::Ui, content: &str) {
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut buffer = String::new();

    let flush_prose = |ui: &mut egui::Ui, text: &str| {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            ui.add(
                egui::Label::new(RichText::new(trimmed))
                    .wrap()
                    .selectable(true),
            );
        }
    };

    let flush_code = |ui: &mut egui::Ui, lang: &str, code: &str| {
        let code_owned = code.trim_end().to_string();
        if code_owned.is_empty() {
            return;
        }
        ui.add_space(3.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(16, 19, 26))
            .stroke(egui::Stroke::new(1.0, Color32::from_rgb(48, 58, 76)))
            .corner_radius(egui::CornerRadius::same(5))
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let badge = if lang.is_empty() { "code" } else { lang };
                    ui.small(
                        RichText::new(badge)
                            .monospace()
                            .color(Color32::from_rgb(125, 190, 245)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("📋 Copy Code").clicked() {
                            ui.ctx().copy_text(code_owned.clone());
                        }
                    });
                });
                ui.separator();
                ui.add(
                    egui::Label::new(
                        RichText::new(&code_owned)
                            .monospace()
                            .size(12.0)
                            .color(Color32::from_rgb(215, 228, 245)),
                    )
                    .wrap()
                    .selectable(true),
                );
            });
        ui.add_space(3.0);
    };

    for line in content.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code {
                flush_prose(ui, &buffer);
                buffer.clear();
                code_lang = rest.trim().to_string();
                in_code = true;
            } else {
                flush_code(ui, &code_lang, &buffer);
                buffer.clear();
                code_lang.clear();
                in_code = false;
            }
        } else {
            if !buffer.is_empty() {
                buffer.push('\n');
            }
            buffer.push_str(line);
        }
    }

    if in_code {
        flush_code(ui, &code_lang, &buffer);
    } else {
        flush_prose(ui, &buffer);
    }
}
