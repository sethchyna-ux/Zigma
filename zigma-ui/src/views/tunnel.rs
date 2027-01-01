//! Native `egui` GUI for Zigma Studio's "Node Tunnel & Program Linker".
//!
//! Renders the symmetrical Bi-Directional Tunnel Pipeline where either the
//! External Program End (violet accent) or the Zigma Core Node End (cyan/teal
//! accent) can control state, stream tensors, trigger callbacks, and inspect
//! real-time duplex event logs — backed by live Tonic gRPC `OpenDuplexTunnel`
//! or automatic in-process fallback.

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use zigma_core::tunnel::{LinkState, TunnelConnectionInfo, TunnelProtocol};

use crate::bridge::tunnel::{RemoteTransportState, TunnelLiveTelemetry, TunnelUiBridge};
use crate::bridge::{
    Bridge, BridgeCommand, GenerationLaunch, WorkerStatsSnapshot, ZIGMA_MCP_TOOL_COUNT,
};
use crate::state::UiState;
use crate::sysmon::SysSample;
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};

// Palette unified with Zigma Studio's Obsidian + Cyan/Violet theme (`theme.rs`)
const BG_ROOT: Color32 = palette::BG_ABYSS;
const BG_PANEL: Color32 = palette::BG_CARD;
const BG_CARD_DARK: Color32 = palette::BG_CARD_RAISED;
const BG_INPUT: Color32 = palette::BG_WELL;
const BORDER_SUBTLE: Color32 = palette::BORDER_SUBTLE;

const ACCENT_PROGRAM_PURPLE: Color32 = palette::VIOLET;
const ACCENT_PROGRAM_DIM: Color32 = palette::VIOLET_DIM;

const ACCENT_NODE_CYAN: Color32 = palette::CYAN;
const ACCENT_NODE_DIM: Color32 = palette::CYAN_DIM;

const STATUS_GREEN: Color32 = palette::EMERALD;
const STATUS_AMBER: Color32 = palette::AMBER;
const STATUS_RED: Color32 = palette::CORAL;
const TEXT_PRIMARY: Color32 = palette::TEXT_PRIMARY;
const TEXT_MUTED: Color32 = palette::TEXT_SECONDARY;

enum TunnelUiAction {
    ProbeSelectedNode,
    RunInference,
    RunAgentWatchdog,
    HaltExecution,
    ProgramRepl(String),
    NodeCli(String),
}

/// Top-level entry point called from `ZigmaApp` when `View::TunnelLinker` is active.
pub fn draw(
    ui: &mut Ui,
    state: &mut UiState,
    app_bridge: &Bridge,
    sys: &SysSample,
    worker_stats: Option<&WorkerStatsSnapshot>,
) {
    let cluster_nodes = state.cluster_nodes.clone();
    let worker_endpoint = state.worker_endpoint.clone();
    state
        .tunnel_bridge
        .sync_from_cluster_nodes(&cluster_nodes, &worker_endpoint);
    state.tunnel_bridge.poll_remote_events();
    state
        .tunnel_bridge
        .sync_live_telemetry(TunnelLiveTelemetry {
            sys,
            worker_stats,
            worker_endpoint: &worker_endpoint,
            mcp_tool_count: ZIGMA_MCP_TOOL_COUNT,
            training_running: state.training_running,
            current_step: state.current_step,
            target_steps: state.target_steps,
            inference_running: state.inference_running,
            agent_busy: !state.agent.streaming_buffer.is_empty(),
        });

    let mut persist_needed = false;
    let mut actions = Vec::new();
    render_tunnel_linker_view(
        ui,
        &mut state.tunnel_bridge,
        &mut persist_needed,
        &mut actions,
    );
    for action in actions {
        execute_tunnel_action(action, state, app_bridge);
    }
    if persist_needed {
        state.to_persisted().save();
    }
}

fn execute_tunnel_action(action: TunnelUiAction, state: &mut UiState, app_bridge: &Bridge) {
    match action {
        TunnelUiAction::ProbeSelectedNode => {
            if let Some(ep) = state.tunnel_bridge.selected_node_endpoint() {
                let idx = state.tunnel_bridge.selected_node_index;
                if idx < state.cluster_nodes.len() {
                    state.cluster_nodes[idx].probing = true;
                }
                app_bridge.send(BridgeCommand::ProbeClusterNode {
                    endpoint: ep.clone(),
                });
                app_bridge.send(BridgeCommand::PollWorkerStats(ep.clone()));
                state
                    .tunnel_bridge
                    .record_program_info("PROBE", &format!("Probing node {}", ep));
            }
        }
        TunnelUiAction::RunInference => {
            dispatch_tunnel_inference(state, app_bridge);
        }
        TunnelUiAction::RunAgentWatchdog => {
            let next_req_id = state.agent.active_watchdog_req_id.saturating_add(1);
            state.agent.active_watchdog_req_id = next_req_id;
            let active_run_id = state.attached_process.as_ref().map(|p| p.run_id.clone());
            let worker_ep = state.tunnel_bridge.selected_node_endpoint().or_else(|| {
                let trimmed = state.worker_endpoint.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            });
            app_bridge.send(BridgeCommand::RunAgentWatchdog {
                request_id: next_req_id,
                active_run_id,
                worker_endpoint: worker_ep,
            });
            state
                .tunnel_bridge
                .record_node_info("AGENT", "Dispatched live Agent Watchdog check.");
        }
        TunnelUiAction::HaltExecution => {
            if state.training_running {
                app_bridge.send(BridgeCommand::PauseTraining);
                state
                    .tunnel_bridge
                    .record_node_info("HALT", "Sent PauseTraining to active training run.");
            }
            if !state.agent.streaming_buffer.is_empty() || state.agent.active_turn_id > 0 {
                app_bridge.send(BridgeCommand::CancelAgentTurn);
                state
                    .tunnel_bridge
                    .record_node_info("HALT", "Cancelled active Agent turn.");
            }
        }
        TunnelUiAction::ProgramRepl(expr) => {
            let lower = expr.to_ascii_lowercase();
            if lower.contains("probe") {
                execute_tunnel_action(TunnelUiAction::ProbeSelectedNode, state, app_bridge);
            } else if lower.contains("pause") || lower.contains("halt") {
                execute_tunnel_action(TunnelUiAction::HaltExecution, state, app_bridge);
            } else if lower.contains("inference") || lower.contains("generate") {
                execute_tunnel_action(TunnelUiAction::RunInference, state, app_bridge);
            }
        }
        TunnelUiAction::NodeCli(cmd) => {
            if cmd.contains("--probe") {
                execute_tunnel_action(TunnelUiAction::ProbeSelectedNode, state, app_bridge);
            } else if cmd.contains("--pause") {
                execute_tunnel_action(TunnelUiAction::HaltExecution, state, app_bridge);
            }
        }
    }
}

fn dispatch_tunnel_inference(state: &mut UiState, app_bridge: &Bridge) {
    let ckpt = state.inference_checkpoint.trim().to_string();
    if ckpt.is_empty() {
        state.tunnel_bridge.record_node_info(
            "INFER",
            "No checkpoint selected in Inference view; configure one to run live generation.",
        );
        return;
    }
    if state.inference_running {
        state.tunnel_bridge.record_node_info(
            "INFER",
            "Inference is already running; wait for completion.",
        );
        return;
    }

    let endpoint = state
        .tunnel_bridge
        .selected_node_endpoint()
        .filter(|ep| !ep.trim().is_empty())
        .or_else(|| {
            let trimmed = state.inference_worker_endpoint.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

    let launch = GenerationLaunch {
        checkpoint: PathBuf::from(&ckpt),
        tokenizer_path: {
            let p = state.inference_tokenizer_path.trim();
            if p.is_empty() {
                None
            } else {
                Some(PathBuf::from(p))
            }
        },
        image_path: None,
        vision_checkpoint: None,
        prompt: if state.inference_prompt.trim().is_empty() {
            "Hello from Zigma Tunnel".to_string()
        } else {
            state.inference_prompt.clone()
        },
        tokens: state.inference_tokens.trim().parse::<usize>().unwrap_or(64),
        custom: state.inference_custom,
        compare_kernels: state.inference_compare_kernels,
        kernel_tile: state
            .inference_kernel_tile
            .trim()
            .parse::<u32>()
            .unwrap_or(16),
        temperature: state
            .inference_temperature
            .trim()
            .parse::<f32>()
            .unwrap_or(0.8),
        top_k: state.inference_top_k.trim().parse::<usize>().unwrap_or(40),
        top_p: state.inference_top_p.trim().parse::<f32>().unwrap_or(0.95),
        repeat_penalty: state
            .inference_repeat_penalty
            .trim()
            .parse::<f32>()
            .unwrap_or(1.1),
        seed: state.inference_seed.trim().parse::<u64>().unwrap_or(42),
        stop_sequence: if state.inference_stop_sequence.trim().is_empty() {
            None
        } else {
            Some(state.inference_stop_sequence.clone())
        },
        worker_endpoint: endpoint,
    };

    state.inference_running = true;
    state.inference_output.clear();
    app_bridge.send(BridgeCommand::Generate(launch));
    state.tunnel_bridge.record_node_info(
        "INFER",
        &format!("Dispatched live GenerationLaunch on {}", ckpt),
    );
}

/// Renders the complete Bi-Directional Node Tunnel & Program Linker surface.
fn render_tunnel_linker_view(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    persist_needed: &mut bool,
    actions: &mut Vec<TunnelUiAction>,
) {
    // Only request animation repaints while focused and not minimized (10 FPS cap to avoid lock churn).
    let (focused, minimized) = ui.ctx().input(|i| {
        (
            i.focused,
            i.viewport().minimized.unwrap_or(false),
        )
    });
    if focused
        && !minimized
        && (bridge.is_selected_link_animating()
            || matches!(
                bridge.transport_state,
                RemoteTransportState::Connecting { .. }
            ))
    {
        ui.ctx().request_repaint_after(Duration::from_millis(100));
    }

    crate::views::fill_available_width(ui);

    Frame::new()
        .fill(BG_ROOT)
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            render_top_telemetry_header(ui, bridge);
            ui.add_space(8.0);

            if let Some(err) = bridge.last_error_banner.clone() {
                Frame::new()
                    .fill(Color32::from_rgb(58, 22, 28))
                    .stroke(Stroke::new(1.0, STATUS_RED))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(
                                STATUS_RED,
                                RichText::new(format!("Guardrail / Tunnel Alert: {}", err))
                                    .strong(),
                            );
                            if ui.small_button("Dismiss").clicked() {
                                bridge.last_error_banner = None;
                            }
                        });
                    });
                ui.add_space(8.0);
            }

            let avail = ui.available_size();
            let stacked = avail.x < 860.0;

            if stacked {
                ScrollArea::vertical()
                    .id_salt("tunnel_stacked_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        render_left_directory_sidebar(ui, bridge, persist_needed, actions);
                        ui.add_space(10.0);
                        render_bidirectional_pipeline_panel(ui, bridge, actions);
                        ui.add_space(10.0);
                        render_bidirectional_logs_panel(ui, bridge);
                    });
            } else {
                let sidebar_w = (avail.x * 0.25).clamp(245.0, 290.0);
                let right_w = (avail.x - sidebar_w - 12.0).max(520.0);
                let body_h = avail.y.max(260.0);

                ui.horizontal_top(|ui| {
                    // LEFT SIDEBAR: TUNNEL DIRECTORY & PROTOCOLS
                    ui.allocate_ui_with_layout(
                        Vec2::new(sidebar_w, body_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ScrollArea::vertical()
                                .id_salt("tunnel_sidebar_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    render_left_directory_sidebar(
                                        ui,
                                        bridge,
                                        persist_needed,
                                        actions,
                                    );
                                });
                        },
                    );

                    ui.add_space(12.0);

                    // RIGHT WORKSPACE: BI-DIRECTIONAL PIPELINE + EVENT LOGS
                    ui.allocate_ui_with_layout(
                        Vec2::new(right_w, body_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ScrollArea::vertical()
                                .id_salt("tunnel_workspace_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    render_bidirectional_pipeline_panel(ui, bridge, actions);
                                    ui.add_space(10.0);
                                    render_bidirectional_logs_panel(ui, bridge);
                                });
                        },
                    );
                });
            }
        });

    if bridge.show_new_link_modal {
        render_new_link_modal(ui.ctx(), bridge, persist_needed);
    }
}

fn render_top_telemetry_header(ui: &mut Ui, bridge: &TunnelUiBridge) {
    let active_conn = bridge.active_connection();
    let latency = active_conn.as_ref().map(|c| c.latency_ms).unwrap_or(0.0);
    let throughput = active_conn
        .as_ref()
        .map(|c| c.throughput_mb_s)
        .unwrap_or(0.0);
    let bytes_sent = active_conn.as_ref().map(|c| c.bytes_sent).unwrap_or(0);
    let bytes_recv = active_conn.as_ref().map(|c| c.bytes_received).unwrap_or(0);
    let state_label = active_conn
        .as_ref()
        .map(|c| c.state.label().to_uppercase())
        .unwrap_or_else(|| "STANDBY".to_string());
    let state_color = match active_conn.as_ref().map(|c| c.state) {
        Some(LinkState::Active | LinkState::Linked) => STATUS_GREEN,
        Some(LinkState::Halted | LinkState::CircuitTripped) => STATUS_RED,
        _ => STATUS_AMBER,
    };
    let (sec_label, sec_ok) = bridge.transport_state.security_badge();

    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("⇄")
                        .font(FontId::proportional(18.0))
                        .strong()
                        .color(ACCENT_PROGRAM_PURPLE),
                );
                ui.label(
                    RichText::new("NODE TUNNEL & PROGRAM LINKER")
                        .font(FontId::proportional(15.5))
                        .strong()
                        .color(TEXT_PRIMARY),
                );

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    status_pill(
                        ui,
                        sec_label,
                        if sec_ok {
                            Color32::from_rgb(16, 48, 34)
                        } else {
                            BG_CARD_DARK
                        },
                        if sec_ok { STATUS_GREEN } else { STATUS_AMBER },
                    );
                    ui.add_space(4.0);
                    status_pill(
                        ui,
                        &format!(
                            "DATA: ↑ {} / ↓ {}",
                            format_bytes(bytes_sent),
                            format_bytes(bytes_recv)
                        ),
                        BG_CARD_DARK,
                        ACCENT_NODE_CYAN,
                    );
                    ui.add_space(4.0);
                    status_pill(
                        ui,
                        &format!("THROUGHPUT: {:.1} MB/s", throughput),
                        BG_CARD_DARK,
                        TEXT_PRIMARY,
                    );
                    ui.add_space(4.0);
                    status_pill(
                        ui,
                        &format!("LATENCY: {:.1} ms", latency),
                        BG_CARD_DARK,
                        TEXT_PRIMARY,
                    );
                    ui.add_space(4.0);
                    status_pill(
                        ui,
                        &format!("PEERS: {} LINKED", bridge.linked_peer_count()),
                        BG_CARD_DARK,
                        TEXT_PRIMARY,
                    );
                    ui.add_space(4.0);
                    status_pill(
                        ui,
                        &format!("TUNNEL: {}", state_label),
                        BG_CARD_DARK,
                        state_color,
                    );
                });
            });
        });
}

fn status_pill(ui: &mut Ui, text: &str, fill: Color32, fg: Color32) {
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.0).strong().color(fg));
        });
}

fn render_left_directory_sidebar(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    persist_needed: &mut bool,
    actions: &mut Vec<TunnelUiAction>,
) {
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("TUNNEL DIRECTORY & PROTOCOLS")
                    .size(12.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.separator();
            ui.add_space(4.0);

            // Node Selector (backed by real UiState.cluster_nodes)
            ui.label(RichText::new("Target Compute Node").size(11.0).color(TEXT_MUTED));
            ui.add_space(3.0);
            let (curr_node_name, curr_node_sub) = bridge
                .available_nodes
                .get(bridge.selected_node_index)
                .map(|n| (n.label.clone(), n.summary.clone()))
                .unwrap_or_else(|| ("No Node Configured".to_string(), "127.0.0.1:50051".to_string()));

            Frame::new()
                .fill(BG_CARD_DARK)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let mut selected_idx = bridge.selected_node_index;
                    egui::ComboBox::from_id_salt("tunnel_node_selector")
                        .selected_text(RichText::new(&curr_node_name).strong().color(TEXT_PRIMARY))
                        .width((ui.available_width() - 8.0).max(140.0))
                        .show_ui(ui, |ui| {
                            for (idx, node) in bridge.available_nodes.iter().enumerate() {
                                ui.selectable_value(&mut selected_idx, idx, &node.label);
                            }
                        });
                    if selected_idx != bridge.selected_node_index {
                        bridge.select_node(selected_idx);
                    }
                    ui.label(RichText::new(curr_node_sub).size(10.5).color(TEXT_MUTED));
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let is_live = bridge.transport_state.is_live()
                            || matches!(
                                bridge.transport_state,
                                RemoteTransportState::Connecting { .. }
                            );
                        if is_live {
                            if ui.small_button("Disconnect gRPC").clicked() {
                                bridge.disconnect_live_grpc();
                            }
                        } else if ui.small_button("Connect Live gRPC").clicked() {
                            bridge.connect_selected_node_live();
                        }
                        if ui.small_button("Probe").clicked() {
                            actions.push(TunnelUiAction::ProbeSelectedNode);
                        }
                    });
                });

            ui.add_space(10.0);
            ui.label(
                RichText::new("Active Tunnel Connections")
                    .size(11.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(4.0);

            let connections = bridge.connections();
            for conn in &connections {
                let is_selected = conn.tunnel_id == bridge.selected_tunnel_id;
                let border_col = if is_selected {
                    ACCENT_NODE_CYAN
                } else {
                    BORDER_SUBTLE
                };

                let resp = Frame::new()
                    .fill(BG_CARD_DARK)
                    .stroke(Stroke::new(if is_selected { 1.5 } else { 1.0 }, border_col))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let dot_color = match conn.state {
                                LinkState::Active | LinkState::Linked => STATUS_GREEN,
                                LinkState::Standby => STATUS_AMBER,
                                LinkState::Halted | LinkState::CircuitTripped => STATUS_RED,
                            };
                            ui.colored_label(dot_color, "●");
                            ui.label(
                                RichText::new(&conn.tunnel_id)
                                    .size(11.5)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                        });
                        ui.label(
                            RichText::new(&conn.display_description)
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.horizontal_wrapped(|ui| {
                            if let Some(pid) = conn.pid {
                                ui.label(
                                    RichText::new(format!("PID: {}", pid))
                                        .size(10.0)
                                        .color(TEXT_MUTED),
                                );
                            }
                            ui.colored_label(
                                match conn.state {
                                    LinkState::Active | LinkState::Linked => STATUS_GREEN,
                                    LinkState::Standby => STATUS_AMBER,
                                    _ => STATUS_RED,
                                },
                                RichText::new(format!("{} • Two-Way", conn.state.label()))
                                    .size(10.0),
                            );
                            if let Some(tools) = conn.mcp_tool_count {
                                ui.label(
                                    RichText::new(format!("({} Tools)", tools))
                                        .size(10.0)
                                        .color(ACCENT_NODE_CYAN),
                                );
                            }
                        });
                        ui.label(
                            RichText::new(format!(
                                "↑ {} ({}) · ↓ {} ({})",
                                format_bytes(conn.bytes_sent),
                                conn.packets_sent,
                                format_bytes(conn.bytes_received),
                                conn.packets_received
                            ))
                            .size(10.0)
                            .monospace()
                            .color(TEXT_MUTED),
                        );
                    })
                    .response;

                if resp.interact(Sense::click()).clicked() {
                    bridge.select_tunnel(&conn.tunnel_id);
                }
                ui.add_space(6.0);
            }

            if ui
                .add_sized(
                    [ui.available_width(), 26.0],
                    egui::Button::new(
                        RichText::new("+ Add New Link / Tunnel")
                            .size(11.5)
                            .color(TEXT_PRIMARY),
                    ),
                )
                .clicked()
            {
                bridge.show_new_link_modal = true;
            }
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 22.0],
                    egui::Button::new(
                        RichText::new("Load Demo Links")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    ),
                )
                .on_hover_text("Append optional local simulation demo links")
                .clicked()
            {
                bridge.load_demo_links();
            }

            ui.add_space(10.0);
            ui.separator();
            ui.label(
                RichText::new("Tunnel Protocol")
                    .size(11.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(4.0);

            let current_proto = bridge
                .active_connection()
                .map(|c| c.protocol)
                .unwrap_or(TunnelProtocol::GrpcSharedMemIpc);

            for proto in [
                TunnelProtocol::GrpcSharedMemIpc,
                TunnelProtocol::WebSockets,
                TunnelProtocol::ModelContextProtocol,
                TunnelProtocol::TcpPortForward,
            ] {
                if ui
                    .radio(
                        current_proto == proto,
                        RichText::new(proto.label()).size(11.0),
                    )
                    .clicked()
                {
                    bridge.set_protocol(proto);
                }
            }

            ui.add_space(10.0);
            ui.separator();
            ui.label(
                RichText::new("Governance & Guardrails")
                    .size(11.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(4.0);
            let rules = bridge.guardrails();
            ui.label(
                RichText::new(format!(
                    "Circuit Breaker: {:.0} MB/s budget",
                    rules.max_throughput_mb_per_sec
                ))
                .size(10.5)
                .color(TEXT_MUTED),
            );
            let mut pii_active = rules.pii_redaction_active;
            if ui_kit::labeled_toggle_row(
                ui,
                "PII & Secret Redaction",
                &mut pii_active,
                "Enforce zigma-governance PrivacyFilter + SecretGuardrail scrubbing on all tunnel frames",
            ) {
                bridge
                    .hub
                    .update_guardrails(|g| g.pii_redaction_active = pii_active);
                *persist_needed = true;
            }
            ui_kit::status_pill(
                ui,
                if pii_active {
                    "🛡 GOVERNANCE PII: ACTIVE"
                } else {
                    "⚠ GOVERNANCE PII: BYPASSED"
                },
                if pii_active {
                    CardTone::EmeraldSecure
                } else {
                    CardTone::AmberWarn
                },
            );
            ui.label(
                RichText::new(format!(
                    "Token Rate Limit: {} req/m",
                    rules.max_requests_per_minute
                ))
                .size(10.5)
                .color(TEXT_MUTED),
            );
        });
}

fn render_bidirectional_pipeline_panel(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    actions: &mut Vec<TunnelUiAction>,
) {
    let Some(conn) = bridge.active_connection() else {
        ui.label("Select or create a tunnel connection.");
        return;
    };

    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("BI-DIRECTIONAL TUNNEL PIPELINE — CONTROL FROM EITHER END")
                    .size(12.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.separator();
            ui.add_space(6.0);

            let total_w = ui.available_width();
            if total_w < 740.0 {
                render_program_end_card(ui, bridge, &conn, actions);
                ui.add_space(8.0);
                render_center_routing_hub(ui, bridge, &conn, (total_w - 8.0).max(200.0));
                ui.add_space(8.0);
                render_node_end_card(ui, bridge, &conn, actions);
            } else {
                let card_w = ((total_w - 20.0) * 0.36).max(240.0);
                let center_w = (total_w - card_w * 2.0 - 20.0).max(190.0);

                ui.horizontal_top(|ui| {
                    // 1. LEFT CARD: PROGRAM END (Client / Consumer)
                    ui.allocate_ui_with_layout(
                        Vec2::new(card_w, 0.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            render_program_end_card(ui, bridge, &conn, actions);
                        },
                    );

                    ui.add_space(10.0);

                    // 2. CENTER BRIDGE: TUNNEL BRIDGE & ROUTING HUB
                    ui.allocate_ui_with_layout(
                        Vec2::new(center_w, 0.0),
                        Layout::top_down(Align::Center),
                        |ui| {
                            render_center_routing_hub(ui, bridge, &conn, center_w);
                        },
                    );

                    ui.add_space(10.0);

                    // 3. RIGHT CARD: NODE END (Zigma Core Node)
                    ui.allocate_ui_with_layout(
                        Vec2::new(card_w, 0.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            render_node_end_card(ui, bridge, &conn, actions);
                        },
                    );
                });
            }
        });
}

fn render_program_end_card(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    conn: &TunnelConnectionInfo,
    actions: &mut Vec<TunnelUiAction>,
) {
    Frame::new()
        .fill(BG_CARD_DARK)
        .stroke(Stroke::new(1.5, ACCENT_PROGRAM_PURPLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            Frame::new()
                .fill(ACCENT_PROGRAM_DIM)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(">_ PROGRAM END (Client / Consumer)")
                            .size(11.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                });

            ui.add_space(6.0);
            ui.label(
                RichText::new(&conn.program_title)
                    .size(12.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );

            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("Address").size(10.0).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(&conn.program_address)
                            .size(11.0)
                            .monospace()
                            .color(TEXT_PRIMARY),
                    );
                });
                ui.add_space(14.0);
                ui.vertical(|ui| {
                    ui.label(RichText::new("SDK").size(10.0).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(&conn.program_sdk)
                            .size(11.0)
                            .monospace()
                            .color(TEXT_PRIMARY),
                    );
                });
            });

            ui.add_space(8.0);
            ui.separator();
            ui.label(
                RichText::new("PROGRAM END CONTROLS (Client -> Node)")
                    .size(10.5)
                    .strong()
                    .color(ACCENT_PROGRAM_PURPLE),
            );
            ui.add_space(4.0);

            let btn_w = ((ui.available_width() - 8.0) * 0.5).max(95.0);
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("▶ Run Inference"))
                    .clicked()
                {
                    bridge.program_run_remote_inference();
                    actions.push(TunnelUiAction::RunInference);
                }
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("⚙ Agent Task"))
                    .clicked()
                {
                    bridge.program_trigger_agent_task();
                    actions.push(TunnelUiAction::RunAgentWatchdog);
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("⇄ Stream Tensor"))
                    .clicked()
                {
                    bridge.program_stream_data();
                }
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("🔑 Token Scope"))
                    .clicked()
                {
                    bridge.program_push_token_payload();
                }
            });

            ui.add_space(8.0);

            let mut allow_prog = conn.permissions.allow_program_to_control_node;
            if ui_kit::labeled_toggle_row(
                ui,
                "Allow Program to Control Node",
                &mut allow_prog,
                "Allow external client to execute workflows and tasks on this node",
            ) {
                let tid = conn.tunnel_id.clone();
                let _ = bridge.hub.update_connection(&tid, |c| {
                    c.permissions.allow_program_to_control_node = allow_prog;
                });
            }

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Control Priority:")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                if ui
                    .small_button(conn.permissions.control_priority.label())
                    .clicked()
                {
                    bridge.cycle_control_priority();
                }
            });

            let mut exec_rw = conn.permissions.executive_read_write;
            if ui_kit::labeled_toggle_row(
                ui,
                "Executive Read/Write",
                &mut exec_rw,
                "Grant shared KV read/write access on the Program end",
            ) {
                let tid = conn.tunnel_id.clone();
                let _ = bridge.hub.update_connection(&tid, |c| {
                    c.permissions.executive_read_write = exec_rw;
                });
            }

            ui.add_space(6.0);
            ui.separator();
            ui.label(
                RichText::new("Live Program State")
                    .size(10.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            let mem_str = if conn.program_mem_gb > 0.0 && conn.program_mem_gb < 1.0 {
                format!("{:.0} MiB", conn.program_mem_gb * 1024.0)
            } else {
                format!("{:.2} GiB", conn.program_mem_gb)
            };
            ui.label(
                RichText::new(format!(
                    "Running: {} • CPU: {:.1}% • App Mem: {}",
                    conn.live_program_command, conn.program_cpu_pct, mem_str
                ))
                .size(10.5)
                .color(TEXT_MUTED),
            );

            ui.add_space(6.0);
            Frame::new()
                .fill(BG_INPUT)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            ACCENT_PROGRAM_PURPLE,
                            RichText::new(">>>").monospace().size(11.0),
                        );
                        let input_w = (ui.available_width() - 48.0).max(80.0);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut bridge.program_repl_input)
                                .font(FontId::monospace(11.0))
                                .frame(Frame::NONE)
                                .desired_width(input_w),
                        );
                        if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Send").clicked()
                        {
                            let expr = bridge.program_repl_input.clone();
                            bridge.submit_program_repl();
                            actions.push(TunnelUiAction::ProgramRepl(expr));
                        }
                    });
                });
        });
}

fn render_center_routing_hub(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    conn: &TunnelConnectionInfo,
    width: f32,
) {
    ui.label(
        RichText::new("←  TUNNEL BRIDGE & ROUTING HUB  →")
            .size(11.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
    ui.label(
        RichText::new(format!("({})", conn.bridge_id))
            .size(10.0)
            .monospace()
            .color(TEXT_MUTED),
    );
    ui.add_space(6.0);

    let canvas_h = 172.0;
    let (rect, _resp) =
        ui.allocate_exact_size(Vec2::new(width.max(170.0), canvas_h), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 8.0, Color32::from_rgb(13, 18, 27));
    painter.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let t = bridge.started_at.elapsed().as_secs_f32();
    let left_x = rect.left() + 8.0;
    let right_x = rect.right() - 8.0;
    let mid_y = rect.center().y;

    // Upper conduit: Program -> Node
    let upper_y = mid_y - 24.0;
    painter.line_segment(
        [
            Pos2::new(left_x, upper_y - 14.0),
            Pos2::new(right_x, upper_y),
        ],
        Stroke::new(2.5, ACCENT_PROGRAM_PURPLE),
    );
    painter.line_segment(
        [Pos2::new(left_x, upper_y), Pos2::new(right_x, upper_y)],
        Stroke::new(3.5, Color32::from_rgb(102, 162, 240)),
    );

    // Lower conduit: Node -> Program
    let lower_y = mid_y + 24.0;
    painter.line_segment(
        [Pos2::new(right_x, lower_y), Pos2::new(left_x, lower_y)],
        Stroke::new(3.5, ACCENT_NODE_CYAN),
    );
    painter.line_segment(
        [
            Pos2::new(right_x, lower_y + 14.0),
            Pos2::new(left_x, lower_y),
        ],
        Stroke::new(2.0, Color32::from_rgb(90, 180, 220)),
    );

    // Animated flowing packets only while link is active
    if matches!(conn.state, LinkState::Active | LinkState::Linked) {
        for i in 0..4 {
            let phase_fwd = ((t * 0.55) + i as f32 * 0.25).fract();
            let px_fwd = egui::lerp(left_x..=right_x, phase_fwd);
            painter.circle_filled(Pos2::new(px_fwd, upper_y), 4.0, ACCENT_PROGRAM_PURPLE);

            let phase_rev = ((t * 0.55) + i as f32 * 0.25 + 0.12).fract();
            let px_rev = egui::lerp(right_x..=left_x, phase_rev);
            painter.circle_filled(Pos2::new(px_rev, lower_y), 4.0, ACCENT_NODE_CYAN);
        }
    }

    // Center telemetry pill inside conduit
    let badge_w = (width - 24.0).clamp(120.0, 154.0);
    let badge_rect = Rect::from_center_size(rect.center(), Vec2::new(badge_w, 24.0));
    painter.rect_filled(badge_rect, 5.0, BG_PANEL);
    painter.rect_stroke(
        badge_rect,
        5.0,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    painter.text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        format!(
            "Epoch #{} • {:.1} MB/s",
            conn.key_epoch, conn.throughput_mb_s
        ),
        FontId::monospace(10.0),
        TEXT_PRIMARY,
    );
    painter.text(
        Pos2::new(rect.center().x, rect.top() + 12.0),
        egui::Align2::CENTER_CENTER,
        format!(
            "↑ Sent: {} ({} pkts)",
            format_bytes(conn.bytes_sent),
            conn.packets_sent
        ),
        FontId::monospace(10.0),
        ACCENT_PROGRAM_PURPLE,
    );
    painter.text(
        Pos2::new(rect.center().x, rect.bottom() - 12.0),
        egui::Align2::CENTER_CENTER,
        format!(
            "↓ Recv: {} ({} pkts)",
            format_bytes(conn.bytes_received),
            conn.packets_received
        ),
        FontId::monospace(10.0),
        ACCENT_NODE_CYAN,
    );

    ui.add_space(8.0);

    let (kv_gen, kv_map) = bridge.hub.shared_kv().snapshot();
    ui.vertical(|ui| {
        ui.label(
            RichText::new("⇄ Bi-directional Controls Linked")
                .size(10.5)
                .color(ACCENT_NODE_CYAN),
        );
        ui.label(
            RichText::new(format!("Multiplexed: {}", conn.protocol.label()))
                .size(10.5)
                .color(TEXT_MUTED),
        );
        ui.label(
            RichText::new(format!(
                "Shared Memory KV (gen #{}, {} keys)",
                kv_gen,
                kv_map.len()
            ))
            .size(10.5)
            .color(TEXT_MUTED),
        );
        ui.label(
            RichText::new(format!(
                "Duplex Handshake: {}",
                conn.state.label().to_uppercase()
            ))
            .size(10.5)
            .color(match conn.state {
                LinkState::Active | LinkState::Linked => STATUS_GREEN,
                LinkState::Halted | LinkState::CircuitTripped => STATUS_RED,
                LinkState::Standby => STATUS_AMBER,
            }),
        );
    });

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("⇄ Force Sync").clicked() {
            bridge.force_sync_state();
        }
        if ui.small_button("⚡ Flush").clicked() {
            bridge.flush_buffer();
        }
        if ui.small_button("🔒 Re-key").clicked() {
            bridge.rekey_tunnel();
        }
    });
}

fn render_node_end_card(
    ui: &mut Ui,
    bridge: &mut TunnelUiBridge,
    conn: &TunnelConnectionInfo,
    actions: &mut Vec<TunnelUiAction>,
) {
    Frame::new()
        .fill(BG_CARD_DARK)
        .stroke(Stroke::new(1.5, ACCENT_NODE_CYAN))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            Frame::new()
                .fill(ACCENT_NODE_DIM)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("▣ NODE END (Zigma Core Node)")
                            .size(11.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                });

            ui.add_space(6.0);
            ui.label(
                RichText::new(format!("Zigma Node: {}", conn.node_id))
                    .size(12.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );

            ui.horizontal_wrapped(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("Endpoint").size(10.0).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(&conn.node_ip)
                            .size(11.0)
                            .monospace()
                            .color(TEXT_PRIMARY),
                    );
                });
                ui.add_space(14.0);
                ui.vertical(|ui| {
                    ui.label(RichText::new("Runtime").size(10.0).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(&conn.node_runtime)
                            .size(11.0)
                            .color(TEXT_PRIMARY),
                    );
                });
            });

            ui.add_space(8.0);
            ui.separator();
            ui.label(
                RichText::new("NODE END CONTROLS (Node -> Client)")
                    .size(10.5)
                    .strong()
                    .color(ACCENT_NODE_CYAN),
            );
            ui.add_space(4.0);

            let btn_w = ((ui.available_width() - 8.0) * 0.5).max(95.0);
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("⏮ Mutate Client"))
                    .clicked()
                {
                    bridge.node_control_program_state();
                }
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("⇄ Inject Event"))
                    .clicked()
                {
                    bridge.node_inject_event_to_client();
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 25.0], egui::Button::new("❐ Client Callback"))
                    .clicked()
                {
                    bridge.node_trigger_client_callback();
                }
                if ui
                    .add_sized(
                        [btn_w, 25.0],
                        egui::Button::new(RichText::new("● Halt Client").color(STATUS_RED)),
                    )
                    .clicked()
                {
                    bridge.node_halt_program_client();
                    actions.push(TunnelUiAction::HaltExecution);
                }
            });

            ui.add_space(8.0);

            let mut allow_node_mutate = conn.permissions.allow_node_to_mutate_client;
            if ui_kit::labeled_toggle_row(
                ui,
                "Allow Node to Mutate Client State",
                &mut allow_node_mutate,
                "Allow Zigma Node to push state mutations, events, and callbacks to the client",
            ) {
                let tid = conn.tunnel_id.clone();
                let _ = bridge.hub.update_connection(&tid, |c| {
                    c.permissions.allow_node_to_mutate_client = allow_node_mutate;
                });
            }

            let mut auto_cb = conn.permissions.auto_callback_on_event;
            if ui_kit::labeled_toggle_row(
                ui,
                "Auto-callback on Event",
                &mut auto_cb,
                "Automatically notify the linked program when node workflows start or checkpoint",
            ) {
                let tid = conn.tunnel_id.clone();
                let _ = bridge.hub.update_connection(&tid, |c| {
                    c.permissions.auto_callback_on_event = auto_cb;
                });
            }

            ui.add_space(8.0);
            ui.separator();
            ui.label(
                RichText::new("Live Node State")
                    .size(10.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(format!(
                    "{} • {} • VRAM: {:.1} / {:.0} GB",
                    conn.live_node_task,
                    conn.node_active_gpus,
                    conn.node_vram_used_gb,
                    conn.node_vram_total_gb
                ))
                .size(10.5)
                .color(TEXT_MUTED),
            );

            ui.add_space(6.0);
            Frame::new()
                .fill(BG_INPUT)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            ACCENT_NODE_CYAN,
                            RichText::new("node-cli>").size(10.5).monospace(),
                        );
                        let input_w = (ui.available_width() - 44.0).max(80.0);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut bridge.node_cli_input)
                                .font(FontId::monospace(10.5))
                                .frame(Frame::NONE)
                                .desired_width(input_w),
                        );
                        if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Run").clicked()
                        {
                            let cmd = bridge.node_cli_input.clone();
                            bridge.submit_node_cli();
                            actions.push(TunnelUiAction::NodeCli(cmd));
                        }
                    });
                });
        });
}

fn render_bidirectional_logs_panel(ui: &mut Ui, bridge: &TunnelUiBridge) {
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("BI-DIRECTIONAL EVENT LOGS & TELEMETRY")
                    .size(12.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.separator();
            ui.add_space(4.0);

            let avail_w = ui.available_width();
            let stacked = avail_w < 640.0;
            let pane_w = if stacked {
                (avail_w - 22.0).max(200.0)
            } else {
                ((avail_w - 10.0) * 0.5 - 22.0).max(200.0)
            };

            let render_prog_pane = |ui: &mut Ui| {
                Frame::new()
                    .fill(BG_CARD_DARK)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(pane_w);
                        ui.label(
                            RichText::new("PROGRAM END OUTFLOW (Client -> Node)")
                                .size(11.0)
                                .strong()
                                .color(ACCENT_PROGRAM_PURPLE),
                        );
                        ui.add_space(4.0);
                        ScrollArea::vertical()
                            .id_salt("program_outflow_scroll")
                            .max_height(150.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                let logs = bridge.program_logs();
                                if logs.is_empty() {
                                    ui.label(
                                        RichText::new("No client outflow events yet.")
                                            .size(10.5)
                                            .color(TEXT_MUTED),
                                    );
                                }
                                for entry in logs {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(format!("[{}]", entry.timestamp))
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.label(
                                            RichText::new(format!("[{}]", entry.direction_badge))
                                                .monospace()
                                                .size(10.5)
                                                .color(ACCENT_PROGRAM_PURPLE),
                                        );
                                        ui.label(
                                            RichText::new(&entry.message)
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_PRIMARY),
                                        );
                                    });
                                }
                            });
                    });
            };

            let render_node_pane = |ui: &mut Ui| {
                Frame::new()
                    .fill(BG_CARD_DARK)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(pane_w);
                        ui.label(
                            RichText::new("NODE END OUTFLOW (Node -> Client)")
                                .size(11.0)
                                .strong()
                                .color(ACCENT_NODE_CYAN),
                        );
                        ui.add_space(4.0);
                        ScrollArea::vertical()
                            .id_salt("node_outflow_scroll")
                            .max_height(150.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                let logs = bridge.node_logs();
                                if logs.is_empty() {
                                    ui.label(
                                        RichText::new("No node outflow events yet.")
                                            .size(10.5)
                                            .color(TEXT_MUTED),
                                    );
                                }
                                for entry in logs {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(format!("[{}]", entry.timestamp))
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.label(
                                            RichText::new(format!("[{}]", entry.direction_badge))
                                                .monospace()
                                                .size(10.5)
                                                .color(ACCENT_NODE_CYAN),
                                        );
                                        ui.label(
                                            RichText::new(&entry.message)
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_PRIMARY),
                                        );
                                    });
                                }
                            });
                    });
            };

            if stacked {
                render_prog_pane(ui);
                ui.add_space(8.0);
                render_node_pane(ui);
            } else {
                ui.horizontal_top(|ui| {
                    render_prog_pane(ui);
                    ui.add_space(8.0);
                    render_node_pane(ui);
                });
            }
        });
}

fn render_new_link_modal(
    ctx: &egui::Context,
    bridge: &mut TunnelUiBridge,
    persist_needed: &mut bool,
) {
    egui::Window::new("Link External Program or Peer Node")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            ui.set_min_width(360.0);
            ui.label("Create a new bi-directional tunnel endpoint:");
            ui.add_space(6.0);

            ui.label("Tunnel Identifier:");
            ui.text_edit_singleline(&mut bridge.new_link_id_draft);
            ui.add_space(4.0);

            ui.label("External Program / Peer Label:");
            ui.text_edit_singleline(&mut bridge.new_link_program_draft);
            ui.add_space(4.0);

            ui.label("Bind / Target Address:");
            ui.text_edit_singleline(&mut bridge.new_link_address_draft);
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                if ui.button("Establish Duplex Link").clicked()
                    && bridge.create_new_tunnel_from_draft()
                {
                    *persist_needed = true;
                }
                if ui.button("Cancel").clicked() {
                    bridge.show_new_link_modal = false;
                }
            });
        });
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MB {
        format!("{:.1} KB", b / KB)
    } else if b < GB {
        format!("{:.2} MB", b / MB)
    } else {
        format!("{:.2} GB", b / GB)
    }
}
