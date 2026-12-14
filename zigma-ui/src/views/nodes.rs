use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{ClusterNodeEntry, UiState};
use eframe::egui::{self, Color32, RichText, TextEdit};

fn rpc_auth_is_configured() -> bool {
    crate::rpc_token::is_configured()
        || std::env::var("ZIGMA_RPC_TOKEN")
            .ok()
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
}

fn draw_rpc_auth_badge(ui: &mut egui::Ui, configured: bool) {
    if configured {
        ui.label(
            RichText::new("🔒 RPC Auth: Configured")
                .small()
                .strong()
                .color(Color32::from_rgb(74, 222, 128)),
        )
        .on_hover_text(
            "RPC bearer token is configured (value hidden). Manage or rotate it via ZIGMA_RPC_TOKEN or Training Studio.",
        );
    } else {
        ui.label(
            RichText::new("⚠ RPC Auth: Not configured")
                .small()
                .strong()
                .color(Color32::from_rgb(251, 191, 36)),
        )
        .on_hover_text(
            "No RPC bearer token detected. Set ZIGMA_RPC_TOKEN or configure a token in Training Studio before binding to non-loopback interfaces.",
        );
    }
}

fn is_loopback_listen_addr(listen: &str) -> bool {
    let trimmed = listen.trim();
    if trimmed.is_empty() {
        return true;
    }
    if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        return sock.ip().is_loopback();
    }
    let lower = trimmed.to_ascii_lowercase();
    lower == "localhost"
        || lower.starts_with("localhost:")
        || lower.starts_with("127.0.0.1:")
        || lower.starts_with("[::1]:")
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    let rpc_auth_configured = rpc_auth_is_configured();

    egui::ScrollArea::vertical()
        .id_salt("nodes_main_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            fill_available_width(ui);

            ui.horizontal(|ui| {
                ui.heading("Compute Nodes & Cluster Topology");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button("🔄 Probe All Nodes")
                        .on_hover_text("Ping every configured remote worker over gRPC")
                        .clicked()
                    {
                        bridge.send(BridgeCommand::ProbeHardware);
                        for (index, node) in state.cluster_nodes.iter_mut().enumerate() {
                            node.probing = true;
                            node.status_detail = "Probing…".into();
                            bridge.send(BridgeCommand::ProbeClusterNode {
                                index,
                                endpoint: node.endpoint.clone(),
                            });
                        }
                    }
                });
            });
            ui.label(
                RichText::new(
                    "Manage Linux CUDA workers, Android Tensor nodes, and local Apple Silicon Metal compute. Select any online node as your active Training & Image Studio worker.",
                )
                .small()
                .color(Color32::from_gray(180)),
            );
            ui.add_space(6.0);

            // --- LOCAL COORDINATOR CARD ---
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(20, 26, 36))
                .show(ui, |ui| {
                    fill_available_width(ui);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("● LOCAL COORDINATOR")
                                .strong()
                                .color(Color32::from_rgb(74, 222, 128)),
                        );
                        ui.separator();
                        ui.label(RichText::new(&state.hardware).monospace().small());
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Active Remote Worker:").small().weak());
                        ui.label(
                            RichText::new(if state.worker_endpoint.trim().is_empty() {
                                "(none — local only)"
                            } else {
                                state.worker_endpoint.trim()
                            })
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(125, 211, 252)),
                        );
                        ui.separator();
                        draw_rpc_auth_badge(ui, rpc_auth_configured);
                    });
                });

            ui.add_space(8.0);

            // --- REMOTE NODES ROSTER ---
            let mut probe_idx: Option<(usize, String)> = None;
            let mut activate_endpoint: Option<String> = None;
            let mut remove_idx: Option<usize> = None;

            egui::ScrollArea::vertical()
                .id_salt("nodes_roster_scroll")
                .auto_shrink([false, true])
                .max_height(340.0)
                .show(ui, |ui| {
                    if state.cluster_nodes.is_empty() {
                        ui.label(
                            RichText::new("No remote nodes configured yet. Add one below.").weak(),
                        );
                    }
                    for (idx, node) in state.cluster_nodes.iter_mut().enumerate() {
                        let is_active = node
                            .endpoint
                            .trim()
                            .eq_ignore_ascii_case(state.worker_endpoint.trim());

                        let (badge_text, badge_color) = if node.probing {
                            ("◌ PROBING…", Color32::from_rgb(251, 191, 36))
                        } else {
                            match node.online {
                                Some(true) => ("● ONLINE", Color32::from_rgb(74, 222, 128)),
                                Some(false) => ("● OFFLINE", Color32::from_rgb(248, 113, 113)),
                                None => ("○ UNCHECKED", Color32::from_gray(165)),
                            }
                        };

                        egui::Frame::group(ui.style())
                            .fill(if is_active {
                                Color32::from_rgb(22, 34, 48)
                            } else {
                                Color32::from_rgb(22, 24, 30)
                            })
                            .show(ui, |ui| {
                                fill_available_width(ui);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(badge_text).strong().color(badge_color),
                                    );
                                    ui.label(RichText::new(&node.label).strong());
                                    ui.label(
                                        RichText::new(format!("({})", node.role))
                                            .small()
                                            .color(Color32::from_gray(175)),
                                    );
                                    if is_active {
                                        ui.label(
                                            RichText::new("★ ACTIVE WORKER")
                                                .small()
                                                .strong()
                                                .color(Color32::from_rgb(125, 211, 252)),
                                        );
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button("🗑 Remove")
                                                .on_hover_text(
                                                    "Remove this node from your saved roster",
                                                )
                                                .clicked()
                                            {
                                                remove_idx = Some(idx);
                                            }
                                            if ui
                                                .small_button("🔍 Probe")
                                                .on_hover_text("Ping this node over gRPC")
                                                .clicked()
                                            {
                                                node.probing = true;
                                                node.status_detail = "Probing…".into();
                                                probe_idx = Some((idx, node.endpoint.clone()));
                                            }
                                            if !is_active
                                                && ui
                                                    .small_button("⚡ Use as Active Worker")
                                                    .on_hover_text(
                                                        "Set this node as the active remote worker for Training & Image Studio",
                                                    )
                                                    .clicked()
                                            {
                                                activate_endpoint = Some(node.endpoint.clone());
                                            }
                                        },
                                    );
                                });

                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Endpoint:").small().weak());
                                    ui.label(RichText::new(&node.endpoint).monospace().small());
                                    if !node.node_id.is_empty() {
                                        ui.separator();
                                        ui.label(
                                            RichText::new(format!("Node ID: {}", node.node_id))
                                                .monospace()
                                                .small(),
                                        );
                                    }
                                    if !node.backend.is_empty() {
                                        ui.separator();
                                        ui.label(
                                            RichText::new(format!("Backend: {}", node.backend))
                                                .monospace()
                                                .small()
                                                .color(Color32::from_rgb(147, 197, 253)),
                                        );
                                    }
                                    if let Some(rtt) = node.rtt_ms {
                                        ui.separator();
                                        ui.label(
                                            RichText::new(format!("{rtt:.1} ms"))
                                                .monospace()
                                                .small(),
                                        );
                                    }
                                    if node.online == Some(true) {
                                        ui.separator();
                                        let sess = if node.session_active {
                                            format!("busy (step {})", node.step)
                                        } else {
                                            "idle".into()
                                        };
                                        ui.label(RichText::new(format!("Session: {sess}")).small());
                                    }
                                });

                                if !node.status_detail.is_empty() && node.online != Some(true) {
                                    ui.label(
                                        RichText::new(&node.status_detail)
                                            .small()
                                            .color(if node.online == Some(false) {
                                                Color32::from_rgb(252, 165, 165)
                                            } else {
                                                Color32::from_gray(160)
                                            }),
                                    );
                                }
                            });
                        ui.add_space(4.0);
                    }
                });

            if let Some((index, endpoint)) = probe_idx {
                bridge.send(BridgeCommand::ProbeClusterNode { index, endpoint });
            }
            if let Some(ep) = activate_endpoint {
                state.worker_endpoint = ep.clone();
                state.training.worker = ep.clone();
                state.record_recent_worker_endpoint(&ep);
                state.to_persisted().save();
                bridge.send(BridgeCommand::ProbeNode(ep));
            }
            if let Some(idx) = remove_idx {
                if idx < state.cluster_nodes.len() {
                    state.cluster_nodes.remove(idx);
                    state.to_persisted().save();
                }
            }

            ui.add_space(6.0);

            egui::Frame::group(ui.style()).show(ui, |ui| {
                fill_available_width(ui);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Make this Mac or Linux desktop a compute worker").strong(),
                    );
                    ui.separator();
                    draw_rpc_auth_badge(ui, rpc_auth_configured);
                });
                ui.label(
                    RichText::new(
                        "A coordinator on another machine can connect here. Set the same ZIGMA_RPC_TOKEN on both machines before binding to the network.",
                    )
                    .small()
                    .weak(),
                );
                if !is_loopback_listen_addr(&state.worker_host_listen) {
                    if rpc_auth_configured {
                        ui.label(
                            RichText::new(
                                "ℹ Non-loopback bind address configured — incoming RPC requests require bearer authentication.",
                            )
                            .small()
                            .color(Color32::from_rgb(125, 211, 252)),
                        );
                    } else {
                        ui.label(
                            RichText::new(
                                "⚠ Non-loopback bind address requires RPC Auth: configure ZIGMA_RPC_TOKEN before exposing this worker on the network.",
                            )
                            .small()
                            .color(Color32::from_rgb(251, 191, 36)),
                        );
                    }
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Listen:");
                    ui.add(
                        TextEdit::singleline(&mut state.worker_host_listen).desired_width(180.0),
                    );
                    if state.worker_host_status.starts_with("Starting")
                        || state.worker_host_status.starts_with("Worker service is running")
                    {
                        if ui.button("Stop worker service").clicked() {
                            bridge.send(BridgeCommand::StopWorkerHost);
                        }
                    } else if ui.button("Start worker service").clicked() {
                        bridge.send(BridgeCommand::StartWorkerHost {
                            listen: state.worker_host_listen.clone(),
                        });
                    }
                    ui.label(RichText::new(&state.worker_host_status).small());
                });
            });

            ui.add_space(6.0);

            // --- ADD NODE BAR ---
            egui::Frame::group(ui.style()).show(ui, |ui| {
                fill_available_width(ui);
                ui.label(RichText::new("Add Remote Compute Node").strong());
                let presets = [
                    ("Arch CUDA", "http://10.77.0.2:50051", "Linux / CUDA Worker"),
                    (
                        "Pixel 10 Pro (USB)",
                        "http://127.0.0.1:50052",
                        "Android / Compute Worker",
                    ),
                ];
                ui.horizontal_wrapped(|ui| {
                    for (label, ep, role) in presets {
                        if state.cluster_nodes.iter().any(|n| n.endpoint == ep) {
                            continue;
                        }
                        if ui
                            .button(format!(
                                "+ {label} ({})",
                                ep.trim_start_matches("http://")
                            ))
                            .clicked()
                        {
                            let mut entry = ClusterNodeEntry::new(
                                label.to_string(),
                                ep.to_string(),
                                role.to_string(),
                            );
                            entry.probing = true;
                            entry.status_detail = "Probing…".into();
                            let new_idx = state.cluster_nodes.len();
                            state.cluster_nodes.push(entry);
                            state.to_persisted().save();
                            bridge.send(BridgeCommand::ProbeClusterNode {
                                index: new_idx,
                                endpoint: ep.to_string(),
                            });
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Label:");
                    ui.add(
                        TextEdit::singleline(&mut state.new_node_label)
                            .desired_width(170.0)
                            .hint_text("e.g. Pixel 8a (LAN)"),
                    );
                    ui.label("Endpoint:");
                    ui.add(
                        TextEdit::singleline(&mut state.new_node_endpoint)
                            .desired_width(210.0)
                            .hint_text("http://10.77.0.50:50051"),
                    );
                    ui.label("Role:");
                    ui.add(
                        TextEdit::singleline(&mut state.new_node_role)
                            .desired_width(210.0)
                            .hint_text("Android / CUDA Worker"),
                    );
                    if ui.button("➕ Add & Probe").clicked() {
                        let ep = state.new_node_endpoint.trim().to_string();
                        if !ep.is_empty() {
                            let label = if state.new_node_label.trim().is_empty() {
                                ep.clone()
                            } else {
                                state.new_node_label.trim().to_string()
                            };
                            let role = if state.new_node_role.trim().is_empty() {
                                "Compute Worker".to_string()
                            } else {
                                state.new_node_role.trim().to_string()
                            };
                            let mut entry = ClusterNodeEntry::new(label, ep.clone(), role);
                            entry.probing = true;
                            entry.status_detail = "Probing…".into();
                            let new_idx = state.cluster_nodes.len();
                            state.cluster_nodes.push(entry);
                            state.new_node_label.clear();
                            state.new_node_endpoint.clear();
                            state.to_persisted().save();
                            bridge.send(BridgeCommand::ProbeClusterNode {
                                index: new_idx,
                                endpoint: ep,
                            });
                        }
                    }
                });
                ui.label(
                    RichText::new(
                        "Tip: For USB-connected Android nodes, run `adb forward tcp:50052 tcp:50051` and add `http://127.0.0.1:50052`. Over Wi-Fi LAN, use `http://<phone-LAN-IP>:50051`.",
                    )
                    .small()
                    .color(Color32::from_gray(165)),
                );
            });
        });
}
