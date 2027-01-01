use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{ClusterNodeEntry, UiState, View};
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, RichText, TextEdit};

fn rpc_auth_is_configured() -> bool {
    crate::rpc_token::is_configured()
}

fn draw_rpc_auth_pill(ui: &mut egui::Ui, configured: bool) {
    if configured {
        ui_kit::status_pill(ui, "🔒 RPC AUTH: CONFIGURED", CardTone::EmeraldSecure).on_hover_text(
            "RPC bearer token is configured (value hidden). Manage via ZIGMA_RPC_TOKEN.",
        );
    } else {
        ui_kit::status_pill(ui, "⚠ RPC AUTH: UNSET", CardTone::AmberWarn).on_hover_text(
            "Set ZIGMA_RPC_TOKEN before binding workers to non-loopback interfaces.",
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

            let online_count = state
                .cluster_nodes
                .iter()
                .filter(|n| n.online == Some(true))
                .count();
            let total_nodes = state.cluster_nodes.len();

            ui_kit::surface_header(
                ui,
                "CLUSTER TOPOLOGY & HETEROGENEOUS FLEET",
                "Compute Nodes & Worker Directory",
                "Manage Linux CUDA workers, Android Tensor nodes, and local Apple Silicon Metal compute.",
                CardTone::CyanNode,
                |ui| {
                    if ui
                        .button(
                            RichText::new("🔄 Probe All Nodes")
                                .strong()
                                .color(palette::CYAN),
                        )
                        .on_hover_text("Ping every configured remote worker over gRPC")
                        .clicked()
                    {
                        bridge.send(BridgeCommand::ProbeHardware);
                        for node in state.cluster_nodes.iter_mut() {
                            node.probing = true;
                            node.status_detail = "Probing…".into();
                            bridge.send(BridgeCommand::ProbeClusterNode {
                                endpoint: node.endpoint.clone(),
                            });
                        }
                    }
                    if ui
                        .button("🔗 Open Tunnel Linker")
                        .on_hover_text("Open Bi-Directional Node Tunnel & Program Linker")
                        .clicked()
                    {
                        state.view = View::TunnelLinker;
                    }
                    ui_kit::status_pill(
                        ui,
                        &format!("NODES: {online_count}/{total_nodes} ONLINE"),
                        if online_count > 0 {
                            CardTone::EmeraldSecure
                        } else {
                            CardTone::Neutral
                        },
                    );
                    draw_rpc_auth_pill(ui, rpc_auth_configured);
                },
            );

            // --- LOCAL COORDINATOR CARD ---
            ui_kit::section_card(
                ui,
                "Local Coordinator Host (Primary Control End)",
                CardTone::VioletProgram,
                |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui_kit::metric_tile(
                            ui,
                            "Local Compute Adapter",
                            &state.hardware,
                            palette::TEXT_PRIMARY,
                            240.0,
                        );
                        ui_kit::metric_tile(
                            ui,
                            "Active Remote Worker",
                            if state.worker_endpoint.trim().is_empty() {
                                "(none — local execution)"
                            } else {
                                state.worker_endpoint.trim()
                            },
                            palette::CYAN,
                            220.0,
                        );
                        ui_kit::metric_tile(
                            ui,
                            "Worker Session Status",
                            &state.worker_status,
                            palette::VIOLET,
                            180.0,
                        );
                    });
                },
            );

            ui.add_space(10.0);

            // --- REMOTE NODES ROSTER ---
            let mut probe_endpoint: Option<String> = None;
            let mut activate_endpoint: Option<String> = None;
            let mut remove_idx: Option<usize> = None;

            ui_kit::section_card(
                ui,
                "Configured Remote Compute Nodes",
                CardTone::CyanNode,
                |ui| {
                    if state.cluster_nodes.is_empty() {
                        ui_kit::console_well(ui, None, |ui| {
                            ui.label(
                                RichText::new(
                                    "No remote compute nodes configured yet. Use a preset or add an endpoint below.",
                                )
                                .color(palette::TEXT_MUTED),
                            );
                        });
                    }

                    egui::ScrollArea::vertical()
                        .id_salt("nodes_roster_scroll")
                        .auto_shrink([false, true])
                        .max_height(350.0)
                        .show(ui, |ui| {
                            for (idx, node) in state.cluster_nodes.iter_mut().enumerate() {
                                let is_active = node
                                    .endpoint
                                    .trim()
                                    .eq_ignore_ascii_case(state.worker_endpoint.trim());

                                let (pill_label, pill_tone) = if node.probing {
                                    ("PROBING…", CardTone::AmberWarn)
                                } else {
                                    match node.online {
                                        Some(true) => ("ONLINE", CardTone::EmeraldSecure),
                                        Some(false) => ("OFFLINE", CardTone::CoralDanger),
                                        None => ("STANDBY", CardTone::Neutral),
                                    }
                                };

                                let card_tone = if is_active {
                                    CardTone::CyanNode
                                } else {
                                    CardTone::Neutral
                                };

                                ui_kit::section_card(ui, "", card_tone, |ui| {
                                    ui.horizontal(|ui| {
                                        ui_kit::status_pill(ui, pill_label, pill_tone);
                                        ui.label(
                                            RichText::new(&node.label)
                                                .size(14.0)
                                                .strong()
                                                .color(palette::TEXT_PRIMARY),
                                        );
                                        ui.label(
                                            RichText::new(format!("· {}", node.role))
                                                .small()
                                                .color(palette::TEXT_SECONDARY),
                                        );
                                        if is_active {
                                            ui_kit::status_pill(
                                                ui,
                                                "★ PRIMARY WORKER",
                                                CardTone::CyanNode,
                                            );
                                        }

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .small_button(
                                                        RichText::new("🗑 Remove")
                                                            .color(palette::CORAL),
                                                    )
                                                    .clicked()
                                                {
                                                    remove_idx = Some(idx);
                                                }
                                                if ui.small_button("🔍 Probe").clicked() {
                                                    node.probing = true;
                                                    node.status_detail = "Probing…".into();
                                                    probe_endpoint = Some(node.endpoint.clone());
                                                }
                                                if !is_active
                                                    && ui
                                                        .small_button(
                                                            RichText::new("⚡ Set Active")
                                                                .color(palette::CYAN),
                                                        )
                                                        .clicked()
                                                {
                                                    activate_endpoint =
                                                        Some(node.endpoint.clone());
                                                }
                                            },
                                        );
                                    });

                                    ui.add_space(4.0);
                                    ui_kit::console_well(ui, None, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Endpoint: {}",
                                                    node.endpoint
                                                ))
                                                .monospace()
                                                .small()
                                                .color(palette::CYAN),
                                            );
                                            if !node.node_id.is_empty() {
                                                ui.separator();
                                                ui.label(
                                                    RichText::new(format!("ID: {}", node.node_id))
                                                        .monospace()
                                                        .small(),
                                                );
                                            }
                                            if !node.backend.is_empty() {
                                                ui.separator();
                                                ui.label(
                                                    RichText::new(format!(
                                                        "Runtime: {}",
                                                        node.backend
                                                    ))
                                                    .monospace()
                                                    .small()
                                                    .color(palette::VIOLET),
                                                );
                                            }
                                            if let Some(rtt) = node.rtt_ms {
                                                ui.separator();
                                                ui.label(
                                                    RichText::new(format!("Ping: {rtt:.1} ms"))
                                                        .monospace()
                                                        .small()
                                                        .color(palette::EMERALD),
                                                );
                                            }
                                            if node.online == Some(true) {
                                                ui.separator();
                                                let sess = if node.session_active {
                                                    format!("Active (step {})", node.step)
                                                } else {
                                                    "Idle / Ready".into()
                                                };
                                                ui.label(
                                                    RichText::new(format!("Session: {sess}"))
                                                        .monospace()
                                                        .small(),
                                                );
                                                if node.vram_bytes > 0 {
                                                    ui.separator();
                                                    let gib = 1024.0 * 1024.0 * 1024.0;
                                                    let bf16 = if node.supports_native_bf16 {
                                                        " bf16"
                                                    } else {
                                                        ""
                                                    };
                                                    let arch = if node.gpu_arch.is_empty() {
                                                        String::new()
                                                    } else {
                                                        format!(" {}", node.gpu_arch)
                                                    };
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "VRAM: {:.1}/{:.1} GiB{arch}{bf16}",
                                                            node.vram_used_bytes as f64 / gib,
                                                            node.vram_bytes as f64 / gib,
                                                        ))
                                                        .monospace()
                                                        .small()
                                                        .color(palette::CYAN),
                                                    );
                                                }
                                            }
                                        });
                                        if !node.status_detail.is_empty()
                                            && node.online != Some(true)
                                        {
                                            ui.label(
                                                RichText::new(&node.status_detail)
                                                    .small()
                                                    .color(if node.online == Some(false) {
                                                        palette::CORAL
                                                    } else {
                                                        palette::TEXT_MUTED
                                                    }),
                                            );
                                        }
                                    });
                                });
                                ui.add_space(6.0);
                            }
                        });
                },
            );

            if let Some(endpoint) = probe_endpoint {
                bridge.send(BridgeCommand::ProbeClusterNode { endpoint });
            }
            if let Some(ep) = activate_endpoint {
                state.worker_endpoint = ep.clone();
                state.training.worker = ep.clone();
                state.worker_status = "Probing…".into();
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

            ui.add_space(10.0);

            // --- TWO-COLUMN BOTTOM ROW: HOST WORKER DAEMON + ADD NODE ---
            ui.columns(2, |cols| {
                ui_kit::section_card(
                    &mut cols[0],
                    "Host Local Compute Worker Daemon",
                    CardTone::Neutral,
                    |ui| {
                        ui.label(
                            RichText::new(
                                "Expose this machine's GPU/Metal engine to a remote Zigma coordinator (Distributed Training gRPC; run zigma-node for Duplex Tunnel).",
                            )
                            .small()
                            .color(palette::TEXT_SECONDARY),
                        );
                        if !is_loopback_listen_addr(&state.worker_host_listen) {
                            if rpc_auth_configured {
                                ui.label(
                                    RichText::new(
                                        "✓ Non-loopback bind protected by ZIGMA_RPC_TOKEN bearer verification.",
                                    )
                                    .small()
                                    .color(palette::EMERALD),
                                );
                            } else {
                                ui.label(
                                    RichText::new(
                                        "⚠ Configure ZIGMA_RPC_TOKEN before binding a non-loopback address.",
                                    )
                                    .small()
                                    .color(palette::AMBER),
                                );
                            }
                        }
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Bind Address:");
                            ui.add(
                                TextEdit::singleline(&mut state.worker_host_listen)
                                    .desired_width(175.0),
                            );
                            let running = state.worker_host_status.starts_with("Starting")
                                || state
                                    .worker_host_status
                                    .starts_with("Worker service is running");
                            if running {
                                if ui
                                    .button(
                                        RichText::new("⏹ Stop Worker").color(palette::CORAL),
                                    )
                                    .clicked()
                                {
                                    bridge.send(BridgeCommand::StopWorkerHost);
                                }
                            } else if ui
                                .button(
                                    RichText::new("▶ Start Worker").color(palette::EMERALD),
                                )
                                .clicked()
                            {
                                bridge.send(BridgeCommand::StartWorkerHost {
                                    listen: state.worker_host_listen.clone(),
                                });
                            }
                        });
                        ui.label(
                            RichText::new(&state.worker_host_status)
                                .monospace()
                                .small()
                                .color(palette::TEXT_MUTED),
                        );
                    },
                );

                ui_kit::section_card(
                    &mut cols[1],
                    "Register New Remote Compute Node",
                    CardTone::Neutral,
                    |ui| {
                        let presets = [
                            ("Arch CUDA", "http://10.77.0.2:50051", "Linux / CUDA Worker"),
                            (
                                "Pixel 10 Pro (USB)",
                                "http://127.0.0.1:50052",
                                "Android / Compute Worker",
                            ),
                        ];
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Quick Presets:")
                                    .small()
                                    .color(palette::TEXT_MUTED),
                            );
                            for (label, ep, role) in presets {
                                if state.cluster_nodes.iter().any(|n| n.endpoint == ep) {
                                    continue;
                                }
                                if ui.small_button(format!("+ {label}")).clicked() {
                                    let mut entry = ClusterNodeEntry::new(
                                        label.to_string(),
                                        ep.to_string(),
                                        role.to_string(),
                                    );
                                    entry.probing = true;
                                    entry.status_detail = "Probing…".into();
                                    state.cluster_nodes.push(entry);
                                    state.to_persisted().save();
                                    bridge.send(BridgeCommand::ProbeClusterNode {
                                        endpoint: ep.to_string(),
                                    });
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.new_node_label)
                                    .desired_width(135.0)
                                    .hint_text("Label (e.g. Pixel 8a)"),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.new_node_endpoint)
                                    .desired_width(180.0)
                                    .hint_text("http://10.77.0.50:50051"),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.new_node_role)
                                    .desired_width(140.0)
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
                                    let mut entry =
                                        ClusterNodeEntry::new(label, ep.clone(), role);
                                    entry.probing = true;
                                    entry.status_detail = "Probing…".into();
                                    state.cluster_nodes.push(entry);
                                    state.new_node_label.clear();
                                    state.new_node_endpoint.clear();
                                    state.to_persisted().save();
                                    bridge.send(BridgeCommand::ProbeClusterNode { endpoint: ep });
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "Tip: For USB Android nodes, run `adb forward tcp:50052 tcp:50051` and add `http://127.0.0.1:50052`. Over Wi-Fi LAN, use `http://<phone-LAN-IP>:50051`.",
                            )
                            .small()
                            .color(palette::TEXT_MUTED),
                        );
                    },
                );
            });
        });
}
