use super::drag_num;
use crate::bridge::{Bridge, BridgeCommand, ImageWorkflowLaunch};
use crate::state::{
    default_comfy_graph_edges, default_comfy_graph_nodes, GraphEdge, PortType, StudioNodeKind,
    UiState,
};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, TextEdit, Vec2};
use std::path::PathBuf;

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
) {
    // Top Studio Toolbar
    ui.horizontal_wrapped(|ui| {
        ui.heading("Zigma Node-Graph Image Studio");
        ui.separator();

        let can_queue = !state.image_studio.is_generating;
        let queue_btn = egui::Button::new(
            RichText::new(if state.image_studio.is_generating {
                "⏳ Executing Graph..."
            } else {
                "▶ Queue Prompt (Execute Graph)"
            })
            .strong()
            .color(Color32::BLACK),
        )
        .fill(if can_queue {
            Color32::from_rgb(90, 220, 140)
        } else {
            Color32::from_rgb(130, 140, 150)
        });

        if ui.add_enabled(can_queue, queue_btn).clicked() {
            queue_active_graph(state, bridge);
        }

        let cancel_btn = egui::Button::new(
            RichText::new("⏹ Cancel")
                .strong()
                .color(Color32::WHITE),
        )
        .fill(if state.image_studio.is_generating {
            Color32::from_rgb(195, 65, 65)
        } else {
            Color32::from_rgb(75, 55, 55)
        });
        if ui
            .add_enabled(state.image_studio.is_generating, cancel_btn)
            .clicked()
        {
            bridge.send(BridgeCommand::CancelImageWorkflow);
            state.image_studio.status_line = "Cancelling generation after current step...".into();
        }

        if ui.button("🎲 Random Seed").clicked() {
            let next_seed = (zigma_core::db::now_ms() as u64) ^ 0x5DEECE66D;
            state.image_studio.seed = (next_seed % 9_999_999_999).to_string();
        }

        if ui.button("🔍 Fit Graph").clicked() {
            state.image_studio.needs_auto_fit = true;
        }

        if ui.button("↺ Reset Layout").clicked() {
            if state.image_studio.workflow_mode == "t2i" {
                state.image_studio.nodes = default_comfy_graph_nodes();
                state.image_studio.edges = default_comfy_graph_edges();
            } else {
                state.image_studio.nodes = crate::state::default_comfy_video_graph_nodes(
                    state.image_studio.workflow_mode == "i2v",
                );
                state.image_studio.edges = crate::state::default_comfy_video_graph_edges();
            }
            state.image_studio.needs_auto_fit = true;
        }

        ui.separator();
        ui.label("Mode:");
        for (mode_id, mode_label) in [
            ("t2i", "🖼 T2I (Image)"),
            ("t2v", "🎬 T2V (Text-to-Video)"),
            ("i2v", "🎞 I2V (Image-to-Video)"),
        ] {
            let selected = state.image_studio.workflow_mode == mode_id;
            if ui.selectable_label(selected, mode_label).clicked() && !selected {
                state.image_studio.workflow_mode = mode_id.into();
                if mode_id == "t2i" {
                    state.image_studio.nodes = default_comfy_graph_nodes();
                    state.image_studio.edges = default_comfy_graph_edges();
                } else {
                    state.image_studio.nodes =
                        crate::state::default_comfy_video_graph_nodes(mode_id == "i2v");
                    state.image_studio.edges = crate::state::default_comfy_video_graph_edges();
                    if mode_id == "i2v"
                        && state.image_studio.i2v_source_image_path.trim().is_empty()
                    {
                        if let Some(ref latest) = state.image_studio.latest_output_path {
                            if latest.ends_with(".png") {
                                state.image_studio.i2v_source_image_path = latest.clone();
                            }
                        }
                    }
                }
                state.image_studio.needs_auto_fit = true;
            }
        }

        ui.separator();
        ui.label("Zoom:");
        if ui.small_button("-").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom - 0.08).clamp(0.50, 1.60);
        }
        ui.monospace(format!("{:.0}%", state.image_studio.canvas_zoom * 100.0));
        if ui.small_button("+").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom + 0.08).clamp(0.50, 1.60);
        }

        ui.separator();
        ui.label("Engine:");
        egui::ComboBox::from_id_salt("img-studio-engine-mode")
            .selected_text(match state.image_studio.diffusion_engine_mode.as_str() {
                "zigma-micro-dit" => "Option B: Zigma Micro-DiT (Native Patch Transformer)",
                _ => "Option A: Safetensors Diffusion (Candle / WGPU)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.diffusion_engine_mode,
                    "safetensors-candle".into(),
                    "Option A: Safetensors Diffusion (Candle / WGPU)",
                );
                ui.selectable_value(
                    &mut state.image_studio.diffusion_engine_mode,
                    "zigma-micro-dit".into(),
                    "Option B: Zigma Micro-DiT (Native Patch Transformer)",
                );
            });

        ui.separator();
        ui.label("Target:");
        egui::ComboBox::from_id_salt("img-studio-target")
            .selected_text(match state.image_studio.execution_target.as_str() {
                "local-m4" => "Apple M4 (Unified Metal)",
                "worker-gtx1070" => "Remote Worker (GTX 1070)",
                _ => "Auto-Fit Split (M4 + GTX 1070)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "split-auto-fit".into(),
                    "Auto-Fit Split (M4 + GTX 1070)",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "local-m4".into(),
                    "Apple M4 (Unified Metal)",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "worker-gtx1070".into(),
                    "Remote Worker (GTX 1070)",
                );
            });

        ui.checkbox(&mut state.image_studio.auto_fit_enabled, "Auto-Fit");
        ui.checkbox(
            &mut state.image_studio.use_llm_expander,
            "Zigma LLM Expander",
        );
    });

    // Live Progress & Status Bar
    let progress = if state.image_studio.total_steps > 0 {
        (state.image_studio.current_step as f32 / state.image_studio.total_steps as f32)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    ui.add(
        egui::ProgressBar::new(progress)
            .text(&state.image_studio.status_line)
            .animate(state.image_studio.is_generating),
    );
    if let Some(err) = state.last_error.clone() {
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(75, 25, 25))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("⚠ {err}"))
                            .color(Color32::from_rgb(255, 175, 175))
                            .strong(),
                    );
                    if ui.small_button("Dismiss").clicked() {
                        state.last_error = None;
                    }
                });
            });
    }
    ui.add_space(4.0);

    let avail = ui.available_size();
    let left_w = (avail.x * 0.61).max(480.0);
    let canvas_height = (avail.y - 265.0).max(280.0);

    ui.horizontal(|ui| {
        // LEFT PANE: Interactive Zoomable Node Graph Canvas + Inspector
        ui.vertical(|ui| {
            ui.set_width(left_w);
            draw_comfy_node_canvas(ui, state, canvas_height);

            ui.add_space(6.0);
            draw_node_inspector_and_prompt_dock(ui, state);
        });

        ui.separator();

        // RIGHT PANE: Live Viewport & SQLite History Strip
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            draw_live_viewport_and_gallery(ui, state, bridge, preview_texture, avail.y);
        });
    });
}

fn fit_graph_to_canvas(state: &mut UiState, canvas_w: f32, canvas_h: f32) {
    if state.image_studio.nodes.is_empty() {
        return;
    }
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for n in &state.image_studio.nodes {
        min_x = min_x.min(n.pos[0]);
        min_y = min_y.min(n.pos[1]);
        max_x = max_x.max(n.pos[0] + n.size[0]);
        max_y = max_y.max(n.pos[1] + n.size[1]);
    }
    let graph_w = (max_x - min_x).max(100.0);
    let graph_h = (max_y - min_y).max(100.0);
    let pad = 28.0;
    let zoom_x = (canvas_w - pad * 2.0) / graph_w;
    let zoom_y = (canvas_h - pad * 2.0) / graph_h;
    let zoom = zoom_x.min(zoom_y).clamp(0.50, 1.50);
    state.image_studio.canvas_zoom = zoom;
    let rendered_w = graph_w * zoom;
    let rendered_h = graph_h * zoom;
    state.image_studio.canvas_pan = [
        ((canvas_w - rendered_w) * 0.5) - min_x * zoom,
        ((canvas_h - rendered_h) * 0.5) - min_y * zoom,
    ];
}

fn port_color(pt: PortType) -> Color32 {
    match pt {
        PortType::Model => Color32::from_rgb(180, 140, 255), // Purple (MODEL)
        PortType::Clip => Color32::from_rgb(255, 215, 90),   // Yellow (CLIP)
        PortType::Vae => Color32::from_rgb(255, 110, 110),   // Coral Red (VAE)
        PortType::Conditioning => Color32::from_rgb(255, 165, 70), // Orange (CONDITIONING)
        PortType::Latent => Color32::from_rgb(255, 120, 210), // Pink (LATENT)
        PortType::Image => Color32::from_rgb(90, 195, 255),  // Cyan (IMAGE)
        PortType::PromptText => Color32::from_rgb(120, 235, 155), // Mint (STRING)
        PortType::MotionCtrl => Color32::from_rgb(255, 190, 110), // Amber (MOTION)
        PortType::VideoFrames => Color32::from_rgb(110, 225, 255), // Aqua (VIDEO)
    }
}

fn node_header_color(kind: StudioNodeKind) -> Color32 {
    match kind {
        StudioNodeKind::CheckpointLoader
        | StudioNodeKind::LoraPatcher
        | StudioNodeKind::MotionModuleLoader => Color32::from_rgb(65, 45, 95),
        StudioNodeKind::ZigmaLlmExpander => Color32::from_rgb(35, 85, 75),
        StudioNodeKind::ClipTextEncodePos => Color32::from_rgb(45, 75, 45),
        StudioNodeKind::ClipTextEncodeNeg => Color32::from_rgb(85, 42, 42),
        StudioNodeKind::EmptyLatentImage | StudioNodeKind::LoadI2vImage => {
            Color32::from_rgb(75, 45, 75)
        }
        StudioNodeKind::KSampler => Color32::from_rgb(40, 65, 105),
        StudioNodeKind::VaeDecode
        | StudioNodeKind::SavePreviewImage
        | StudioNodeKind::VideoCombineSave => Color32::from_rgb(45, 75, 90),
    }
}

fn draw_comfy_node_canvas(ui: &mut egui::Ui, state: &mut UiState, height: f32) {
    let (rect, canvas_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        Sense::click_and_drag(),
    );
    if state.image_studio.needs_auto_fit && rect.width() > 500.0 && rect.height() > 240.0 {
        fit_graph_to_canvas(state, rect.width(), rect.height());
        state.image_studio.needs_auto_fit = false;
    }
    let painter = ui.painter_at(rect);

    // Handle mouse-wheel / pinch zoom when hovering canvas
    if canvas_resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        let zoom_delta = ui.input(|i| i.zoom_delta());
        if (zoom_delta - 1.0).abs() > 0.001 {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * zoom_delta).clamp(0.50, 1.60);
        } else if scroll_y.abs() > 0.5 && ui.input(|i| i.modifiers.command || i.modifiers.ctrl) {
            let factor = 1.0 + (scroll_y * 0.0025);
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * factor).clamp(0.50, 1.60);
        } else if scroll_y.abs() > 0.5 {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            state.image_studio.canvas_pan[0] += scroll.x;
            state.image_studio.canvas_pan[1] += scroll.y;
        }
    }

    let zoom = if state.image_studio.canvas_zoom <= 0.1 {
        0.88
    } else {
        state.image_studio.canvas_zoom.clamp(0.50, 1.60)
    };
    state.image_studio.canvas_zoom = zoom;

    // 1. Dark Blueprint Background + Scaled Dot Grid
    painter.rect_filled(rect, 6.0, Color32::from_rgb(18, 20, 25));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 66)),
    );

    if canvas_resp.dragged_by(egui::PointerButton::Middle)
        || (canvas_resp.dragged_by(egui::PointerButton::Primary)
            && state.image_studio.dragging_link_from.is_none()
            && ui.input(|i| i.modifiers.command || i.modifiers.shift))
    {
        let delta = canvas_resp.drag_delta();
        state.image_studio.canvas_pan[0] += delta.x;
        state.image_studio.canvas_pan[1] += delta.y;
    }

    let grid_step = (24.0 * zoom).max(12.0);
    let pan = Vec2::new(
        state.image_studio.canvas_pan[0],
        state.image_studio.canvas_pan[1],
    );
    let start_x = rect.left() + pan.x.rem_euclid(grid_step);
    let start_y = rect.top() + pan.y.rem_euclid(grid_step);

    let mut gx = start_x;
    while gx < rect.right() {
        let mut gy = start_y;
        while gy < rect.bottom() {
            painter.circle_filled(
                Pos2::new(gx, gy),
                (1.1 * zoom).max(0.8),
                Color32::from_rgb(42, 46, 56),
            );
            gy += grid_step;
        }
        gx += grid_step;
    }

    let output_port_pos =
        |nodes: &[crate::state::StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
            let n = nodes.iter().find(|n| n.id == node_id)?;
            let x = rect.left() + pan.x + (n.pos[0] + n.size[0]) * zoom;
            let y = rect.top() + pan.y + (n.pos[1] + 44.0 + (port_idx as f32 * 20.0)) * zoom;
            Some(Pos2::new(x, y))
        };

    let input_port_pos =
        |nodes: &[crate::state::StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
            let n = nodes.iter().find(|n| n.id == node_id)?;
            let x = rect.left() + pan.x + n.pos[0] * zoom;
            let y = rect.top() + pan.y + (n.pos[1] + 44.0 + (port_idx as f32 * 20.0)) * zoom;
            Some(Pos2::new(x, y))
        };

    // 2. Draw Scaled Cubic Bezier Wires
    for edge in &state.image_studio.edges {
        if let (Some(p1), Some(p2)) = (
            output_port_pos(&state.image_studio.nodes, edge.from_node, edge.from_output),
            input_port_pos(&state.image_studio.nodes, edge.to_node, edge.to_input),
        ) {
            let color = port_color(edge.port_type);
            draw_cubic_wire(&painter, p1, p2, color, (2.4 * zoom).max(1.5));
        }
    }

    // 3. Draw Interactive Scaled Nodes
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let mut clicked_node = None;

    for idx in 0..state.image_studio.nodes.len() {
        let node = state.image_studio.nodes[idx].clone();
        let min = Pos2::new(
            rect.left() + pan.x + node.pos[0] * zoom,
            rect.top() + pan.y + node.pos[1] * zoom,
        );
        let scaled_size = Vec2::new(node.size[0] * zoom, node.size[1] * zoom);
        let node_rect = Rect::from_min_size(min, scaled_size);

        let node_resp = ui.interact(
            node_rect,
            egui::Id::new(("comfy_node", node.id)),
            Sense::click_and_drag(),
        );

        if node_resp.clicked() || node_resp.drag_started() {
            clicked_node = Some(node.id);
        }
        if node_resp.dragged_by(egui::PointerButton::Primary)
            && state.image_studio.dragging_link_from.is_none()
        {
            let d = node_resp.drag_delta() / zoom;
            state.image_studio.nodes[idx].pos[0] += d.x;
            state.image_studio.nodes[idx].pos[1] += d.y;
        }

        let is_selected = state.image_studio.selected_node == Some(node.id);
        let is_executing = state.image_studio.active_execution_node == Some(node.id);

        let corner = (6.0 * zoom).max(3.0);
        painter.rect_filled(node_rect, corner, Color32::from_rgb(30, 33, 41));
        let header_h = 24.0 * zoom;
        let header_rect = Rect::from_min_size(node_rect.min, Vec2::new(scaled_size.x, header_h));
        painter.rect_filled(header_rect, corner, node_header_color(node.kind));

        let border_stroke = if is_executing {
            Stroke::new(2.5_f32, Color32::from_rgb(90, 240, 150))
        } else if is_selected {
            Stroke::new(1.8_f32, Color32::from_rgb(110, 185, 255))
        } else {
            Stroke::new(1.0_f32, Color32::from_rgb(62, 68, 82))
        };
        painter.rect_stroke(node_rect, corner, border_stroke);

        // Truncate title cleanly if needed so it never touches the ms timing pill
        let max_title_chars = if node.last_ms.is_some() { 23 } else { 28 };
        let display_title = if node.title.len() > max_title_chars {
            format!("{}…", &node.title[..max_title_chars - 1])
        } else {
            node.title.clone()
        };

        painter.text(
            Pos2::new(header_rect.left() + 8.0 * zoom, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            display_title,
            egui::FontId::proportional((11.5 * zoom).clamp(9.0, 14.0)),
            Color32::WHITE,
        );

        if let Some(ms) = node.last_ms {
            let pill_text = format!("{ms:.0}ms");
            painter.text(
                Pos2::new(header_rect.right() - 6.0 * zoom, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                pill_text,
                egui::FontId::monospace((9.8 * zoom).clamp(8.0, 12.0)),
                Color32::from_rgb(140, 235, 165),
            );
        }

        let port_r = (5.0 * zoom).clamp(3.2, 6.5);
        let port_font = egui::FontId::monospace((10.0 * zoom).clamp(8.0, 12.0));

        // Input ports (left edge)
        for (in_idx, port) in node.inputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.left(),
                node_rect.top() + (44.0 + in_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            painter.text(
                Pos2::new(p_pos.x + 8.5 * zoom, p_pos.y),
                egui::Align2::LEFT_CENTER,
                &port.name,
                port_font.clone(),
                Color32::from_rgb(200, 205, 215),
            );

            if let Some(ptr) = pointer_pos {
                if ptr.distance(p_pos) < 12.0 * zoom && ui.input(|i| i.pointer.any_released()) {
                    if let Some((from_node, from_out, out_type)) =
                        state.image_studio.dragging_link_from
                    {
                        if out_type == port.port_type && from_node != node.id {
                            state
                                .image_studio
                                .edges
                                .retain(|e| !(e.to_node == node.id && e.to_input == in_idx));
                            state.image_studio.edges.push(GraphEdge {
                                from_node,
                                from_output: from_out,
                                to_node: node.id,
                                to_input: in_idx,
                                port_type: out_type,
                            });
                        }
                    }
                }
            }
        }

        // Output ports (right edge)
        for (out_idx, port) in node.outputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.right(),
                node_rect.top() + (44.0 + out_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            painter.text(
                Pos2::new(p_pos.x - 8.5 * zoom, p_pos.y),
                egui::Align2::RIGHT_CENTER,
                &port.name,
                port_font.clone(),
                p_color,
            );

            let port_rect = Rect::from_center_size(p_pos, Vec2::splat(15.0 * zoom));
            let port_resp = ui.interact(
                port_rect,
                egui::Id::new(("comfy_out_port", node.id, out_idx)),
                Sense::drag(),
            );
            if port_resp.drag_started() {
                state.image_studio.dragging_link_from = Some((node.id, out_idx, port.port_type));
            }
        }

        let footer_text = match node.kind {
            StudioNodeKind::KSampler => format!(
                "{} steps | CFG {} | {}",
                state.image_studio.steps, state.image_studio.cfg_scale, state.image_studio.sampler
            ),
            StudioNodeKind::EmptyLatentImage => format!(
                "{}x{} latent",
                state.image_studio.width, state.image_studio.height
            ),
            StudioNodeKind::CheckpointLoader => {
                if state.image_studio.diffusion_engine_mode == "zigma-micro-dit" {
                    "Zigma Micro-DiT (Patch-16)".into()
                } else {
                    node.placement_badge.clone()
                }
            }
            _ => node.placement_badge.clone(),
        };
        painter.text(
            Pos2::new(
                node_rect.left() + 8.0 * zoom,
                node_rect.bottom() - 10.0 * zoom,
            ),
            egui::Align2::LEFT_CENTER,
            footer_text,
            egui::FontId::monospace((9.5 * zoom).clamp(7.5, 11.5)),
            Color32::from_rgb(135, 165, 200),
        );
    }

    if let Some(cid) = clicked_node {
        state.image_studio.selected_node = Some(cid);
    }

    // 4. Draw In-Flight Dragged Wire
    if let Some((from_node, from_out, pt)) = state.image_studio.dragging_link_from {
        if let (Some(p1), Some(p2)) = (
            output_port_pos(&state.image_studio.nodes, from_node, from_out),
            pointer_pos,
        ) {
            draw_cubic_wire(&painter, p1, p2, port_color(pt), 2.5 * zoom);
        }
        if ui.input(|i| i.pointer.any_released()) {
            state.image_studio.dragging_link_from = None;
        }
    }

    painter.text(
        Pos2::new(rect.left() + 10.0, rect.bottom() - 8.0),
        egui::Align2::LEFT_BOTTOM,
        "Drag nodes • Drag ports to re-wire • Two-finger scroll to pan • Cmd+Scroll or +/- to zoom • Click '🔍 Fit Graph' to auto-scale",
        egui::FontId::proportional(11.0),
        Color32::from_rgb(130, 140, 155),
    );
}

fn draw_cubic_wire(painter: &egui::Painter, p1: Pos2, p2: Pos2, color: Color32, width: f32) {
    let dx = (p2.x - p1.x).abs().max(45.0) * 0.5;
    let c1 = Pos2::new(p1.x + dx, p1.y);
    let c2 = Pos2::new(p2.x - dx, p2.y);

    let segments = 24;
    let mut pts = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let inv = 1.0 - t;
        let x = inv.powi(3) * p1.x
            + 3.0 * inv.powi(2) * t * c1.x
            + 3.0 * inv * t.powi(2) * c2.x
            + t.powi(3) * p2.x;
        let y = inv.powi(3) * p1.y
            + 3.0 * inv.powi(2) * t * c1.y
            + 3.0 * inv * t.powi(2) * c2.y
            + t.powi(3) * p2.y;
        pts.push(Pos2::new(x, y));
    }
    painter.add(egui::Shape::line(pts, Stroke::new(width, color)));
}

fn draw_node_inspector_and_prompt_dock(ui: &mut egui::Ui, state: &mut UiState) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let selected_title = state
                .image_studio
                .selected_node
                .and_then(|id| state.image_studio.nodes.iter().find(|n| n.id == id))
                .map(|n| n.title.as_str())
                .unwrap_or("Workflow Inspector");
            ui.label(RichText::new(format!("🔧 Node Inspector: {selected_title}")).strong());
            ui.separator();
            ui.label("Preset:");
            for (preset, w, h, steps) in [
                ("SD 1.5 512x512", "512", "512", "20"),
                ("Portrait 512x768", "512", "768", "20"),
                ("SDXL 1024x1024", "1024", "1024", "24"),
                ("Cinema 768x448", "768", "448", "20"),
            ] {
                let selected = state.image_studio.pipeline_preset == preset;
                if ui.selectable_label(selected, preset).clicked() {
                    state.image_studio.pipeline_preset = preset.into();
                    state.image_studio.width = w.into();
                    state.image_studio.height = h.into();
                    state.image_studio.steps = steps.into();
                }
            }
            if !state.inference_prompt.trim().is_empty()
                && ui.small_button("📋 Pull Prompt from WGSL Lab").clicked()
            {
                state.image_studio.prompt = state.inference_prompt.clone();
            }
        });

        ui.add_space(4.0);
        egui::Grid::new("comfy_inspector_grid")
            .num_columns(4)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Model (.safetensors)");
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut state.image_studio.model_path)
                            .desired_width(240.0),
                    );
                    if ui.button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Safetensors", &["safetensors"])
                            .pick_file()
                        {
                            state.image_studio.model_path = p.display().to_string();
                        }
                    }
                });
                ui.label("LoRA Adapter (.safetensors)");
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut state.image_studio.lora_path)
                            .desired_width(210.0)
                            .hint_text("optional style_lora.safetensors"),
                    );
                    if ui.button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Safetensors", &["safetensors"])
                            .pick_file()
                        {
                            state.image_studio.lora_path = p.display().to_string();
                        }
                    }
                    drag_num(
                        ui,
                        &mut state.image_studio.lora_scale,
                        0.0..=2.0,
                        0.05,
                        Some(2),
                        Some("w:"),
                    );
                    egui::ComboBox::from_id_salt("comfy-lora-mode")
                        .width(68.0)
                        .selected_text(&state.image_studio.lora_mode)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.image_studio.lora_mode,
                                "runtime".into(),
                                "runtime",
                            );
                            ui.selectable_value(
                                &mut state.image_studio.lora_mode,
                                "static".into(),
                                "static",
                            );
                        });
                });
                ui.end_row();

                ui.label("Dimensions");
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.width,
                        256..=2048,
                        64.0,
                        None,
                        Some("W:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.height,
                        256..=2048,
                        64.0,
                        None,
                        Some("H:"),
                    );
                });
                ui.label("Steps / CFG / Denoise");
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.steps,
                        1..=100,
                        1.0,
                        None,
                        Some("S:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.cfg_scale,
                        1.0..=20.0,
                        0.5,
                        Some(1),
                        Some("CFG:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.denoise,
                        0.0..=1.0,
                        0.05,
                        Some(2),
                        Some("D:"),
                    );
                });
                ui.label("Sampler / Seed");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("comfy-sampler")
                        .selected_text(&state.image_studio.sampler)
                        .show_ui(ui, |ui| {
                            for s in [
                                "euler_ancestral",
                                "dpmpp_2m_sde",
                                "flow_match_euler",
                                "ddim",
                            ] {
                                ui.selectable_value(&mut state.image_studio.sampler, s.into(), s);
                            }
                        });
                    drag_num(
                        ui,
                        &mut state.image_studio.seed,
                        0..=u64::MAX,
                        1.0,
                        None,
                        None,
                    );
                });
                ui.end_row();
            });

        ui.add_space(4.0);
        if state.image_studio.workflow_mode != "t2i" {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🎬 Temporal Video & Motion Controls:")
                        .strong()
                        .color(Color32::from_rgb(110, 225, 255)),
                );
                ui.label("Frames");
                drag_num(
                    ui,
                    &mut state.image_studio.num_frames,
                    4..=64,
                    4.0,
                    None,
                    Some("F:"),
                );
                ui.label("FPS");
                drag_num(ui, &mut state.image_studio.fps, 4..=60, 1.0, None, None);
                ui.label("Motion scale");
                drag_num(
                    ui,
                    &mut state.image_studio.motion_scale,
                    0.1..=2.5,
                    0.05,
                    Some(2),
                    None,
                );

                ui.label("Camera");
                egui::ComboBox::from_id_salt("video-camera-motion")
                    .selected_text(&state.image_studio.camera_motion)
                    .show_ui(ui, |ui| {
                        for cam in [
                            "zoom_in",
                            "pan_left",
                            "pan_right",
                            "orbit",
                            "subtle_breathe",
                        ] {
                            ui.selectable_value(
                                &mut state.image_studio.camera_motion,
                                cam.into(),
                                cam,
                            );
                        }
                    });

                if state.image_studio.workflow_mode == "i2v" {
                    ui.separator();
                    ui.label("I2V Source PNG:");
                    ui.add(
                        TextEdit::singleline(&mut state.image_studio.i2v_source_image_path)
                            .desired_width(180.0)
                            .hint_text(".zigma/outputs/img_...png"),
                    );
                    if ui.small_button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Image", &["png", "jpg", "webp"])
                            .pick_file()
                        {
                            state.image_studio.i2v_source_image_path = p.display().to_string();
                        }
                    }
                    if let Some(latest) = state.image_studio.latest_output_path.clone() {
                        if latest.ends_with(".png")
                            && ui.small_button("📌 Use Latest Render").clicked()
                        {
                            state.image_studio.i2v_source_image_path = latest;
                        }
                    }
                }
            });
            ui.add_space(4.0);
        }

        ui.columns(2, |cols| {
            cols[0].label(
                RichText::new("Positive Conditioning Prompt")
                    .strong()
                    .color(Color32::from_rgb(130, 230, 155)),
            );
            cols[0].add(
                TextEdit::multiline(&mut state.image_studio.prompt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
            cols[1].label(
                RichText::new("Negative Conditioning Prompt")
                    .strong()
                    .color(Color32::from_rgb(245, 130, 120)),
            );
            cols[1].add(
                TextEdit::multiline(&mut state.image_studio.negative_prompt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
        });

        if !state.image_studio.expanded_prompt.is_empty() {
            ui.small(
                RichText::new(format!(
                    "✨ Zigma LLM Expanded Conditioning: {}",
                    state.image_studio.expanded_prompt
                ))
                .color(Color32::from_rgb(120, 220, 180)),
            );
        }
    });
}

fn draw_live_viewport_and_gallery(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
    total_avail_h: f32,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("🖼 Live Latent & Video Viewport").strong());
            if !state.image_studio.video_frames_png.is_empty() {
                ui.separator();
                if ui
                    .small_button(if state.image_studio.video_playing {
                        "⏸ Pause"
                    } else {
                        "▶ Play"
                    })
                    .clicked()
                {
                    state.image_studio.video_playing = !state.image_studio.video_playing;
                }
                ui.label(
                    RichText::new(format!(
                        "Frame {}/{} ({} FPS)",
                        state.image_studio.active_video_frame_idx + 1,
                        state.image_studio.video_frames_png.len(),
                        state.image_studio.fps
                    ))
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(120, 230, 175)),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(out_path) = state.image_studio.latest_output_path.clone() {
                    if ui.small_button("📋 Copy Path").clicked() {
                        ui.ctx().copy_text(out_path.clone());
                    }
                    if out_path.ends_with(".png")
                        && !state.image_studio.is_generating
                        && ui.small_button("🎬 Animate to Video (I2V)").clicked()
                    {
                        state.image_studio.workflow_mode = "i2v".into();
                        state.image_studio.i2v_source_image_path = out_path;
                        state.image_studio.nodes =
                            crate::state::default_comfy_video_graph_nodes(true);
                        state.image_studio.edges = crate::state::default_comfy_video_graph_edges();
                        state.image_studio.needs_auto_fit = true;
                        queue_active_graph(state, bridge);
                    }
                }
            });
        });
        ui.separator();

        let vp_height = (total_avail_h - 190.0).max(260.0);
        egui::Frame::canvas(ui.style())
            .fill(Color32::from_rgb(14, 16, 20))
            .show(ui, |ui| {
                ui.set_min_size(Vec2::new(ui.available_width(), vp_height));
                ui.centered_and_justified(|ui| {
                    if let Some(tex) = preview_texture {
                        let max_sz = Vec2::new(ui.available_width() - 12.0, vp_height - 12.0);
                        ui.add(egui::Image::new(tex).max_size(max_sz).rounding(6.0));
                    } else {
                        ui.label(
                            RichText::new(
                                "Click '▶ Queue Prompt (Execute Graph)' to stream progressive latent previews\n\
                                 and render high-resolution outputs through the node pipeline.",
                            )
                            .weak(),
                        );
                    }
                });
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("SQLite WAL Generation History (.zigma/zircon.db)").strong().small());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("⟳ Refresh").clicked() {
                    bridge.send(BridgeCommand::LoadImageHistory);
                }
            });
        });

        egui::ScrollArea::vertical()
            .id_salt("img-studio-history-scroll")
            .max_height(115.0)
            .show(ui, |ui| {
                if state.image_studio.history.is_empty() {
                    ui.small("No saved runs yet — execute the graph to populate the gallery.");
                } else {
                    for row in state.image_studio.history.clone() {
                        ui.horizontal(|ui| {
                            if ui.small_button("↺ Restore").clicked() {
                                state.image_studio.prompt = row.prompt.clone();
                                state.image_studio.expanded_prompt = row.expanded_prompt.clone();
                                state.image_studio.negative_prompt = row.negative_prompt.clone();
                                state.image_studio.width = row.width.to_string();
                                state.image_studio.height = row.height.to_string();
                                state.image_studio.steps = row.steps.to_string();
                                state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                                state.image_studio.seed = row.seed.to_string();
                                if let Ok(bytes) = std::fs::read(&row.output_png_path) {
                                    state.image_studio.latest_png_bytes = Some(bytes);
                                    state.image_studio.latest_output_path = Some(row.output_png_path.clone());
                                }
                            }
                            ui.label(
                                RichText::new(format!(
                                    "[{}x{} | {} steps | {:.1} ms/step | seed {}]",
                                    row.width, row.height, row.steps, row.ms_per_step, row.seed
                                ))
                                .monospace()
                                .small()
                                .color(Color32::from_rgb(135, 195, 250)),
                            );
                            let short_p = if row.prompt.len() > 42 {
                                format!("{}…", &row.prompt[..42])
                            } else {
                                row.prompt.clone()
                            };
                            ui.small(short_p).on_hover_text(&row.output_png_path);
                        });
                    }
                }
            });
    });
}

fn queue_active_graph(state: &mut UiState, bridge: &Bridge) {
    let steps = state
        .image_studio
        .steps
        .parse::<usize>()
        .unwrap_or(24)
        .clamp(1, 150);
    let width = state
        .image_studio
        .width
        .parse::<u32>()
        .unwrap_or(1024)
        .clamp(256, 2048);
    let height = state
        .image_studio
        .height
        .parse::<u32>()
        .unwrap_or(1024)
        .clamp(256, 2048);
    let cfg_scale = state.image_studio.cfg_scale.parse::<f32>().unwrap_or(6.5);
    let seed = state.image_studio.seed.parse::<u64>().unwrap_or(42);
    let lora_scale = state.image_studio.lora_scale.parse::<f32>().unwrap_or(0.85);

    for n in &mut state.image_studio.nodes {
        n.last_ms = None;
    }

    state.image_studio.is_generating = true;
    state.image_studio.current_step = 0;
    state.image_studio.total_steps = steps;
    state.image_studio.video_frames_png.clear();
    state.image_studio.active_video_frame_idx = 0;
    state.image_studio.status_line = if state.image_studio.workflow_mode == "t2i" {
        "Dispatching node graph to background worker...".into()
    } else {
        format!(
            "Dispatching {} video workflow ({} frames @ {} FPS)...",
            state.image_studio.workflow_mode.to_uppercase(),
            state.image_studio.num_frames,
            state.image_studio.fps
        )
    };

    let workflow_json = serde_json::json!({
        "workflow_mode": state.image_studio.workflow_mode,
        "nodes": state.image_studio.nodes.len(),
        "edges": state.image_studio.edges.len(),
        "target": state.image_studio.execution_target,
    })
    .to_string();

    let llm_ckpt = if !state.inference_checkpoint.trim().is_empty() {
        Some(PathBuf::from(state.inference_checkpoint.trim()))
    } else if !state.image_studio.llm_checkpoint.trim().is_empty() {
        Some(PathBuf::from(state.image_studio.llm_checkpoint.trim()))
    } else {
        None
    };

    let worker_endpoint = if state.image_studio.execution_target == "local-m4"
        || state.worker_endpoint.trim().is_empty()
    {
        None
    } else {
        Some(state.worker_endpoint.trim().to_string())
    };

    let num_frames = state
        .image_studio
        .num_frames
        .parse::<u32>()
        .unwrap_or(16)
        .clamp(4, 64);
    let fps = state
        .image_studio
        .fps
        .parse::<u32>()
        .unwrap_or(12)
        .clamp(4, 60);
    let motion_scale = state
        .image_studio
        .motion_scale
        .parse::<f32>()
        .unwrap_or(1.05);
    let i2v_noise_aug = state
        .image_studio
        .i2v_noise_aug
        .parse::<f32>()
        .unwrap_or(0.18);

    bridge.send(BridgeCommand::QueueImageWorkflow(Box::new(
        ImageWorkflowLaunch {
            workflow_mode: state.image_studio.workflow_mode.clone(),
            prompt: state.image_studio.prompt.clone(),
            negative_prompt: state.image_studio.negative_prompt.clone(),
            model_path: state.image_studio.model_path.clone(),
            motion_module_path: (!state.image_studio.motion_module_path.trim().is_empty())
                .then(|| state.image_studio.motion_module_path.trim().to_string()),
            i2v_source_image_path: (!state.image_studio.i2v_source_image_path.trim().is_empty())
                .then(|| PathBuf::from(state.image_studio.i2v_source_image_path.trim())),
            lora_path: (!state.image_studio.lora_path.trim().is_empty())
                .then(|| state.image_studio.lora_path.trim().to_string()),
            lora_scale,
            use_llm_expander: state.image_studio.use_llm_expander,
            llm_checkpoint: llm_ckpt,
            width,
            height,
            steps,
            cfg_scale,
            sampler: state.image_studio.sampler.clone(),
            scheduler: state.image_studio.scheduler.clone(),
            seed,
            num_frames,
            fps,
            motion_scale,
            camera_motion: state.image_studio.camera_motion.clone(),
            i2v_noise_aug,
            backend: state.image_studio.execution_target.clone(),
            worker_endpoint,
            workflow_json,
        },
    )));
}
