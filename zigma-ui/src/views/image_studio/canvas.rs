use super::add_node_palette_items;
use super::profiles::{save_profile_store_to_disk, with_profile_store};
use crate::state::{GraphEdge, GraphPort, PortType, StudioNode, StudioNodeKind, UiState};
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, Vec2};

fn default_node_size(kind: StudioNodeKind) -> [f32; 2] {
    match kind {
        StudioNodeKind::CheckpointLoader => [205.0, 118.0],
        StudioNodeKind::LoraPatcher => [190.0, 100.0],
        StudioNodeKind::ZigmaLlmExpander => [205.0, 92.0],
        StudioNodeKind::ClipTextEncodePos => [185.0, 96.0],
        StudioNodeKind::ClipTextEncodeNeg => [185.0, 90.0],
        StudioNodeKind::EmptyLatentImage => [175.0, 84.0],
        StudioNodeKind::LoadI2vImage => [215.0, 92.0],
        StudioNodeKind::MotionModuleLoader => [215.0, 102.0],
        StudioNodeKind::KSampler => [210.0, 140.0],
        StudioNodeKind::VaeDecode => [185.0, 96.0],
        StudioNodeKind::SavePreviewImage => [185.0, 88.0],
        StudioNodeKind::VideoCombineSave => [205.0, 92.0],
    }
}

fn rects_overlap_padded(
    pos_a: [f32; 2],
    size_a: [f32; 2],
    pos_b: [f32; 2],
    size_b: [f32; 2],
    pad: f32,
) -> bool {
    let ax0 = pos_a[0] - pad;
    let ay0 = pos_a[1] - pad;
    let ax1 = pos_a[0] + size_a[0] + pad;
    let ay1 = pos_a[1] + size_a[1] + pad;

    let bx0 = pos_b[0];
    let by0 = pos_b[1];
    let bx1 = pos_b[0] + size_b[0];
    let by1 = pos_b[1] + size_b[1];

    ax0 < bx1 && ax1 > bx0 && ay0 < by1 && ay1 > by0
}

fn overlaps_any_node(nodes: &[StudioNode], pos: [f32; 2], size: [f32; 2], pad: f32) -> bool {
    nodes
        .iter()
        .any(|n| rects_overlap_padded(pos, size, n.pos, n.size, pad))
}

pub(super) fn find_non_overlapping_spawn_pos(
    nodes: &[StudioNode],
    new_size: [f32; 2],
) -> [f32; 2] {
    if nodes.is_empty() {
        return [20.0, 26.0];
    }

    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for n in nodes {
        min_x = min_x.min(n.pos[0]);
        min_y = min_y.min(n.pos[1]);
        max_x = max_x.max(n.pos[0] + n.size[0]);
        max_y = max_y.max(n.pos[1] + n.size[1]);
    }

    let mut candidates: Vec<[f32; 2]> = Vec::with_capacity(nodes.len() * 3 + 2);
    for n in nodes {
        candidates.push([n.pos[0].max(10.0), n.pos[1] + n.size[1] + 22.0]);
        candidates.push([n.pos[0] + n.size[0] + 28.0, n.pos[1].max(10.0)]);
        if n.pos[1] >= new_size[1] + 32.0 {
            candidates.push([n.pos[0].max(10.0), (n.pos[1] - new_size[1] - 22.0).max(10.0)]);
        }
    }
    candidates.push([min_x.max(10.0), max_y + 24.0]);
    candidates.push([max_x + 28.0, min_y.max(10.0)]);

    let mut best: Option<([f32; 2], f32)> = None;
    for cand in candidates {
        if cand[0] < 10.0 || cand[1] < 10.0 || overlaps_any_node(nodes, cand, new_size, 14.0) {
            continue;
        }
        let next_min_x = min_x.min(cand[0]);
        let next_min_y = min_y.min(cand[1]);
        let next_max_x = max_x.max(cand[0] + new_size[0]);
        let next_max_y = max_y.max(cand[1] + new_size[1]);
        let span_cost = (next_max_x - next_min_x) + (next_max_y - next_min_y);
        let better = match best {
            None => true,
            Some((best_pos, best_cost)) => {
                (span_cost + 1.0) < best_cost
                    || ((span_cost - best_cost).abs() <= 1.0
                        && (cand[1] < best_pos[1]
                            || ((cand[1] - best_pos[1]).abs() <= 1.0 && cand[0] < best_pos[0])))
            }
        };
        if better {
            best = Some((cand, span_cost));
        }
    }

    best.map(|(pos, _)| pos)
        .unwrap_or([min_x.max(10.0), max_y + 24.0])
}

pub(super) fn spawn_studio_node_staggered(state: &mut UiState, kind: StudioNodeKind) -> usize {
    let size = default_node_size(kind);
    let pos = find_non_overlapping_spawn_pos(&state.image_studio.nodes, size);
    let id = spawn_studio_node(state, kind, pos);
    state.image_studio.needs_auto_fit = true;
    id
}

pub fn spawn_studio_node(state: &mut UiState, kind: StudioNodeKind, world_pos: [f32; 2]) -> usize {
    let next_id = state
        .image_studio
        .nodes
        .iter()
        .map(|n| n.id)
        .max()
        .unwrap_or(0)
        + 1;

    let (title, size, inputs, outputs, badge) = match kind {
        StudioNodeKind::CheckpointLoader => (
            "Load Safetensors Checkpoint",
            [205.0, 118.0],
            vec![],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "CLIP".into(),
                    port_type: PortType::Clip,
                },
                GraphPort {
                    name: "VAE".into(),
                    port_type: PortType::Vae,
                },
            ],
            "VRAM Tier 1 (Auto-Fit)",
        ),
        StudioNodeKind::LoraPatcher => (
            "LoRA Adapter Patcher",
            [190.0, 100.0],
            vec![
                GraphPort {
                    name: "model".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "clip".into(),
                    port_type: PortType::Clip,
                },
            ],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "CLIP".into(),
                    port_type: PortType::Clip,
                },
            ],
            "Dynamic / Static",
        ),
        StudioNodeKind::ZigmaLlmExpander => (
            "Zigma LLM Prompt Expander",
            [205.0, 92.0],
            vec![],
            vec![GraphPort {
                name: "STRING".into(),
                port_type: PortType::PromptText,
            }],
            "Prompt expansion (local or remote)",
        ),
        StudioNodeKind::ClipTextEncodePos => (
            "CLIP Text Encode (+)",
            [185.0, 96.0],
            vec![
                GraphPort {
                    name: "clip".into(),
                    port_type: PortType::Clip,
                },
                GraphPort {
                    name: "text".into(),
                    port_type: PortType::PromptText,
                },
            ],
            vec![GraphPort {
                name: "CONDITIONING".into(),
                port_type: PortType::Conditioning,
            }],
            "Conditioning stage (planned by target)",
        ),
        StudioNodeKind::ClipTextEncodeNeg => (
            "CLIP Text Encode (-)",
            [185.0, 90.0],
            vec![GraphPort {
                name: "clip".into(),
                port_type: PortType::Clip,
            }],
            vec![GraphPort {
                name: "CONDITIONING".into(),
                port_type: PortType::Conditioning,
            }],
            "Conditioning stage (planned by target)",
        ),
        StudioNodeKind::EmptyLatentImage => (
            "Empty Latent Image",
            [175.0, 84.0],
            vec![],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Latent Allocator",
        ),
        StudioNodeKind::LoadI2vImage => (
            "I2V Source Image -> Video Latent",
            [215.0, 92.0],
            vec![],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Frame 0 Anchor + 16f Latent",
        ),
        StudioNodeKind::MotionModuleLoader => (
            "Motion Module (AnimateDiff / SVD)",
            [215.0, 102.0],
            vec![GraphPort {
                name: "model".into(),
                port_type: PortType::Model,
            }],
            vec![
                GraphPort {
                    name: "MODEL".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "MOTION".into(),
                    port_type: PortType::MotionCtrl,
                },
            ],
            "Temporal stage (capability-dependent)",
        ),
        StudioNodeKind::KSampler => (
            "KSampler (CubeCL/WGPU)",
            [210.0, 140.0],
            vec![
                GraphPort {
                    name: "model".into(),
                    port_type: PortType::Model,
                },
                GraphPort {
                    name: "positive".into(),
                    port_type: PortType::Conditioning,
                },
                GraphPort {
                    name: "negative".into(),
                    port_type: PortType::Conditioning,
                },
                GraphPort {
                    name: "latent_image".into(),
                    port_type: PortType::Latent,
                },
            ],
            vec![GraphPort {
                name: "LATENT".into(),
                port_type: PortType::Latent,
            }],
            "Auto-fit execution stage",
        ),
        StudioNodeKind::VaeDecode => (
            "VAE Decode (Tiled FP32)",
            [185.0, 96.0],
            vec![
                GraphPort {
                    name: "samples".into(),
                    port_type: PortType::Latent,
                },
                GraphPort {
                    name: "vae".into(),
                    port_type: PortType::Vae,
                },
            ],
            vec![GraphPort {
                name: "IMAGE".into(),
                port_type: PortType::Image,
            }],
            "Tiled decode (planned by target)",
        ),
        StudioNodeKind::SavePreviewImage => (
            "Preview & SQLite Save",
            [185.0, 88.0],
            vec![GraphPort {
                name: "images".into(),
                port_type: PortType::Image,
            }],
            vec![],
            ".zigma/outputs/*.png",
        ),
        StudioNodeKind::VideoCombineSave => (
            "Video Combine (GIF / MP4)",
            [205.0, 92.0],
            vec![GraphPort {
                name: "images".into(),
                port_type: PortType::Image,
            }],
            vec![],
            ".zigma/outputs/*.gif + .mp4",
        ),
    };

    state.image_studio.nodes.push(StudioNode {
        id: next_id,
        kind,
        title: title.into(),
        pos: world_pos,
        size,
        inputs,
        outputs,
        placement_badge: badge.into(),
        last_ms: None,
    });
    state.image_studio.selected_node = Some(next_id);
    next_id
}

pub fn remove_studio_node(state: &mut UiState, node_id: usize) {
    state.image_studio.nodes.retain(|n| n.id != node_id);
    state
        .image_studio
        .edges
        .retain(|e| e.from_node != node_id && e.to_node != node_id);
    with_profile_store(|store| {
        store.bypassed_nodes.retain(|&id| id != node_id);
    });
    if state.image_studio.selected_node == Some(node_id) {
        state.image_studio.selected_node = state.image_studio.nodes.last().map(|n| n.id);
    }
    if state
        .image_studio
        .dragging_link_from
        .is_some_and(|(from_id, _, _)| from_id == node_id)
    {
        state.image_studio.dragging_link_from = None;
    }
}

pub(super) fn fit_graph_to_canvas(state: &mut UiState, canvas_w: f32, canvas_h: f32) {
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
    let pad = 20.0;
    let zoom_x = (canvas_w - pad * 2.0) / graph_w;
    let zoom_y = (canvas_h - pad * 2.0) / graph_h;
    let zoom = zoom_x.min(zoom_y).clamp(0.35, 1.50);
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
        PortType::Model => Color32::from_rgb(180, 140, 255),
        PortType::Clip => Color32::from_rgb(255, 215, 90),
        PortType::Vae => Color32::from_rgb(255, 110, 110),
        PortType::Conditioning => Color32::from_rgb(255, 165, 70),
        PortType::Latent => Color32::from_rgb(255, 120, 210),
        PortType::Image => Color32::from_rgb(90, 195, 255),
        PortType::PromptText => Color32::from_rgb(120, 235, 155),
        PortType::MotionCtrl => Color32::from_rgb(255, 190, 110),
        PortType::VideoFrames => Color32::from_rgb(110, 225, 255),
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

pub(super) fn draw_comfy_node_canvas(ui: &mut egui::Ui, state: &mut UiState, height: f32) {
    let (rect, canvas_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        Sense::click_and_drag(),
    );
    let last_size_id = egui::Id::unique("image_studio_last_canvas_size");
    let prev_size = ui.ctx().data(|d| d.get_temp::<[f32; 2]>(last_size_id));
    let resized = prev_size.is_none_or(|[pw, ph]| {
        (pw - rect.width()).abs() > 8.0 || (ph - rect.height()).abs() > 8.0
    });
    if (state.image_studio.needs_auto_fit || resized)
        && rect.width() > 200.0
        && rect.height() > 160.0
    {
        fit_graph_to_canvas(state, rect.width(), rect.height());
        state.image_studio.needs_auto_fit = false;
        ui.ctx()
            .data_mut(|d| d.insert_temp(last_size_id, [rect.width(), rect.height()]));
    }
    let painter = ui.painter_at(rect);

    if canvas_resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        let zoom_delta = ui.input(|i| i.zoom_delta());
        if (zoom_delta - 1.0).abs() > 0.001 {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * zoom_delta).clamp(0.35, 1.60);
        } else if scroll_y.abs() > 0.5 && ui.input(|i| i.modifiers.command || i.modifiers.ctrl) {
            let factor = 1.0 + (scroll_y * 0.0025);
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom * factor).clamp(0.35, 1.60);
        } else if scroll_y.abs() > 0.5 {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            state.image_studio.canvas_pan[0] += scroll.x;
            state.image_studio.canvas_pan[1] += scroll.y;
        }
    }

    let zoom = if state.image_studio.canvas_zoom <= 0.1 {
        0.88
    } else {
        state.image_studio.canvas_zoom.clamp(0.35, 1.60)
    };
    state.image_studio.canvas_zoom = zoom;

    // 1. Dark Blueprint Background + Scaled Dot Grid
    painter.rect_filled(rect, 6.0, Color32::from_rgb(18, 20, 25));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 66)),
        egui::StrokeKind::Inside,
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

    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let pan = Vec2::new(
        state.image_studio.canvas_pan[0],
        state.image_studio.canvas_pan[1],
    );

    canvas_resp.context_menu(|ui| {
        ui.strong("➕ Spawn Node Here");
        ui.separator();
        let world_pos = if let Some(ptr) = pointer_pos {
            [
                ((ptr.x - rect.left() - pan.x) / zoom).max(10.0),
                ((ptr.y - rect.top() - pan.y) / zoom).max(10.0),
            ]
        } else {
            [140.0, 90.0]
        };
        for (label, kind) in add_node_palette_items() {
            if ui.button(label).clicked() {
                spawn_studio_node(state, kind, world_pos);
                ui.close();
            }
        }
        ui.separator();
        if ui.button("🔍 Fit Graph to Canvas").clicked() {
            state.image_studio.needs_auto_fit = true;
            ui.close();
        }
        if ui.button("🎯 Center Canvas Pan").clicked() {
            state.image_studio.canvas_pan = [0.0, 0.0];
            ui.close();
        }
    });

    let grid_step = (24.0 * zoom).max(12.0);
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

    let output_port_pos = |nodes: &[StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
        let n = nodes.iter().find(|n| n.id == node_id)?;
        let x = rect.left() + pan.x + (n.pos[0] + n.size[0]) * zoom;
        let y = rect.top() + pan.y + (n.pos[1] + 44.0 + (port_idx as f32 * 20.0)) * zoom;
        Some(Pos2::new(x, y))
    };

    let input_port_pos = |nodes: &[StudioNode], node_id: usize, port_idx: usize| -> Option<Pos2> {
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
    let bypassed_snapshot = with_profile_store(|s| s.bypassed_nodes.clone());
    let mut clicked_node = None;
    let mut node_to_delete = None;
    let mut node_to_clone = None;

    for idx in 0..state.image_studio.nodes.len() {
        let node = state.image_studio.nodes[idx].clone();
        let is_bypassed = bypassed_snapshot.contains(&node.id);
        let min = Pos2::new(
            rect.left() + pan.x + node.pos[0] * zoom,
            rect.top() + pan.y + node.pos[1] * zoom,
        );
        let scaled_size = Vec2::new(node.size[0] * zoom, node.size[1] * zoom);
        let node_rect = Rect::from_min_size(min, scaled_size);

        let node_resp = ui.interact(
            node_rect,
            egui::Id::unique(("comfy_node", node.id)),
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

        let footer_text = match node.kind {
            StudioNodeKind::KSampler => format!(
                "{} steps | CFG {} | {} / {}",
                state.image_studio.steps,
                state.image_studio.cfg_scale,
                state.image_studio.sampler,
                state.image_studio.scheduler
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

        let hover_timing = node
            .last_ms
            .map(|ms| format!("\nLast run: {ms:.1} ms"))
            .unwrap_or_default();
        let hover_state = if is_bypassed { " (MUTED)" } else { "" };
        node_resp.clone().on_hover_text(format!(
            "{}{}\n{}{}\nRight-click to Mute, Disconnect, Duplicate, or Delete",
            node.title, hover_state, footer_text, hover_timing
        ));

        node_resp.context_menu(|ui| {
            ui.strong(&node.title);
            ui.separator();
            let mute_label = if is_bypassed {
                "🔊 Unmute / Enable Node"
            } else {
                "🔇 Mute / Bypass Node"
            };
            if ui.button(mute_label).clicked() {
                with_profile_store(|store| {
                    if let Some(pos) = store.bypassed_nodes.iter().position(|&id| id == node.id) {
                        store.bypassed_nodes.remove(pos);
                    } else {
                        store.bypassed_nodes.push(node.id);
                    }
                    save_profile_store_to_disk(store);
                });
                if node.kind == StudioNodeKind::ZigmaLlmExpander {
                    state.image_studio.use_llm_expander = is_bypassed;
                    if !is_bypassed {
                        state.image_studio.expanded_prompt.clear();
                    }
                }
                ui.close();
            }
            if ui.button("🔌 Disconnect All Wires").clicked() {
                state
                    .image_studio
                    .edges
                    .retain(|e| e.from_node != node.id && e.to_node != node.id);
                ui.close();
            }
            if ui.button("⧉ Duplicate Node").clicked() {
                node_to_clone = Some((node.kind, [node.pos[0] + 28.0, node.pos[1] + 28.0]));
                ui.close();
            }
            if ui
                .button(RichText::new("🗑 Delete Node").color(Color32::from_rgb(245, 110, 110)))
                .clicked()
            {
                node_to_delete = Some(node.id);
                ui.close();
            }
        });

        let is_selected = state.image_studio.selected_node == Some(node.id);
        let is_executing = state.image_studio.active_execution_node == Some(node.id);

        let corner = (6.0 * zoom).max(3.0);
        let body_color = if is_bypassed {
            Color32::from_rgba_unmultiplied(24, 26, 32, 160)
        } else {
            Color32::from_rgb(30, 33, 41)
        };
        painter.rect_filled(node_rect, corner, body_color);
        let header_h = 24.0 * zoom;
        let header_rect = Rect::from_min_size(node_rect.min, Vec2::new(scaled_size.x, header_h));
        let hdr_color = if is_bypassed {
            Color32::from_rgb(55, 58, 66)
        } else {
            node_header_color(node.kind)
        };
        painter.rect_filled(header_rect, corner, hdr_color);

        let border_stroke = if is_executing {
            Stroke::new(2.5_f32, Color32::from_rgb(90, 240, 150))
        } else if is_selected {
            Stroke::new(1.8_f32, Color32::from_rgb(110, 185, 255))
        } else {
            Stroke::new(1.0_f32, Color32::from_rgb(62, 68, 82))
        };
        painter.rect_stroke(node_rect, corner, border_stroke, egui::StrokeKind::Inside);

        let node_clip = node_rect.shrink2(Vec2::new(3.0 * zoom, 0.0)).intersect(rect);
        let node_painter = ui.painter_at(node_clip);

        let raw_title = if is_bypassed {
            format!("🔇 {}", node.title)
        } else {
            node.title.clone()
        };
        let title_font_px = (11.5 * zoom).clamp(8.0, 14.0);
        let timing_reserve = if node.last_ms.is_some() {
            42.0 * zoom
        } else {
            0.0
        };
        let title_avail_w = (node_rect.width() - 16.0 * zoom - timing_reserve).max(18.0);
        let max_title_chars = ((title_avail_w / (title_font_px * 0.56)).floor() as usize).max(4);
        let display_title = truncate_with_ellipsis(&raw_title, max_title_chars);

        node_painter.text(
            Pos2::new(header_rect.left() + 8.0 * zoom, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            display_title,
            egui::FontId::proportional(title_font_px),
            if is_bypassed {
                Color32::GRAY
            } else {
                Color32::WHITE
            },
        );

        if let Some(ms) = node.last_ms {
            let pill_text = format!("{ms:.0}ms");
            node_painter.text(
                Pos2::new(header_rect.right() - 6.0 * zoom, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                pill_text,
                egui::FontId::monospace((9.8 * zoom).clamp(7.2, 12.0)),
                Color32::from_rgb(140, 235, 165),
            );
        }

        let port_r = (5.0 * zoom).clamp(3.0, 6.5);
        let port_font = egui::FontId::monospace((10.0 * zoom).clamp(7.0, 12.0));

        // Input ports (left edge)
        for (in_idx, port) in node.inputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.left(),
                node_rect.top() + (44.0 + in_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            node_painter.text(
                Pos2::new(p_pos.x + 8.5 * zoom, p_pos.y),
                egui::Align2::LEFT_CENTER,
                &port.name,
                port_font.clone(),
                Color32::from_rgb(200, 205, 215),
            );

            let in_rect = Rect::from_center_size(p_pos, Vec2::splat(14.0 * zoom));
            let in_resp = ui.interact(
                in_rect,
                egui::Id::unique(("comfy_in_port", node.id, in_idx)),
                Sense::click(),
            );
            if in_resp.secondary_clicked() {
                state
                    .image_studio
                    .edges
                    .retain(|e| !(e.to_node == node.id && e.to_input == in_idx));
            }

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
            node_painter.text(
                Pos2::new(p_pos.x - 8.5 * zoom, p_pos.y),
                egui::Align2::RIGHT_CENTER,
                &port.name,
                port_font.clone(),
                p_color,
            );

            let port_rect = Rect::from_center_size(p_pos, Vec2::splat(15.0 * zoom));
            let port_resp = ui.interact(
                port_rect,
                egui::Id::unique(("comfy_out_port", node.id, out_idx)),
                Sense::drag(),
            );
            if port_resp.drag_started() {
                state.image_studio.dragging_link_from = Some((node.id, out_idx, port.port_type));
            }
        }

        let footer_font_px = (9.5 * zoom).clamp(6.8, 11.5);
        let footer_avail_w = (node_rect.width() - 16.0 * zoom).max(16.0);
        let max_footer_chars = ((footer_avail_w / (footer_font_px * 0.62)).floor() as usize).max(4);
        let display_footer = truncate_with_ellipsis(&footer_text, max_footer_chars);
        node_painter.text(
            Pos2::new(
                node_rect.left() + 8.0 * zoom,
                node_rect.bottom() - 10.0 * zoom,
            ),
            egui::Align2::LEFT_CENTER,
            display_footer,
            egui::FontId::monospace(footer_font_px),
            Color32::from_rgb(135, 165, 200),
        );
    }

    if let Some(cid) = clicked_node {
        state.image_studio.selected_node = Some(cid);
    }
    if let Some((kind, pos)) = node_to_clone {
        spawn_studio_node(state, kind, pos);
    }
    if let Some(del_id) = node_to_delete {
        remove_studio_node(state, del_id);
    }

    if !ui.ctx().egui_wants_keyboard_input() && ui.input(|i| i.key_pressed(Key::Delete)) {
        if let Some(sel_id) = state.image_studio.selected_node {
            remove_studio_node(state, sel_id);
        }
    }

    // 4. Draw In-Flight Dragged Wire
    if let Some((from_node, from_out, pt)) = state.image_studio.dragging_link_from {
        if let (Some(p1), Some(p2)) = (
            output_port_pos(&state.image_studio.nodes, from_node, from_out),
            pointer_pos,
        ) {
            draw_cubic_wire(&painter, p1, p2, port_color(pt), (2.5 * zoom).max(1.5));
        }
        if ui.input(|i| i.pointer.any_released()) {
            state.image_studio.dragging_link_from = None;
        }
    }

    // Dedicated footer hint bar below the canvas so it never collides with bottom nodes.
    ui.add_space(2.0);
    egui::Frame::new()
        .fill(Color32::from_rgb(20, 22, 28))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 48, 60)))
        .inner_margin(egui::Margin::symmetric(8, 4))
        .corner_radius(egui::CornerRadius::same(4))
        .show(ui, |ui| {
            let hint_w = ui.available_width().max(200.0);
            ui.set_width(hint_w);
            ui.set_max_width(hint_w);
            ui.add(
                egui::Label::new(
                    RichText::new(
                        "Drag nodes • Drag output ports to wire • Right-click node/canvas to Add/Mute/Delete • Right-click input port to unplug",
                    )
                    .small()
                    .color(Color32::from_rgb(135, 145, 162)),
                )
                .wrap(),
            );
        });
}

fn truncate_with_ellipsis(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let truncated: String = text.chars().take(keep).collect();
    format!("{truncated}…")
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
