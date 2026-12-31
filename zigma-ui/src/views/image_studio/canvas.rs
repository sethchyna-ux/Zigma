use super::add_node_palette_items;
use super::profiles::{save_profile_store_to_disk, with_profile_store};
use crate::image_graph::{
    default_params_for_kind, effective_exec_mode, group_nodes_into_compound,
    min_node_height_for_layout, preview_utility_node_output, ungroup_compound_node,
    validate_edge_connection, NodeExecMode, NodeLifecycleState,
};
use crate::state::{GraphEdge, GraphPort, PortType, StudioNode, StudioNodeKind, UiState};
use crate::theme::palette;
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use std::collections::HashSet;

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
        StudioNodeKind::FloatConstant => [175.0, 84.0],
        StudioNodeKind::IntConstant => [175.0, 84.0],
        StudioNodeKind::MathExpression => [200.0, 102.0],
        StudioNodeKind::CurveMapper => [195.0, 94.0],
        StudioNodeKind::XyParamSweep => [210.0, 104.0],
        StudioNodeKind::CompoundSubgraph => [225.0, 118.0],
        StudioNodeKind::CustomWgsl => [215.0, 108.0],
        StudioNodeKind::LtxDitLoader => [210.0, 104.0],
        StudioNodeKind::LtxI2vSampler => [220.0, 148.0],
        StudioNodeKind::LtxVaeDecode => [205.0, 102.0],
        StudioNodeKind::StageToLoraDataset => [215.0, 102.0],
        StudioNodeKind::McpToolNode => [220.0, 112.0],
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

pub(super) fn find_non_overlapping_spawn_pos(nodes: &[StudioNode], new_size: [f32; 2]) -> [f32; 2] {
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
            candidates.push([
                n.pos[0].max(10.0),
                (n.pos[1] - new_size[1] - 22.0).max(10.0),
            ]);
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

    if kind == StudioNodeKind::McpToolNode {
        let def = zigma_core::mcp::protocol::McpToolDefinition::new(
            "prompt_enhancer",
            "Governed MCP prompt enrichment & metadata tool",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "style_weight": { "type": "number" }
                }
            }),
        );
        let node = crate::image_graph::mcp_tool_definition_to_node(next_id, &def, world_pos);
        state.image_studio.nodes.push(node);
        state.image_studio.selected_node = Some(next_id);
        return next_id;
    }

    let (title, size, inputs, outputs, badge) = match kind {
        StudioNodeKind::CheckpointLoader => (
            "Load Safetensors Checkpoint",
            [205.0, 118.0],
            vec![],
            vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("CLIP", PortType::Clip),
                GraphPort::static_port("VAE", PortType::Vae),
            ],
            "VRAM Tier 1 (Auto-Fit)",
        ),
        StudioNodeKind::LoraPatcher => (
            "LoRA Adapter Patcher",
            [190.0, 100.0],
            vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("clip", PortType::Clip),
            ],
            vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("CLIP", PortType::Clip),
            ],
            "Dynamic / Static",
        ),
        StudioNodeKind::ZigmaLlmExpander => (
            "Zigma LLM Prompt Expander",
            [205.0, 92.0],
            vec![],
            vec![GraphPort::static_port("STRING", PortType::PromptText)],
            "Prompt expansion (local or remote)",
        ),
        StudioNodeKind::ClipTextEncodePos => (
            "CLIP Text Encode (+)",
            [185.0, 96.0],
            vec![
                GraphPort::static_port("clip", PortType::Clip),
                GraphPort::static_port("text", PortType::PromptText),
            ],
            vec![GraphPort::static_port(
                "CONDITIONING",
                PortType::Conditioning,
            )],
            "Conditioning stage (planned by target)",
        ),
        StudioNodeKind::ClipTextEncodeNeg => (
            "CLIP Text Encode (-)",
            [185.0, 90.0],
            vec![GraphPort::static_port("clip", PortType::Clip)],
            vec![GraphPort::static_port(
                "CONDITIONING",
                PortType::Conditioning,
            )],
            "Conditioning stage (planned by target)",
        ),
        StudioNodeKind::EmptyLatentImage => (
            "Empty Latent Image",
            [175.0, 84.0],
            vec![],
            vec![GraphPort::static_port("LATENT", PortType::Latent)],
            "Latent Allocator",
        ),
        StudioNodeKind::LoadI2vImage => (
            "I2V Source Image -> Video Latent",
            [215.0, 92.0],
            vec![],
            vec![GraphPort::static_port("LATENT", PortType::Latent)],
            "Frame 0 Anchor + 16f Latent",
        ),
        StudioNodeKind::MotionModuleLoader => (
            "Motion Module (AnimateDiff / SVD)",
            [215.0, 102.0],
            vec![GraphPort::static_port("model", PortType::Model)],
            vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("MOTION", PortType::MotionModule),
            ],
            "Temporal stage (capability-dependent)",
        ),
        StudioNodeKind::KSampler => (
            "KSampler (CubeCL/WGPU)",
            [210.0, 140.0],
            vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("positive", PortType::Conditioning),
                GraphPort::static_port("negative", PortType::Conditioning),
                GraphPort::static_port("latent_image", PortType::Latent),
            ],
            vec![GraphPort::static_port("LATENT", PortType::Latent)],
            "Auto-fit execution stage",
        ),
        StudioNodeKind::VaeDecode => (
            "VAE Decode (Tiled FP32)",
            [185.0, 96.0],
            vec![
                GraphPort::static_port("samples", PortType::Latent),
                GraphPort::static_port("vae", PortType::Vae),
            ],
            vec![GraphPort::static_port("IMAGE", PortType::Image)],
            "Tiled decode (planned by target)",
        ),
        StudioNodeKind::SavePreviewImage => (
            "Preview & SQLite Save",
            [185.0, 88.0],
            vec![GraphPort::static_port("images", PortType::Image)],
            vec![],
            ".zigma/outputs/*.png",
        ),
        StudioNodeKind::VideoCombineSave => (
            "Video Combine (GIF / MP4)",
            [205.0, 92.0],
            vec![GraphPort::static_port("images", PortType::Image)],
            vec![],
            ".zigma/outputs/*.gif + .mp4",
        ),
        StudioNodeKind::FloatConstant => (
            "Float Constant",
            [175.0, 84.0],
            vec![],
            vec![GraphPort::static_port("FLOAT", PortType::Float)],
            "Scalar generator",
        ),
        StudioNodeKind::IntConstant => (
            "Int Constant",
            [175.0, 84.0],
            vec![],
            vec![GraphPort::static_port("INT", PortType::Int)],
            "Integer generator",
        ),
        StudioNodeKind::MathExpression => (
            "Math Expression",
            [200.0, 102.0],
            vec![
                GraphPort::static_port("a", PortType::Float),
                GraphPort::static_port("b", PortType::Float),
            ],
            vec![GraphPort::static_port("VALUE", PortType::Float)],
            "a + b",
        ),
        StudioNodeKind::CurveMapper => (
            "Curve Mapper",
            [195.0, 94.0],
            vec![GraphPort::static_port("x", PortType::Float)],
            vec![GraphPort::static_port("VALUE", PortType::Float)],
            "Remap / easing",
        ),
        StudioNodeKind::XyParamSweep => (
            "XY Parameter Grid Sweep",
            [210.0, 104.0],
            vec![],
            vec![
                GraphPort::static_port("X", PortType::Float),
                GraphPort::static_port("Y", PortType::Float),
            ],
            "Cartesian sweep",
        ),
        StudioNodeKind::CompoundSubgraph => (
            "Compound Subgraph",
            [225.0, 118.0],
            vec![],
            vec![],
            "Subgraph (0 nodes)",
        ),
        StudioNodeKind::CustomWgsl => (
            "Custom WGSL Compute Shader",
            [215.0, 108.0],
            vec![
                GraphPort::static_port("image", PortType::Image),
                GraphPort::static_port("mask", PortType::Mask),
            ],
            vec![GraphPort::static_port("IMAGE", PortType::Image)],
            "WGSL GPU Kernel",
        ),
        StudioNodeKind::LtxDitLoader => (
            "LTX-Video 2B DiT Loader",
            [210.0, 104.0],
            vec![],
            vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("VAE", PortType::Vae),
            ],
            "3D-RoPE Flow-Match DiT",
        ),
        StudioNodeKind::LtxI2vSampler => (
            "LTX Image-to-Video Sampler",
            [220.0, 148.0],
            vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("positive", PortType::Conditioning),
                GraphPort::static_port("negative", PortType::Conditioning),
                GraphPort::static_port("hero_image", PortType::Image),
                GraphPort::static_port("latent_image", PortType::Latent),
            ],
            vec![GraphPort::static_port("LATENT", PortType::Latent)],
            "In-memory Hero -> Video",
        ),
        StudioNodeKind::LtxVaeDecode => (
            "LTX 3D Causal VAE Decode",
            [205.0, 102.0],
            vec![
                GraphPort::static_port("samples", PortType::Latent),
                GraphPort::static_port("vae", PortType::Vae),
            ],
            vec![GraphPort::static_port("VIDEO", PortType::VideoFrames)],
            "8x Temporal / 32x Spatial",
        ),
        StudioNodeKind::StageToLoraDataset => (
            "Stage to LoRA Dataset",
            [215.0, 102.0],
            vec![GraphPort::static_port("images", PortType::Image)],
            vec![GraphPort::static_port("IMAGE", PortType::Image)],
            "Closed-Loop LoRA Sink",
        ),
        StudioNodeKind::McpToolNode => (
            "MCP Governed Tool",
            [220.0, 112.0],
            vec![],
            vec![
                GraphPort::static_port("TEXT", PortType::Text),
                GraphPort::static_port("JSON", PortType::Json),
            ],
            "MCP + Breaker + PII Guard",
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
        exec_mode: NodeExecMode::Active,
        custom_color: None,
        target_device: String::new(),
        params: default_params_for_kind(kind),
        show_thumbnail: false,
        subgraph: (kind == StudioNodeKind::CompoundSubgraph)
            .then(crate::image_graph::CompoundSubgraphData::default),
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
        PortType::Model => palette::VIOLET,
        PortType::Clip => palette::AMBER,
        PortType::Vae => palette::CORAL,
        PortType::Conditioning => Color32::from_rgb(180, 140, 255),
        PortType::Latent => palette::CYAN,
        PortType::Image => palette::CYAN,
        PortType::Mask => Color32::from_rgb(245, 245, 250),
        PortType::PromptText | PortType::Text => palette::EMERALD,
        PortType::MotionCtrl | PortType::MotionModule => palette::AMBER,
        PortType::VideoFrames => Color32::from_rgb(90, 210, 255),
        PortType::LoraStack => Color32::from_rgb(215, 130, 255),
        PortType::Float => Color32::from_rgb(125, 235, 215),
        PortType::Int => Color32::from_rgb(115, 185, 255),
        PortType::Bool => Color32::from_rgb(255, 165, 110),
        PortType::Json => Color32::from_rgb(225, 200, 120),
    }
}

fn node_header_color(node: &StudioNode) -> Color32 {
    if let Some([r, g, b]) = node.custom_color {
        return Color32::from_rgb(r, g, b);
    }
    match node.kind {
        StudioNodeKind::CheckpointLoader
        | StudioNodeKind::LoraPatcher
        | StudioNodeKind::MotionModuleLoader
        | StudioNodeKind::ClipTextEncodePos
        | StudioNodeKind::ClipTextEncodeNeg
        | StudioNodeKind::ZigmaLlmExpander
        | StudioNodeKind::EmptyLatentImage
        | StudioNodeKind::LoadI2vImage => palette::VIOLET_DIM,
        StudioNodeKind::KSampler => palette::CYAN_DIM,
        StudioNodeKind::VaeDecode
        | StudioNodeKind::SavePreviewImage
        | StudioNodeKind::VideoCombineSave => palette::EMERALD_FILL,
        StudioNodeKind::FloatConstant
        | StudioNodeKind::IntConstant
        | StudioNodeKind::MathExpression
        | StudioNodeKind::CurveMapper
        | StudioNodeKind::XyParamSweep => Color32::from_rgb(74, 56, 30),
        StudioNodeKind::CompoundSubgraph => Color32::from_rgb(56, 48, 108),
        StudioNodeKind::CustomWgsl => Color32::from_rgb(20, 82, 102),
        StudioNodeKind::LtxDitLoader
        | StudioNodeKind::LtxI2vSampler
        | StudioNodeKind::LtxVaeDecode => Color32::from_rgb(42, 66, 128),
        StudioNodeKind::StageToLoraDataset => Color32::from_rgb(30, 96, 74),
        StudioNodeKind::McpToolNode => Color32::from_rgb(46, 72, 108),
    }
}

fn resolve_subgraph_breadcrumbs(
    root_nodes: &[StudioNode],
    nav_stack: &[usize],
) -> Vec<(Option<usize>, String)> {
    let mut crumbs = vec![(None, "Root Graph".to_string())];
    let mut cur_nodes = root_nodes;
    for &sg_id in nav_stack {
        if let Some(node) = cur_nodes
            .iter()
            .find(|n| n.id == sg_id && n.kind == StudioNodeKind::CompoundSubgraph)
        {
            crumbs.push((Some(sg_id), node.title.clone()));
            if let Some(ref sg) = node.subgraph {
                cur_nodes = &sg.inner_nodes;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    crumbs
}

pub(super) fn draw_comfy_node_canvas(
    ui: &mut egui::Ui,
    state: &mut UiState,
    height: f32,
    preview_texture: Option<&egui::TextureHandle>,
) {
    if !state.image_studio.subgraph_nav_stack.is_empty() {
        let crumbs = resolve_subgraph_breadcrumbs(
            &state.image_studio.nodes,
            &state.image_studio.subgraph_nav_stack,
        );
        let mut truncate_to: Option<usize> = None;
        egui::Frame::new()
            .fill(palette::BG_CARD)
            .stroke(Stroke::new(1.0_f32, palette::VIOLET))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .corner_radius(egui::CornerRadius::same(4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("📦 Subgraph:")
                            .small()
                            .strong()
                            .color(palette::CYAN),
                    );
                    for (idx, (_, label)) in crumbs.iter().enumerate() {
                        if idx > 0 {
                            ui.label(RichText::new("›").small().color(palette::TEXT_MUTED));
                        }
                        if ui.small_button(label).clicked() {
                            truncate_to = Some(idx);
                        }
                    }
                    ui.separator();
                    if ui.small_button("⬅ Exit Subgraph").clicked() {
                        truncate_to = Some(0);
                    }
                });
            });
        if let Some(depth) = truncate_to {
            state.image_studio.subgraph_nav_stack.truncate(depth);
            state.image_studio.needs_auto_fit = true;
        }
        ui.add_space(3.0);
    }
    let (rect, canvas_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        Sense::click_and_drag(),
    );
    let last_size_id = egui::Id::unique("image_studio_last_canvas_size");
    let prev_size = ui.ctx().data(|d| d.get_temp::<[f32; 2]>(last_size_id));
    let resized = prev_size
        .is_none_or(|[pw, ph]| (pw - rect.width()).abs() > 8.0 || (ph - rect.height()).abs() > 8.0);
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

    // 1. Obsidian Blueprint Background + Scaled Dot Grid
    painter.rect_filled(rect, 8.0, palette::BG_WELL);
    painter.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0_f32, palette::BORDER_SUBTLE),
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
                Color32::from_rgb(22, 30, 44),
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
    let bypassed_set: HashSet<usize> = bypassed_snapshot.iter().copied().collect();
    let nodes_snapshot_for_eval = state.image_studio.nodes.clone();
    let edges_snapshot_for_eval = state.image_studio.edges.clone();
    let mut clicked_node: Option<(usize, bool)> = None;
    let mut double_clicked_compound: Option<usize> = None;
    let mut node_to_delete = None;
    let mut node_to_clone = None;
    let mut node_mode_change: Option<(usize, NodeExecMode)> = None;
    let mut node_thumb_toggle: Option<usize> = None;
    let mut trigger_group_selected = false;
    let mut compound_to_ungroup: Option<usize> = None;

    for idx in 0..state.image_studio.nodes.len() {
        let node = state.image_studio.nodes[idx].clone();
        let exec_mode = effective_exec_mode(&node, &bypassed_set);
        let is_bypassed = exec_mode == NodeExecMode::Bypass;
        let is_muted = exec_mode == NodeExecMode::Mute;
        let eff_h = node.size[1].max(min_node_height_for_layout(&node));
        let min = Pos2::new(
            rect.left() + pan.x + node.pos[0] * zoom,
            rect.top() + pan.y + node.pos[1] * zoom,
        );
        let scaled_size = Vec2::new(node.size[0] * zoom, eff_h * zoom);
        let node_rect = Rect::from_min_size(min, scaled_size);

        let node_resp = ui.interact(
            node_rect,
            egui::Id::unique(("comfy_node", node.id)),
            Sense::click_and_drag(),
        );

        if node_resp.double_clicked() && node.kind == StudioNodeKind::CompoundSubgraph {
            double_clicked_compound = Some(node.id);
        } else if node_resp.clicked() || node_resp.drag_started() {
            let shift = ui.input(|i| i.modifiers.shift);
            clicked_node = Some((node.id, shift));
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
            StudioNodeKind::CompoundSubgraph => {
                if let Some(ref sg) = node.subgraph {
                    format!(
                        "📦 {} nodes • v{} (double-click)",
                        sg.inner_nodes.len(),
                        sg.schema_version
                    )
                } else {
                    "📦 Empty Subgraph".into()
                }
            }
            kind if kind.is_utility() => preview_utility_node_output(
                &nodes_snapshot_for_eval,
                &edges_snapshot_for_eval,
                &bypassed_snapshot,
                node.id,
            ),
            _ => node.placement_badge.clone(),
        };

        let hover_timing = node
            .last_ms
            .map(|ms| format!("\nLast run: {ms:.1} ms"))
            .unwrap_or_default();
        let hover_state = match exec_mode {
            NodeExecMode::Active => "",
            NodeExecMode::Bypass => " (BYPASSED)",
            NodeExecMode::Mute => " (MUTED)",
        };
        let hover_device = if !node.target_device.trim().is_empty()
            && !node.target_device.eq_ignore_ascii_case("auto")
        {
            format!("\nTarget device: {}", node.target_device)
        } else {
            String::new()
        };
        node_resp.clone().on_hover_text(format!(
            "{}{}\n{}{}{}\nRight-click for Active/Bypass/Mute, Thumbnail, Disconnect, Duplicate, or Delete",
            node.title, hover_state, footer_text, hover_device, hover_timing
        ));

        node_resp.context_menu(|ui| {
            ui.strong(&node.title);
            ui.separator();
            if ui
                .selectable_label(exec_mode == NodeExecMode::Active, "▶ Active")
                .clicked()
            {
                node_mode_change = Some((node.id, NodeExecMode::Active));
                ui.close();
            }
            if ui
                .selectable_label(exec_mode == NodeExecMode::Bypass, "⏭ Bypass (Passthrough)")
                .clicked()
            {
                node_mode_change = Some((node.id, NodeExecMode::Bypass));
                ui.close();
            }
            if ui
                .selectable_label(exec_mode == NodeExecMode::Mute, "🔇 Mute (Silence)")
                .clicked()
            {
                node_mode_change = Some((node.id, NodeExecMode::Mute));
                ui.close();
            }
            if node.kind.supports_inline_thumbnail() {
                ui.separator();
                let thumb_label = if node.show_thumbnail {
                    "🖼 Hide 128px Thumbnail"
                } else {
                    "🖼 Show 128px Thumbnail"
                };
                if ui.button(thumb_label).clicked() {
                    node_thumb_toggle = Some(node.id);
                    ui.close();
                }
            }
            if state.image_studio.selected_nodes.len() >= 2 {
                ui.separator();
                if ui
                    .button(format!(
                        "📦 Group {} Selected into Compound",
                        state.image_studio.selected_nodes.len()
                    ))
                    .clicked()
                {
                    trigger_group_selected = true;
                    ui.close();
                }
            }
            if node.kind == StudioNodeKind::CompoundSubgraph {
                ui.separator();
                if ui.button("🔎 Inspect / Step Inside").clicked() {
                    double_clicked_compound = Some(node.id);
                    ui.close();
                }
                if ui.button("📂 Ungroup Compound Node").clicked() {
                    compound_to_ungroup = Some(node.id);
                    ui.close();
                }
            }
            ui.separator();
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

        let is_selected = state.image_studio.selected_node == Some(node.id)
            || state.image_studio.selected_nodes.contains(&node.id);
        let is_executing = state.image_studio.active_execution_node == Some(node.id);

        let corner = (6.0 * zoom).max(3.0);
        let body_color = if is_muted {
            Color32::from_rgba_unmultiplied(34, 18, 22, 175)
        } else if is_bypassed {
            Color32::from_rgba_unmultiplied(24, 24, 30, 165)
        } else {
            palette::BG_CARD
        };
        painter.rect_filled(node_rect, corner, body_color);
        let header_h = 24.0 * zoom;
        let header_rect = Rect::from_min_size(node_rect.min, Vec2::new(scaled_size.x, header_h));
        let hdr_color = if is_muted {
            Color32::from_rgb(95, 32, 40)
        } else if is_bypassed {
            Color32::from_rgb(76, 62, 26)
        } else {
            node_header_color(&node)
        };
        painter.rect_filled(header_rect, corner, hdr_color);

        let border_stroke = if is_executing {
            Stroke::new(2.5_f32, palette::EMERALD)
        } else if is_selected {
            Stroke::new(1.8_f32, palette::CYAN)
        } else if is_muted {
            Stroke::new(1.2_f32, palette::CORAL)
        } else if is_bypassed {
            Stroke::new(1.2_f32, palette::AMBER)
        } else {
            Stroke::new(1.0_f32, palette::BORDER_STRONG)
        };
        painter.rect_stroke(node_rect, corner, border_stroke, egui::StrokeKind::Inside);

        let node_clip = node_rect
            .shrink2(Vec2::new(3.0 * zoom, 0.0))
            .intersect(rect);
        let node_painter = ui.painter_at(node_clip);

        let mode_prefix = match exec_mode {
            NodeExecMode::Active => "",
            NodeExecMode::Bypass => "⏭ ",
            NodeExecMode::Mute => "🔇 ",
        };
        let raw_title = format!("{mode_prefix}{}", node.title);
        let title_font_px = (11.5 * zoom).clamp(8.0, 14.0);
        let mut right_cursor = header_rect.right() - 6.0 * zoom;

        if let Some(ms) = node.last_ms {
            let pill_text = format!("{ms:.0}ms");
            node_painter.text(
                Pos2::new(right_cursor, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                &pill_text,
                egui::FontId::monospace((9.5 * zoom).clamp(7.0, 11.5)),
                Color32::from_rgb(140, 235, 165),
            );
            right_cursor -= (pill_text.len() as f32 * 6.0 + 6.0) * zoom;
        }

        if node.kind.supports_inline_thumbnail() {
            let thumb_btn_size = Vec2::splat((16.0 * zoom).clamp(11.0, 18.0));
            let thumb_btn_rect = Rect::from_center_size(
                Pos2::new(
                    right_cursor - thumb_btn_size.x * 0.5,
                    header_rect.center().y,
                ),
                thumb_btn_size,
            );
            let thumb_resp = ui.interact(
                thumb_btn_rect,
                egui::Id::unique(("node_thumb_toggle", node.id)),
                Sense::click(),
            );
            if thumb_resp.clicked() {
                node_thumb_toggle = Some(node.id);
            }
            node_painter.text(
                thumb_btn_rect.center(),
                egui::Align2::CENTER_CENTER,
                if node.show_thumbnail { "▾" } else { "🖼" },
                egui::FontId::proportional((10.0 * zoom).clamp(7.5, 12.0)),
                if node.show_thumbnail {
                    palette::CYAN
                } else {
                    Color32::from_rgb(185, 198, 218)
                },
            );
            right_cursor -= thumb_btn_size.x + 4.0 * zoom;
        }

        let lifecycle = state
            .image_studio
            .node_lifecycle
            .get(&node.id)
            .copied()
            .unwrap_or(NodeLifecycleState::Idle);
        let lifecycle_label = lifecycle.badge_label();
        if !lifecycle_label.is_empty() {
            let lc_col = match lifecycle {
                NodeLifecycleState::Running => palette::EMERALD,
                NodeLifecycleState::Cached => palette::CYAN,
                NodeLifecycleState::Queued => palette::TEXT_MUTED,
                NodeLifecycleState::Bypassed => palette::AMBER,
                NodeLifecycleState::Muted | NodeLifecycleState::Error => palette::CORAL,
                NodeLifecycleState::Idle => palette::TEXT_MUTED,
            };
            node_painter.text(
                Pos2::new(right_cursor, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                lifecycle_label,
                egui::FontId::monospace((8.8 * zoom).clamp(6.8, 10.5)),
                lc_col,
            );
            right_cursor -= (lifecycle_label.len() as f32 * 5.6 + 6.0) * zoom;
        }

        let dev_badge = node.target_device.trim();
        if !dev_badge.is_empty() && !dev_badge.eq_ignore_ascii_case("auto") {
            let short_dev = if dev_badge.starts_with("peer:") || dev_badge.starts_with("http") {
                "PEER"
            } else {
                dev_badge
            };
            let badge_txt = short_dev.to_ascii_uppercase();
            node_painter.text(
                Pos2::new(right_cursor, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                &badge_txt,
                egui::FontId::monospace((8.8 * zoom).clamp(6.8, 10.5)),
                palette::CYAN,
            );
            right_cursor -= (badge_txt.len() as f32 * 5.6 + 6.0) * zoom;
        } else if exec_mode != NodeExecMode::Active {
            let badge_txt = if is_muted { "MUTE" } else { "BYPASS" };
            let badge_col = if is_muted {
                palette::CORAL
            } else {
                palette::AMBER
            };
            node_painter.text(
                Pos2::new(right_cursor, header_rect.center().y),
                egui::Align2::RIGHT_CENTER,
                badge_txt,
                egui::FontId::monospace((8.8 * zoom).clamp(6.8, 10.5)),
                badge_col,
            );
            right_cursor -= (badge_txt.len() as f32 * 5.6 + 6.0) * zoom;
        }

        let title_avail_w = (right_cursor - (header_rect.left() + 8.0 * zoom)).max(18.0);
        let max_title_chars = ((title_avail_w / (title_font_px * 0.56)).floor() as usize).max(4);
        let display_title = truncate_with_ellipsis(&raw_title, max_title_chars);

        node_painter.text(
            Pos2::new(header_rect.left() + 8.0 * zoom, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            display_title,
            egui::FontId::proportional(title_font_px),
            if is_muted || is_bypassed {
                Color32::from_rgb(200, 204, 212)
            } else {
                Color32::WHITE
            },
        );

        let port_r = (5.0 * zoom).clamp(3.0, 6.5);
        let port_font = egui::FontId::monospace((10.0 * zoom).clamp(7.0, 12.0));

        // Input ports (left edge)
        for (in_idx, port) in node.inputs.iter().enumerate() {
            let p_pos = Pos2::new(
                node_rect.left(),
                node_rect.top() + (44.0 + in_idx as f32 * 20.0) * zoom,
            );
            let p_color = port_color(port.port_type);
            let is_promoted = port.param_key.is_some();
            if is_promoted {
                painter.circle_stroke(
                    p_pos,
                    port_r + (2.0 * zoom).max(1.2),
                    Stroke::new(1.2_f32, palette::CYAN),
                );
            }
            painter.circle_filled(p_pos, port_r, p_color);
            painter.circle_stroke(p_pos, port_r, Stroke::new(1.0_f32, Color32::BLACK));
            let label = if is_promoted {
                format!("📌 {}", port.name)
            } else {
                port.name.clone()
            };
            node_painter.text(
                Pos2::new(p_pos.x + 8.5 * zoom, p_pos.y),
                egui::Align2::LEFT_CENTER,
                label,
                port_font.clone(),
                if is_promoted {
                    palette::CYAN
                } else {
                    Color32::from_rgb(200, 205, 215)
                },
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
                    if let Some((from_node, from_out, _out_type)) =
                        state.image_studio.dragging_link_from
                    {
                        match validate_edge_connection(
                            &state.image_studio.nodes,
                            &state.image_studio.edges,
                            from_node,
                            from_out,
                            node.id,
                            in_idx,
                        ) {
                            Ok(wire_type) => {
                                state
                                    .image_studio
                                    .edges
                                    .retain(|e| !(e.to_node == node.id && e.to_input == in_idx));
                                state.image_studio.edges.push(GraphEdge {
                                    from_node,
                                    from_output: from_out,
                                    to_node: node.id,
                                    to_input: in_idx,
                                    port_type: wire_type,
                                });
                            }
                            Err(err) => {
                                state.image_studio.status_line = format!("Wire rejected: {err}");
                            }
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

        // Collapsible 128px inline output thumbnail
        if node.show_thumbnail && node.kind.supports_inline_thumbnail() {
            let port_rows = node.inputs.len().max(node.outputs.len());
            let thumb_top = node_rect.top() + (44.0 + port_rows as f32 * 20.0 + 4.0) * zoom;
            let thumb_dim = (128.0 * zoom)
                .min(node_rect.width() - 16.0 * zoom)
                .max(24.0);
            let thumb_rect = Rect::from_min_size(
                Pos2::new(node_rect.center().x - thumb_dim * 0.5, thumb_top),
                Vec2::splat(thumb_dim),
            );
            node_painter.rect_filled(thumb_rect, 4.0, palette::BG_WELL);
            if let Some(tex) = preview_texture {
                let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
                node_painter.image(tex.id(), thumb_rect, uv, Color32::WHITE);
            } else {
                node_painter.text(
                    thumb_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "No output",
                    egui::FontId::monospace((9.0 * zoom).clamp(7.0, 11.0)),
                    palette::TEXT_MUTED,
                );
            }
            node_painter.rect_stroke(
                thumb_rect,
                4.0,
                Stroke::new(1.0_f32, palette::BORDER_SUBTLE),
                egui::StrokeKind::Inside,
            );
        }

        let vram_est_mib = state
            .image_studio
            .node_vram_mib
            .get(&node.id)
            .copied()
            .unwrap_or(0.0);
        let vram_badge_text = if vram_est_mib >= 1024.0 {
            Some(format!("{:.1}G", vram_est_mib / 1024.0))
        } else if vram_est_mib >= 16.0 {
            Some(format!("{:.0}M", vram_est_mib))
        } else {
            None
        };
        let footer_font_px = (9.5 * zoom).clamp(6.8, 11.5);
        let vram_reserve = if vram_badge_text.is_some() {
            42.0 * zoom
        } else {
            0.0
        };
        let footer_avail_w = (node_rect.width() - 16.0 * zoom - vram_reserve).max(16.0);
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
        if let Some(vram_txt) = vram_badge_text {
            node_painter.text(
                Pos2::new(
                    node_rect.right() - 8.0 * zoom,
                    node_rect.bottom() - 10.0 * zoom,
                ),
                egui::Align2::RIGHT_CENTER,
                vram_txt,
                egui::FontId::monospace((8.8 * zoom).clamp(6.8, 10.5)),
                palette::AMBER,
            );
        }
    }

    if let Some((nid, mode)) = node_mode_change {
        if let Some(node) = state.image_studio.nodes.iter_mut().find(|n| n.id == nid) {
            node.exec_mode = mode;
            if node.kind == StudioNodeKind::ZigmaLlmExpander {
                state.image_studio.use_llm_expander = mode == NodeExecMode::Active;
                if mode != NodeExecMode::Active {
                    state.image_studio.expanded_prompt.clear();
                }
            }
        }
        with_profile_store(|store| {
            store.bypassed_nodes.retain(|&id| id != nid);
            if mode == NodeExecMode::Bypass {
                store.bypassed_nodes.push(nid);
            }
            save_profile_store_to_disk(store);
        });
    }
    if let Some(nid) = node_thumb_toggle {
        if let Some(node) = state.image_studio.nodes.iter_mut().find(|n| n.id == nid) {
            node.show_thumbnail = !node.show_thumbnail;
            node.size[1] = min_node_height_for_layout(node).max(default_node_size(node.kind)[1]);
        }
    }

    if let Some((cid, shift)) = clicked_node {
        state.image_studio.selected_node = Some(cid);
        if shift {
            if let Some(pos) = state
                .image_studio
                .selected_nodes
                .iter()
                .position(|&id| id == cid)
            {
                state.image_studio.selected_nodes.remove(pos);
            } else {
                state.image_studio.selected_nodes.push(cid);
            }
        } else {
            state.image_studio.selected_nodes = vec![cid];
        }
    }
    if let Some(sg_id) = double_clicked_compound {
        state.image_studio.subgraph_nav_stack.push(sg_id);
        state.image_studio.selected_node = Some(sg_id);
        state.image_studio.status_line = format!(
            "Inspecting Compound Subgraph #{sg_id} — use Breadcrumb bar or Ungroup to edit internals"
        );
    }
    if trigger_group_selected {
        let sel = state.image_studio.selected_nodes.clone();
        match group_nodes_into_compound(
            &mut state.image_studio.nodes,
            &mut state.image_studio.edges,
            &sel,
            "Compound Group",
        ) {
            Ok(cid) => {
                state.image_studio.selected_node = Some(cid);
                state.image_studio.selected_nodes = vec![cid];
                state.image_studio.needs_auto_fit = true;
                state.image_studio.status_line =
                    format!("Grouped {} nodes into Compound Subgraph #{cid}", sel.len());
            }
            Err(err) => {
                state.image_studio.status_line = format!("Group failed: {err}");
            }
        }
    }
    if let Some(cid) = compound_to_ungroup {
        match ungroup_compound_node(
            &mut state.image_studio.nodes,
            &mut state.image_studio.edges,
            cid,
        ) {
            Ok(restored) => {
                state.image_studio.selected_nodes = restored.clone();
                state.image_studio.selected_node = restored.first().copied();
                state.image_studio.needs_auto_fit = true;
                state.image_studio.status_line = format!(
                    "Ungrouped Compound #{cid} ({} nodes restored)",
                    restored.len()
                );
            }
            Err(err) => {
                state.image_studio.status_line = format!("Ungroup failed: {err}");
            }
        }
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
