mod canvas;
mod inspector;
mod lora_trainer;
mod profiles;
mod scratch_dit;
mod viewport;

#[allow(unused_imports)]
pub use canvas::{remove_studio_node, spawn_studio_node};
#[allow(unused_imports)]
pub use profiles::{
    apply_profile_to_state, capture_profile_from_state, load_learned_feedback,
    record_generation_feedback, ImageStudioProfile, LearnedGenerationFeedback, ProfileStore,
};

use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand, ImageWorkflowLaunch};
use crate::state::{
    default_comfy_graph_edges, default_comfy_graph_nodes, default_comfy_video_graph_edges,
    default_comfy_video_graph_nodes, default_ltx_video_graph_edges, default_ltx_video_graph_nodes,
    default_upscale_graph_edges, default_upscale_graph_nodes, StudioNodeKind, UiState,
};
use eframe::egui::{self, Color32, RichText};
use std::path::PathBuf;

pub(super) fn add_node_palette_items() -> [(&'static str, StudioNodeKind); 23] {
    [
        (
            "📦 Load Safetensors Checkpoint",
            StudioNodeKind::CheckpointLoader,
        ),
        ("🧩 LoRA Adapter Patcher", StudioNodeKind::LoraPatcher),
        (
            "🎞 Motion Module (AnimateDiff / Video)",
            StudioNodeKind::MotionModuleLoader,
        ),
        (
            "✨ Zigma LLM Prompt Expander",
            StudioNodeKind::ZigmaLlmExpander,
        ),
        ("🟢 CLIP Text Encode (+)", StudioNodeKind::ClipTextEncodePos),
        ("🔴 CLIP Text Encode (-)", StudioNodeKind::ClipTextEncodeNeg),
        ("🖼 Empty Latent Image", StudioNodeKind::EmptyLatentImage),
        (
            "🎬 Load Source Image (2D Motion Anchor)",
            StudioNodeKind::LoadI2vImage,
        ),
        ("⚡ KSampler (CubeCL/WGPU)", StudioNodeKind::KSampler),
        ("🎨 VAE Decode (Tiled FP32)", StudioNodeKind::VaeDecode),
        ("🧪 Custom WGSL Shader (GPU)", StudioNodeKind::CustomWgsl),
        ("🚀 LTX-Video 2B DiT Loader", StudioNodeKind::LtxDitLoader),
        (
            "🎥 LTX Image-to-Video Sampler",
            StudioNodeKind::LtxI2vSampler,
        ),
        ("🎞 LTX 3D Causal VAE Decode", StudioNodeKind::LtxVaeDecode),
        (
            "🎓 Stage to LoRA Dataset (Sink)",
            StudioNodeKind::StageToLoraDataset,
        ),
        (
            "🔌 MCP Tools: Governed Tool Node",
            StudioNodeKind::McpToolNode,
        ),
        ("💾 Preview & SQLite Save", StudioNodeKind::SavePreviewImage),
        (
            "🎥 2D Camera Motion Export (GIF / MP4)",
            StudioNodeKind::VideoCombineSave,
        ),
        ("🔢 Float Constant (Utility)", StudioNodeKind::FloatConstant),
        ("🔢 Int Constant (Utility)", StudioNodeKind::IntConstant),
        (
            "ƒx Math Expression (Utility)",
            StudioNodeKind::MathExpression,
        ),
        ("📈 Curve Mapper (Utility)", StudioNodeKind::CurveMapper),
        ("⊞ XY Parameter Grid Sweep", StudioNodeKind::XyParamSweep),
    ]
}

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
    previous_preview_texture: Option<&egui::TextureHandle>,
    lora_preview_texture: Option<&egui::TextureHandle>,
) {
    fill_available_width(ui);
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.image_studio.active_tab,
            "graph".to_string(),
            "🎨 Node Graph",
        );
        ui.selectable_value(
            &mut state.image_studio.active_tab,
            "lora_trainer".to_string(),
            "🎓 LoRA Trainer",
        );
        ui.selectable_value(
            &mut state.image_studio.active_tab,
            "scratch_dit".to_string(),
            "✨ Scratch DiT (No SDXL)",
        );
    });
    ui.separator();

    if state.image_studio.active_tab == "lora_trainer" {
        lora_trainer::draw(ui, state, bridge, lora_preview_texture);
        return;
    }
    if state.image_studio.active_tab == "scratch_dit" {
        scratch_dit::draw(ui, state, bridge);
        return;
    }
    let auto_restore_profile = profiles::with_profile_store(|store| {
        if !store.auto_restored_once {
            store.auto_restored_once = true;
            return store.last_used.clone();
        }
        None
    });
    if let Some(ref last_p) = auto_restore_profile {
        profiles::apply_profile_to_state(state, last_p);
    }

    // --- ROW 1: EXECUTION, NODE GRAPH TOOLS, MODE, ZOOM & HARDWARE TARGET ---
    ui.horizontal_wrapped(|ui| {
        ui.heading("Zigma Node-Graph Image Studio");
        ui.separator();

        let can_queue = !state.image_studio.is_generating;
        let batch_count = profiles::with_profile_store(|s| s.batch_count.max(1));
        let queue_btn = egui::Button::new(
            RichText::new(if state.image_studio.is_generating {
                "⏳ Executing Graph...".to_string()
            } else if batch_count > 1 {
                format!("▶ Queue Prompt ({batch_count}x Batch)")
            } else {
                "▶ Queue Prompt (Execute Graph)".to_string()
            })
            .strong()
            .color(Color32::BLACK),
        )
        .fill(if can_queue {
            Color32::from_rgb(90, 220, 140)
        } else {
            Color32::from_rgb(130, 140, 150)
        });

        if ui
            .add_enabled(can_queue, queue_btn)
            .on_hover_text("Execute the active node graph using the selected local or remote execution target")
            .clicked()
        {
            queue_active_graph(state, bridge);
        }

        profiles::with_profile_store(|store| {
            egui::ComboBox::from_id_salt("img-studio-batch-count")
                .width(56.0)
                .selected_text(format!("{}x", store.batch_count))
                .show_ui(ui, |ui| {
                    for b in [1, 2, 4] {
                        ui.selectable_value(&mut store.batch_count, b, format!("{b}x Batch"));
                    }
                })
                .response
                .on_hover_text("Number of sequential images/videos to render per Queue Prompt click");
        });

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
            .on_hover_text("Immediately cancel the active image/video generation")
            .clicked()
        {
            bridge.send(BridgeCommand::CancelImageWorkflow);
            state.image_studio.is_generating = false;
            state.image_studio.active_execution_node = None;
            state.image_studio.live_preview_png_bytes = None;
            state.image_studio.status_line = "Generation cancelled.".into();
        }

        if ui
            .button("🎲 Random Seed")
            .on_hover_text("Generate a fresh random 64-bit seed")
            .clicked()
        {
            let next_seed = (zigma_core::db::now_ms() as u64) ^ 0x5DEECE66D;
            state.image_studio.seed = (next_seed % 9_999_999_999).to_string();
        }

        egui::ComboBox::from_id_salt("comfy-add-node-palette")
            .selected_text("➕ Add Node")
            .width(122.0)
            .show_ui(ui, |ui| {
                for (label, kind) in add_node_palette_items() {
                    if ui.selectable_label(false, label).clicked() {
                        canvas::spawn_studio_node_staggered(state, kind);
                    }
                }
            });

        if let Some(sel_id) = state.image_studio.selected_node {
            if ui
                .button("⧉ Clone")
                .on_hover_text("Duplicate selected node")
                .clicked()
            {
                if let Some(orig) = state
                    .image_studio
                    .nodes
                    .iter()
                    .find(|n| n.id == sel_id)
                    .cloned()
                {
                    spawn_studio_node(state, orig.kind, [orig.pos[0] + 28.0, orig.pos[1] + 28.0]);
                }
            }
            if ui
                .button(RichText::new("🗑 Delete").color(Color32::from_rgb(245, 110, 110)))
                .on_hover_text("Delete selected node and its connected wires")
                .clicked()
            {
                remove_studio_node(state, sel_id);
            }
        }

        if ui
            .button("🔍 Fit Graph")
            .on_hover_text("Auto-scale and center all nodes to fit the canvas")
            .clicked()
        {
            state.image_studio.needs_auto_fit = true;
        }

        if ui
            .button("↺ Reset Graph")
            .on_hover_text("Restore the default Comfy-style node layout for the active mode")
            .clicked()
        {
            push_graph_undo(state);
            if state.image_studio.workflow_mode == "t2i" {
                state.image_studio.nodes = default_comfy_graph_nodes();
                state.image_studio.edges = default_comfy_graph_edges();
            } else if state.image_studio.workflow_mode == "upscale" {
                state.image_studio.nodes = default_upscale_graph_nodes();
                state.image_studio.edges = default_upscale_graph_edges();
            } else if state.image_studio.workflow_mode == "ltx" {
                state.image_studio.nodes = default_ltx_video_graph_nodes(false);
                state.image_studio.edges = default_ltx_video_graph_edges();
            } else {
                state.image_studio.nodes =
                    default_comfy_video_graph_nodes(state.image_studio.workflow_mode == "i2v");
                state.image_studio.edges = default_comfy_video_graph_edges();
            }
            profiles::with_profile_store(|s| s.bypassed_nodes.clear());
            state.image_studio.needs_auto_fit = true;
            state.image_studio.status_line = format!(
                "Graph ready — {} nodes linked for {} mode.",
                state.image_studio.nodes.len(),
                state.image_studio.workflow_mode.to_uppercase()
            );
            if state.last_error.as_deref().is_some_and(|err| {
                err.starts_with("Image graph error:") || err.contains("LoadI2vImage")
            }) {
                state.last_error = None;
            }
        }

        if ui
            .add_enabled(
                !state.image_studio.graph_undo_stack.is_empty(),
                egui::Button::new("↩"),
            )
            .on_hover_text("Undo last graph change")
            .clicked()
        {
            if let Some((prev_nodes, prev_edges)) = state.image_studio.graph_undo_stack.pop() {
                state.image_studio.graph_redo_stack.push((
                    state.image_studio.nodes.clone(),
                    state.image_studio.edges.clone(),
                ));
                state.image_studio.nodes = prev_nodes;
                state.image_studio.edges = prev_edges;
            }
        }
        if ui
            .add_enabled(
                !state.image_studio.graph_redo_stack.is_empty(),
                egui::Button::new("↪"),
            )
            .on_hover_text("Redo graph change")
            .clicked()
        {
            if let Some((next_nodes, next_edges)) = state.image_studio.graph_redo_stack.pop() {
                state.image_studio.graph_undo_stack.push((
                    state.image_studio.nodes.clone(),
                    state.image_studio.edges.clone(),
                ));
                state.image_studio.nodes = next_nodes;
                state.image_studio.edges = next_edges;
            }
        }
        if ui
            .button("🧹 Free VRAM")
            .on_hover_text("Drop cached GPU diffusion weights and dirty-hash graph artifacts")
            .clicked()
        {
            bridge.send(BridgeCommand::ClearDiffusionCache);
        }
        ui.checkbox(&mut state.image_studio.draft_mode_on_drag, "⚡ Draft on Drag")
            .on_hover_text(
                "While dragging sampling sliders, run a fast low-step half-res draft preview and auto-render full resolution on release",
            );
        if ui
            .selectable_label(state.image_studio.simple_form_mode, "📋 Simple Form")
            .on_hover_text("Toggle between Node Canvas and Simple Form Workbench view")
            .clicked()
        {
            state.image_studio.simple_form_mode = !state.image_studio.simple_form_mode;
        }
        if state.image_studio.selected_nodes.len() >= 2
            && ui
                .small_button(format!("📦 Group ({})", state.image_studio.selected_nodes.len()))
                .on_hover_text("Group Shift-selected nodes into a Compound Subgraph")
                .clicked()
        {
            push_graph_undo(state);
            let sel = state.image_studio.selected_nodes.clone();
            match crate::image_graph::group_nodes_into_compound(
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
                Err(err) => state.image_studio.status_line = format!("Group failed: {err}"),
            }
        }

        ui.separator();
        ui.label("Mode:");
        for (mode_id, mode_label, hover) in [
            ("t2i", "🖼 T2I (Image)", "Stable Diffusion single-image graph"),
            (
                "upscale",
                "🔍 Upscale / Img2Img",
                "Upscale 1.5x-4x via Lanczos3 + Hi-Res Diffusion Detail Refine (Img2Img denoise)",
            ),
            (
                "ltx",
                "🚀 LTX-Video 2B",
                "Native LTX-Video 2B 3D-RoPE Rectified-Flow DiT + T5-XXL GGUF + 3D Causal Video VAE (T2V & I2V)",
            ),
            (
                "t2v",
                "🎬 T2I + 2D Motion",
                "Stable Diffusion keyframe followed by 2D bilinear camera pan/zoom export (or add MotionModuleLoader for neural T2V)",
            ),
            (
                "i2v",
                "🎞 Image -> Video",
                "Animate an existing image file (2D camera motion or neural I2V with MotionModuleLoader)",
            ),
        ] {
            let selected = state.image_studio.workflow_mode == mode_id;
            if ui
                .selectable_label(selected, mode_label)
                .on_hover_text(hover)
                .clicked()
                && !selected
            {
                push_graph_undo(state);
                state.image_studio.workflow_mode = mode_id.into();
                if mode_id == "t2i" {
                    state.image_studio.nodes = default_comfy_graph_nodes();
                    state.image_studio.edges = default_comfy_graph_edges();
                    state.image_studio.denoise = "1.00".into();
                } else if mode_id == "upscale" {
                    state.image_studio.nodes = default_upscale_graph_nodes();
                    state.image_studio.edges = default_upscale_graph_edges();
                    if state.image_studio.denoise.parse::<f32>().unwrap_or(1.0) >= 0.99 {
                        state.image_studio.denoise = "0.35".into();
                    }
                    if state.image_studio.init_image_path.trim().is_empty() {
                        if let Some(ref latest) = state.image_studio.latest_output_path {
                            if latest.ends_with(".png") {
                                state.image_studio.init_image_path = latest.clone();
                            }
                        }
                    }
                } else if mode_id == "ltx" {
                    state.image_studio.nodes = default_ltx_video_graph_nodes(false);
                    state.image_studio.edges = default_ltx_video_graph_edges();
                    state.image_studio.sampler = "flow_match_euler".into();
                    state.image_studio.scheduler = "shifted".into();
                    state.image_studio.width = "512".into();
                    state.image_studio.height = "320".into();
                    state.image_studio.num_frames = "17".into();
                    state.image_studio.fps = "24".into();
                    state.image_studio.cfg_scale = "3.0".into();
                    state.image_studio.steps = "20".into();
                } else {
                    state.image_studio.nodes = default_comfy_video_graph_nodes(mode_id == "i2v");
                    state.image_studio.edges = default_comfy_video_graph_edges();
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
                if state.image_studio.status_line.starts_with("Graph invalid:") {
                    state.image_studio.status_line = format!(
                        "Graph ready — {} nodes linked for {} mode.",
                        state.image_studio.nodes.len(),
                        state.image_studio.workflow_mode.to_uppercase()
                    );
                }
                if state.last_error.as_deref().is_some_and(|err| {
                    err.starts_with("Image graph error:") || err.contains("LoadI2vImage")
                }) {
                    state.last_error = None;
                }
            }
        }

        ui.separator();
        ui.label("Zoom:");
        if ui.small_button("-").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom - 0.08).clamp(0.35, 1.60);
        }
        ui.monospace(format!("{:.0}%", state.image_studio.canvas_zoom * 100.0));
        if ui.small_button("+").clicked() {
            state.image_studio.canvas_zoom =
                (state.image_studio.canvas_zoom + 0.08).clamp(0.35, 1.60);
        }

        ui.separator();
        ui.label("Engine:");
        let prev_engine = state.image_studio.diffusion_engine_mode.clone();
        egui::ComboBox::from_id_salt("img-studio-engine-mode")
            .selected_text(match state.image_studio.diffusion_engine_mode.as_str() {
                "scratch-dit" => "Scratch DiT (No SDXL)",
                _ => "Safetensors (Candle)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.diffusion_engine_mode,
                    "safetensors-candle".into(),
                    "Safetensors (Candle)",
                );
                ui.selectable_value(
                    &mut state.image_studio.diffusion_engine_mode,
                    "scratch-dit".into(),
                    "Scratch DiT (No SDXL)",
                );
            });
        if prev_engine != state.image_studio.diffusion_engine_mode
            && state.image_studio.diffusion_engine_mode == "scratch-dit"
            && (state.image_studio.model_path.ends_with(".safetensors")
                || state.image_studio.model_path.ends_with(".gguf"))
        {
            state.image_studio.model_path =
                state.image_studio.scratch_dit.gen_checkpoint_dir.clone();
        }

        ui.separator();
        ui.label("Target:");
        egui::ComboBox::from_id_salt("img-studio-target")
            .selected_text(match state.image_studio.execution_target.as_str() {
                "local-m4" => "Local device",
                "worker-gtx1070" | "remote" | "remote-full" | "remote-split" => {
                    "Remote worker (explicit)"
                }
                _ => "Auto (capability-selected)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "split-auto-fit".into(),
                    "Auto (capability-selected)",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "local-m4".into(),
                    "Local device",
                );
                ui.selectable_value(
                    &mut state.image_studio.execution_target,
                    "worker-gtx1070".into(),
                    "Remote worker (explicit)",
                );
            });

        ui.checkbox(&mut state.image_studio.auto_fit_enabled, "Auto-Fit")
            .on_hover_text("Choose the best compatible local or remote route from the worker capability probe");
        if ui
            .checkbox(
                &mut state.image_studio.use_llm_expander,
                "Zigma LLM Expander",
            )
            .on_hover_text("Expand short prompts using a Zigma LLM checkpoint and learned style modifiers before CLIP encoding")
            .changed()
        {
            let enabled = state.image_studio.use_llm_expander;
            let expander_ids: Vec<usize> = state
                .image_studio
                .nodes
                .iter_mut()
                .filter(|n| n.kind == StudioNodeKind::ZigmaLlmExpander)
                .map(|n| {
                    n.exec_mode = if enabled {
                        crate::image_graph::NodeExecMode::Active
                    } else {
                        crate::image_graph::NodeExecMode::Bypass
                    };
                    n.id
                })
                .collect();
            let snap = capture_profile_from_state(state, "⚡ Last Used (Auto-Saved)", false);
            profiles::with_profile_store(|store| {
                store.bypassed_nodes.retain(|id| !expander_ids.contains(id));
                if !enabled {
                    store.bypassed_nodes.extend(expander_ids);
                }
                store.last_used = Some(snap);
                profiles::save_profile_store_to_disk(store);
            });
            if !enabled {
                state.image_studio.expanded_prompt.clear();
            }
        }
    });

    // Refresh live per-node VRAM estimates only when graph/model/resolution inputs change
    // (avoids re-running AutoFitEngine::plan_auto_fit on every single egui repaint).
    {
        use std::hash::{Hash, Hasher};
        let bypassed_now = profiles::with_profile_store(|s| s.bypassed_nodes.clone());
        let est_w = state.image_studio.width.parse::<u32>().unwrap_or(512);
        let est_h = state.image_studio.height.parse::<u32>().unwrap_or(512);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        state.image_studio.model_path.hash(&mut h);
        est_w.hash(&mut h);
        est_h.hash(&mut h);
        bypassed_now.hash(&mut h);
        state.image_studio.nodes.len().hash(&mut h);
        for n in &state.image_studio.nodes {
            n.id.hash(&mut h);
            std::mem::discriminant(&n.kind).hash(&mut h);
            std::mem::discriminant(&n.exec_mode).hash(&mut h);
            n.target_device.hash(&mut h);
        }
        let vram_sig = h.finish();
        thread_local! {
            static LAST_VRAM_SIG: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
        }
        let needs_recompute = LAST_VRAM_SIG.with(|c| {
            if c.get() != Some(vram_sig) {
                c.set(Some(vram_sig));
                true
            } else {
                false
            }
        });
        if needs_recompute {
            let local_ram = *cached_local_ram_bytes();
            let vram_plan = crate::image_graph::estimate_graph_vram_plan(
                &state.image_studio.nodes,
                &bypassed_now,
                est_w,
                est_h,
                &state.image_studio.model_path,
                local_ram,
                local_ram,
            );
            state.image_studio.node_vram_mib = vram_plan.per_node_vram_mib;
            state.image_studio.total_estimated_vram_mib = vram_plan.total_peak_vram_mib;
            state.image_studio.vram_fits_local = vram_plan.fits_local_vram;
            state.image_studio.vram_plan_warning = vram_plan.warning;
        }
    }

    // --- ROW 2: PROFILE & FAVORITES BAR + WORKFLOW JSON IMPORT/EXPORT ---
    profiles::draw_profile_toolbar(ui, state);

    // --- ROW 2B: NATURAL-LANGUAGE AGENT GRAPH CO-PILOT ---
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🤖 Graph Co-Pilot:")
                        .small()
                        .strong()
                        .color(Color32::from_rgb(130, 225, 255)),
                );
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut state.image_studio.copilot_prompt)
                        .desired_width(340.0)
                        .hint_text(
                            "e.g. 'set cfg 8.5, promote steps, add film grain, group clip nodes'",
                        ),
                );
                let submitted =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.small_button("✨ Apply Edit").clicked() || submitted)
                    && !state.image_studio.copilot_prompt.trim().is_empty()
                {
                    let instr = state.image_studio.copilot_prompt.clone();
                    let ops = crate::image_graph::plan_copilot_graph_mutations(
                        &instr,
                        &state.image_studio.nodes,
                    );
                    if ops.is_empty() {
                        state.image_studio.copilot_last_summary =
                            "No matching graph edits recognized (try 'set cfg 8', 'promote steps', 'add film grain', 'group clip nodes', or JSON tool block).".into();
                    } else {
                        push_graph_undo(state);
                        let mut summaries = Vec::new();
                        for op in &ops {
                            match crate::image_graph::apply_graph_mutation_tool(
                                &mut state.image_studio.nodes,
                                &mut state.image_studio.edges,
                                op,
                            ) {
                                Ok(msg) => {
                                    if let crate::image_graph::GraphMutationTool::SetParam {
                                        param_key,
                                        value,
                                        ..
                                    } = op
                                    {
                                        match (param_key.as_str(), value) {
                                            ("cfg_scale", crate::image_graph::ParamValue::Float(v)) => {
                                                state.image_studio.cfg_scale = format!("{v:.1}");
                                            }
                                            ("steps", crate::image_graph::ParamValue::Int(v)) => {
                                                state.image_studio.steps = v.to_string();
                                            }
                                            _ => {}
                                        }
                                    }
                                    summaries.push(msg);
                                }
                                Err(err) => summaries.push(format!("Error: {err}")),
                            }
                        }
                        state.image_studio.needs_auto_fit = true;
                        let joined = summaries.join(" • ");
                        state.image_studio.copilot_last_summary = joined.clone();
                        state.image_studio.status_line = format!("🤖 Co-Pilot: {joined}");
                    }
                }
                if !state.image_studio.graph_undo_stack.is_empty()
                    && ui
                        .small_button("↩ Undo Co-Pilot")
                        .on_hover_text("Revert last Graph Co-Pilot edit snapshot")
                        .clicked()
                {
                    if let Some((prev_nodes, prev_edges)) =
                        state.image_studio.graph_undo_stack.pop()
                    {
                        state.image_studio.nodes = prev_nodes;
                        state.image_studio.edges = prev_edges;
                        state.image_studio.copilot_last_summary =
                            "Reverted last Co-Pilot edit.".into();
                    }
                }
                if !state.image_studio.copilot_last_summary.is_empty() {
                    ui.label(
                        RichText::new(&state.image_studio.copilot_last_summary)
                            .small()
                            .color(Color32::from_rgb(155, 225, 185)),
                    );
                }
            });
        });

    // Live Progress & Status Bar (dedicated indicator spacing so icon never overlaps status text)
    let progress = if state.image_studio.total_steps > 0 {
        (state.image_studio.current_step as f32 / state.image_studio.total_steps as f32)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            let bar_w = ui.available_width().max(240.0);
            ui.set_width(bar_w);
            ui.set_max_width(bar_w);
            ui.horizontal_wrapped(|ui| {
                if state.image_studio.is_generating {
                    ui.spinner();
                    ui.add_sized(
                        egui::vec2(140.0, 16.0),
                        egui::ProgressBar::new(progress)
                            .show_percentage()
                            .animate(true),
                    );
                } else {
                    let dot_color = if state.image_studio.status_line.starts_with("Graph invalid")
                        || state.last_error.is_some()
                    {
                        Color32::from_rgb(245, 115, 110)
                    } else if state.image_studio.status_line.starts_with("Completed") {
                        Color32::from_rgb(100, 225, 145)
                    } else {
                        Color32::from_rgb(105, 175, 250)
                    };
                    ui.label(RichText::new("●").small().color(dot_color));
                    ui.add_space(4.0);
                }
                ui.add(
                    egui::Label::new(RichText::new(&state.image_studio.status_line).small()).wrap(),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "VRAM ~{:.1} GiB{} • Cache {}/{} hits ({} items, {:.1} MiB)",
                        state.image_studio.total_estimated_vram_mib / 1024.0,
                        if state.image_studio.vram_fits_local {
                            ""
                        } else {
                            " [Offload]"
                        },
                        state.image_studio.cache_hits,
                        state.image_studio.cache_hits + state.image_studio.cache_misses,
                        state.image_studio.cache_entries,
                        state.image_studio.cache_used_mb
                    ))
                    .monospace()
                    .small()
                    .color(
                        if !state.image_studio.vram_fits_local
                            || state.image_studio.vram_plan_warning.is_some()
                        {
                            Color32::from_rgb(245, 190, 95)
                        } else {
                            Color32::from_rgb(130, 200, 235)
                        },
                    ),
                );
            });
        });
    if let Some(err) = state.last_error.clone() {
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(75, 25, 25))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("⚠ {err}"))
                                .color(Color32::from_rgb(255, 175, 175))
                                .strong(),
                        )
                        .wrap(),
                    );
                    if ui.small_button("Dismiss").clicked() {
                        state.last_error = None;
                    }
                });
            });
    }
    ui.add_space(4.0);

    let avail = ui.available_size();
    let canvas_height = (avail.y * 0.48).clamp(220.0, 520.0);
    let left_max = (avail.x - 280.0).max(360.0);
    let left_default = (avail.x * 0.60).clamp(360.0, left_max);

    let mut slider_dragged = false;
    egui::Panel::left("image_studio_canvas_pane")
        .resizable(true)
        .default_size(left_default)
        .size_range(340.0..=left_max)
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if state.image_studio.simple_form_mode {
                        profiles::draw_simple_form_workbench(ui, state, bridge);
                    } else {
                        canvas::draw_comfy_node_canvas(ui, state, canvas_height, preview_texture);
                        ui.add_space(6.0);
                        slider_dragged = inspector::draw_node_inspector_and_prompt_dock(ui, state);
                    }
                });
        });

    if state.image_studio.draft_mode_on_drag {
        let now = zigma_core::db::now_ms();
        let pointer_down = ui.input(|i| i.pointer.any_down());
        if slider_dragged {
            state.image_studio.draft_pending_full_pass = true;
            if !state.image_studio.is_generating
                && now.saturating_sub(state.image_studio.last_draft_dispatch_ms) >= 280
            {
                state.image_studio.last_draft_dispatch_ms = now;
                queue_graph_with_mode(state, bridge, true);
            }
        } else if state.image_studio.draft_pending_full_pass
            && !pointer_down
            && !state.image_studio.is_generating
        {
            state.image_studio.draft_pending_full_pass = false;
            queue_graph_with_mode(state, bridge, false);
        }
    }

    egui::CentralPanel::default().show(ui, |ui| {
        fill_available_width(ui);
        let vp_h = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt("img-studio-viewport-pane-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                viewport::draw_live_viewport_and_gallery(
                    ui,
                    state,
                    bridge,
                    preview_texture,
                    previous_preview_texture,
                    vp_h,
                );
            });
    });
}

pub(super) fn queue_active_graph(state: &mut UiState, bridge: &Bridge) {
    queue_graph_with_mode(state, bridge, false);
}

fn queue_graph_with_mode(state: &mut UiState, bridge: &Bridge, draft_mode: bool) {
    let (seed_mode, batch_count, bypassed) = profiles::with_profile_store(|store| {
        (
            store.seed_mode.clone(),
            store.batch_count.clamp(1, 4),
            store.bypassed_nodes.clone(),
        )
    });

    let compiled = match crate::image_graph::compile_image_graph(
        &state.image_studio.nodes,
        &state.image_studio.edges,
        &bypassed,
    ) {
        Ok(graph) => graph,
        Err(err) => {
            state.last_error = Some(format!("Image graph error: {err}"));
            state.image_studio.status_line = format!("Graph invalid: {err}");
            return;
        }
    };

    if state
        .last_error
        .as_deref()
        .is_some_and(|err| err.starts_with("Image graph error:") || err.contains("LoadI2vImage"))
    {
        state.last_error = None;
    }

    if compiled.i2v_anchor_mode && state.image_studio.i2v_source_image_path.trim().is_empty() {
        let msg = "LoadI2vImage node requires an I2V Source PNG path".to_string();
        state.last_error = Some(msg.clone());
        state.image_studio.status_line = msg;
        return;
    }

    let mut base_seed = state.image_studio.seed.parse::<u64>().unwrap_or(42);
    match seed_mode.as_str() {
        "random" => {
            let next_seed = (zigma_core::db::now_ms() as u64) ^ 0x5DEECE66D;
            base_seed = next_seed % 9_999_999_999;
            state.image_studio.seed = base_seed.to_string();
        }
        "increment" => {
            base_seed = base_seed.wrapping_add(1);
            state.image_studio.seed = base_seed.to_string();
        }
        _ => {}
    }

    let last_used_snap = capture_profile_from_state(state, "⚡ Last Used (Auto-Saved)", false);
    profiles::with_profile_store(|store| {
        store.last_used = Some(last_used_snap);
        profiles::save_profile_store_to_disk(store);
    });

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
    let lora_scale = state.image_studio.lora_scale.parse::<f32>().unwrap_or(0.85);

    let lora_node_active = compiled.lora_node_id.is_some();
    let llm_node_active =
        compiled.llm_expander_node_id.is_some() && state.image_studio.use_llm_expander;
    let negative_prompt = if compiled.clip_neg_node_id.is_some() {
        state.image_studio.negative_prompt.clone()
    } else {
        String::new()
    };

    let fb = load_learned_feedback();
    let mut effective_prompt = state.image_studio.prompt.clone();
    // Append active regional bounding box conditioning directives cleanly.
    for rbox in &state.image_studio.regional_boxes {
        let rp = rbox.prompt.trim();
        if !rp.is_empty() {
            effective_prompt = format!(
                "{}, [region {} ({:.2},{:.2}-{:.2},{:.2}): {}]",
                effective_prompt.trim_end_matches(','),
                rbox.label,
                rbox.rect_norm[0],
                rbox.rect_norm[1],
                rbox.rect_norm[2],
                rbox.rect_norm[3],
                rp
            );
        }
    }
    if llm_node_active && !fb.preferred_modifiers.is_empty() {
        for tag in fb.preferred_modifiers.iter().rev().take(2) {
            if !effective_prompt
                .to_lowercase()
                .contains(&tag.to_lowercase())
            {
                effective_prompt = format!("{}, {}", effective_prompt.trim_end_matches(','), tag);
            }
        }
    }

    for n in &mut state.image_studio.nodes {
        n.last_ms = None;
    }

    state.image_studio.is_generating = true;
    state.image_studio.expanded_prompt.clear();
    state.image_studio.current_step = 0;
    state.image_studio.total_steps = steps;
    state.image_studio.live_preview_png_bytes = None;
    state.image_studio.video_frames_png.clear();
    state.image_studio.video_frames_rev = state.image_studio.video_frames_rev.wrapping_add(1);
    state.image_studio.active_video_frame_idx = 0;
    state.image_studio.status_line = if compiled.resolved_runs.len() > 1 {
        format!(
            "Dispatching XY Parameter Grid Sweep ({} cells) to background worker...",
            compiled.resolved_runs.len()
        )
    } else if compiled.motion_module_node_id.is_some() {
        format!(
            "Dispatching {}x Neural {} Video Diffusion ({} frames @ {} FPS)...",
            batch_count,
            if compiled.i2v_anchor_mode {
                "I2V"
            } else {
                "T2V"
            },
            state.image_studio.num_frames,
            state.image_studio.fps
        )
    } else if !compiled.export_2d_camera_motion {
        if batch_count > 1 {
            format!("Dispatching {batch_count}x compiled node graph to background worker...")
        } else {
            "Dispatching compiled node graph to background worker...".into()
        }
    } else if compiled.i2v_anchor_mode {
        format!(
            "Dispatching {}x Image -> 2D Camera Motion workflow ({} frames @ {} FPS)...",
            batch_count, state.image_studio.num_frames, state.image_studio.fps
        )
    } else {
        format!(
            "Dispatching {}x T2I + 2D Motion workflow ({} frames @ {} FPS)...",
            batch_count, state.image_studio.num_frames, state.image_studio.fps
        )
    };

    let workflow_json = serde_json::json!({
        "workflow_mode": state.image_studio.workflow_mode,
        "nodes": &state.image_studio.nodes,
        "edges": &state.image_studio.edges,
        "bypassed": &bypassed,
        "compiled": &compiled,
        "sampler": &state.image_studio.sampler,
        "scheduler": &state.image_studio.scheduler,
        "temperature": &state.image_studio.temperature,
        "batch_count": batch_count,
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

    let denoise = state
        .image_studio
        .denoise
        .parse::<f32>()
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let temperature = state
        .image_studio
        .temperature
        .parse::<f32>()
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);
    let has_active_mask =
        state.image_studio.inpaint_mode && state.image_studio.inpaint_mask.iter().any(|&p| p > 0);
    let init_image_path = if has_active_mask {
        if !state.image_studio.init_image_path.trim().is_empty() {
            Some(PathBuf::from(state.image_studio.init_image_path.trim()))
        } else {
            state
                .image_studio
                .latest_output_path
                .as_deref()
                .filter(|p| !p.trim().is_empty())
                .map(PathBuf::from)
        }
    } else if state.image_studio.workflow_mode == "upscale"
        && !state.image_studio.init_image_path.trim().is_empty()
    {
        Some(PathBuf::from(state.image_studio.init_image_path.trim()))
    } else {
        None
    };
    let inpaint_mask = if has_active_mask && init_image_path.is_some() {
        let (mw, mh) = state.image_studio.inpaint_mask_size;
        Some((mw, mh, state.image_studio.inpaint_mask.clone()))
    } else {
        None
    };

    let ltx_stg_scale = state
        .image_studio
        .ltx_stg_scale
        .parse::<f64>()
        .unwrap_or(1.0)
        .clamp(0.0, 4.0);

    let inpaint_mask_hash = if has_active_mask {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(state.image_studio.inpaint_mask_size.0.to_le_bytes());
        hasher.update(state.image_studio.inpaint_mask_size.1.to_le_bytes());
        hasher.update(&state.image_studio.inpaint_mask);
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(16);
        for byte in digest.iter().take(8) {
            hex.push_str(&format!("{byte:02x}"));
        }
        hex
    } else {
        String::new()
    };
    let digest_ctx = crate::image_graph::GraphDigestContext {
        schema_version: 3,
        workflow_mode: state.image_studio.workflow_mode.clone(),
        model_path: state.image_studio.model_path.clone(),
        lora_path: state.image_studio.lora_path.clone(),
        lora_scale: state.image_studio.lora_scale.clone(),
        extra_loras: state.image_studio.extra_loras.clone(),
        llm_checkpoint: llm_ckpt
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        prompt: effective_prompt.clone(),
        negative_prompt: negative_prompt.clone(),
        width,
        height,
        steps,
        cfg_scale,
        denoise,
        temperature,
        sampler: state.image_studio.sampler.clone(),
        scheduler: state.image_studio.scheduler.clone(),
        seed: base_seed,
        num_frames,
        fps,
        motion_module_path: state.image_studio.motion_module_path.clone(),
        motion_scale,
        camera_motion: state.image_studio.camera_motion.clone(),
        init_image_path: init_image_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        control_image_path: state.image_studio.control_image_path.clone(),
        control_mode: state.image_studio.control_mode.clone(),
        control_strength: state
            .image_studio
            .control_strength
            .trim()
            .parse::<f32>()
            .unwrap_or(0.65)
            .clamp(0.0, 1.5),
        inpaint_mask_hash,
    };
    let node_digests = crate::image_graph::compute_graph_node_digests(
        &state.image_studio.nodes,
        &state.image_studio.edges,
        &bypassed,
        &digest_ctx,
    );
    state.image_studio.draft_active_pass = draft_mode;
    if draft_mode {
        state.image_studio.status_line =
            "⚡ Fast-Draft Preview pass (low steps, half-res)...".into();
    }

    let base_launch = ImageWorkflowLaunch {
        workflow_mode: state.image_studio.workflow_mode.clone(),
        prompt: effective_prompt,
        negative_prompt,
        model_path: state.image_studio.model_path.clone(),
        ltx_t5_path: (!state.image_studio.ltx_t5_path.trim().is_empty())
            .then(|| PathBuf::from(state.image_studio.ltx_t5_path.trim())),
        ltx_vae_path: (!state.image_studio.ltx_vae_path.trim().is_empty())
            .then(|| PathBuf::from(state.image_studio.ltx_vae_path.trim())),
        ltx_stg_scale,
        motion_module_path: (!state.image_studio.motion_module_path.trim().is_empty())
            .then(|| PathBuf::from(state.image_studio.motion_module_path.trim())),
        i2v_source_image_path: (!state.image_studio.i2v_source_image_path.trim().is_empty())
            .then(|| PathBuf::from(state.image_studio.i2v_source_image_path.trim())),
        lora_path: (lora_node_active && !state.image_studio.lora_path.trim().is_empty())
            .then(|| state.image_studio.lora_path.trim().to_string()),
        lora_scale,
        extra_loras: if lora_node_active {
            state
                .image_studio
                .extra_loras
                .iter()
                .filter_map(|(path, scale_str)| {
                    let p = path.trim();
                    if p.is_empty() {
                        return None;
                    }
                    let s = scale_str
                        .trim()
                        .parse::<f32>()
                        .unwrap_or(0.85)
                        .clamp(-2.0, 2.0);
                    Some((PathBuf::from(p), s))
                })
                .collect()
        } else {
            Vec::new()
        },
        init_image_path,
        inpaint_mask,
        control_image_path: (!state.image_studio.control_image_path.trim().is_empty())
            .then(|| PathBuf::from(state.image_studio.control_image_path.trim())),
        control_mode: state.image_studio.control_mode.clone(),
        control_strength: state
            .image_studio
            .control_strength
            .trim()
            .parse::<f32>()
            .unwrap_or(0.65)
            .clamp(0.0, 1.5),
        denoise,
        temperature,
        use_llm_expander: llm_node_active,
        llm_checkpoint: llm_ckpt,
        width,
        height,
        steps,
        cfg_scale,
        sampler: state.image_studio.sampler.clone(),
        scheduler: state.image_studio.scheduler.clone(),
        seed: base_seed,
        num_frames,
        fps,
        motion_scale,
        camera_motion: state.image_studio.camera_motion.clone(),
        i2v_noise_aug,
        backend: state.image_studio.execution_target.clone(),
        worker_endpoint,
        workflow_json,
        batch_count,
        compiled,
        node_digests,
        is_draft: false,
    };
    let final_launch = if draft_mode {
        crate::bridge::build_draft_launch(&base_launch)
    } else {
        base_launch
    };
    bridge.send(BridgeCommand::QueueImageWorkflow(Box::new(final_launch)));
}

pub(super) fn push_graph_undo(state: &mut UiState) {
    state.image_studio.graph_undo_stack.push((
        state.image_studio.nodes.clone(),
        state.image_studio.edges.clone(),
    ));
    if state.image_studio.graph_undo_stack.len() > 24 {
        state.image_studio.graph_undo_stack.remove(0);
    }
    state.image_studio.graph_redo_stack.clear();
}

fn cached_local_ram_bytes() -> &'static u64 {
    static RAM_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    RAM_BYTES.get_or_init(|| {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.total_memory().max(16 * 1024 * 1024 * 1024)
    })
}
