use super::profiles::{
    capture_profile_from_state, load_learned_feedback, record_generation_feedback,
    save_learned_feedback, save_profile_store_to_disk, with_profile_store,
};
use super::queue_active_graph;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{
    default_neural_video_graph_edges, default_neural_video_graph_nodes,
    default_upscale_graph_edges, default_upscale_graph_nodes, UiState, View,
};
use eframe::egui::{self, Color32, RichText, Vec2};

pub(super) fn draw_live_viewport_and_gallery(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
    previous_preview_texture: Option<&egui::TextureHandle>,
    total_avail_h: f32,
) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        let pane_w = ui.available_width().max(220.0);
        ui.set_width(pane_w);
        ui.set_max_width(pane_w);

        ui.horizontal_wrapped(|ui| {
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
                let frame_count = state.image_studio.video_frames_png.len();
                let mut f_display = state.image_studio.active_video_frame_idx + 1;
                if ui
                    .add(
                        egui::Slider::new(&mut f_display, 1..=frame_count.max(1))
                            .show_value(false)
                            .trailing_fill(true),
                    )
                    .changed()
                {
                    state.image_studio.video_playing = false;
                    let idx = f_display.saturating_sub(1);
                    state.image_studio.active_video_frame_idx = idx;
                }
                ui.label(
                    RichText::new(format!(
                        "Frame {}/{} ({} FPS)",
                        state.image_studio.active_video_frame_idx + 1,
                        frame_count,
                        state.image_studio.fps
                    ))
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(120, 230, 175)),
                );
            }
            ui.separator();
            for (z_label, z_val) in [("Fit", 0.0f32), ("100%", 1.0f32), ("200%", 2.0f32)] {
                let active = (state.image_studio.viewport_zoom - z_val).abs() < 0.01;
                if ui.selectable_label(active, z_label).clicked() {
                    state.image_studio.viewport_zoom = z_val;
                }
            }
            if preview_texture.is_some() {
                ui.separator();
                let mask_btn = ui
                    .selectable_label(state.image_studio.inpaint_mode, "🖌 Mask")
                    .on_hover_text(
                        "Toggle interactive Inpainting Mask Brush over the viewport (red = regenerate, unpainted = preserve)",
                    );
                if mask_btn.clicked() {
                    state.image_studio.inpaint_mode = !state.image_studio.inpaint_mode;
                    if state.image_studio.inpaint_mode && state.image_studio.inpaint_mask.is_empty()
                    {
                        let (mw, mh) = crate::state::sanitize_inpaint_mask_size(
                            state.image_studio.inpaint_mask_size,
                        );
                        state.image_studio.inpaint_mask_size = (mw, mh);
                        state.image_studio.inpaint_mask = vec![0u8; (mw as usize) * (mh as usize)];
                        state.image_studio.inpaint_mask_rev =
                            state.image_studio.inpaint_mask_rev.wrapping_add(1);
                    }
                }
                if state.image_studio.previous_png_bytes.is_some()
                    && ui
                        .selectable_label(state.image_studio.viewport_split_compare, "◧ Split Wipe")
                        .on_hover_text("Before/After split wipe comparison against previous render")
                        .clicked()
                {
                    state.image_studio.viewport_split_compare =
                        !state.image_studio.viewport_split_compare;
                }
                if ui
                    .small_button("▢ +Region")
                    .on_hover_text("Add a colored regional prompt conditioning bounding box")
                    .clicked()
                {
                    let n = state.image_studio.regional_boxes.len() + 1;
                    let palette_cols = [
                        [90, 210, 255],
                        [255, 175, 90],
                        [130, 235, 155],
                        [210, 140, 255],
                    ];
                    let color = palette_cols[(n - 1) % palette_cols.len()];
                    state
                        .image_studio
                        .regional_boxes
                        .push(crate::state::RegionalConditioningBox {
                            label: format!("Region {n}"),
                            prompt: String::new(),
                            rect_norm: [
                                (0.10 + (n as f32 - 1.0) * 0.12).min(0.55),
                                0.15,
                                (0.48 + (n as f32 - 1.0) * 0.12).min(0.92),
                                0.72,
                            ],
                            color,
                        });
                }
            }
        });
        if let Some(out_path) = state.image_studio.latest_output_path.clone() {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("📂 Reveal")
                    .on_hover_text("Reveal output file in macOS Finder")
                    .clicked()
                {
                    let _ = std::process::Command::new("open")
                        .arg("-R")
                        .arg(&out_path)
                        .spawn();
                }
                if ui.small_button("📋 Copy Path").clicked() {
                    ui.ctx().copy_text(out_path.clone());
                }
                if out_path.ends_with(".png")
                    && !state.image_studio.is_generating
                    && ui
                        .small_button("🔍 Upscale 2×")
                        .on_hover_text("Upscale 2× via Lanczos3 + Hi-Res Diffusion Detail Refine (denoise 0.35)")
                        .clicked()
                {
                    let (src_w, src_h) =
                        image::image_dimensions(&out_path).unwrap_or((512, 512));
                    let tw = (((src_w * 2) / 8) * 8).clamp(256, 2048);
                    let th = (((src_h * 2) / 8) * 8).clamp(256, 2048);
                    state.image_studio.workflow_mode = "upscale".into();
                    state.image_studio.init_image_path = out_path.clone();
                    state.image_studio.upscale_factor = "2.0".into();
                    state.image_studio.width = tw.to_string();
                    state.image_studio.height = th.to_string();
                    state.image_studio.denoise = "0.35".into();
                    state.image_studio.nodes = default_upscale_graph_nodes();
                    state.image_studio.edges = default_upscale_graph_edges();
                    state.image_studio.needs_auto_fit = true;
                    queue_active_graph(state, bridge);
                }
                if out_path.ends_with(".png")
                    && !state.image_studio.is_generating
                    && ui
                        .small_button("🎬 Animate to Video (I2V)")
                        .on_hover_text("Launch Neural Image-to-Video (3D UNet + MotionModuleLoader) anchored on this image")
                        .clicked()
                {
                    state.image_studio.workflow_mode = "i2v".into();
                    state.image_studio.i2v_source_image_path = out_path;
                    state.image_studio.nodes = default_neural_video_graph_nodes(true);
                    state.image_studio.edges = default_neural_video_graph_edges();
                    state.image_studio.needs_auto_fit = true;
                    queue_active_graph(state, bridge);
                }
            });
        }
        ui.separator();

        if state.image_studio.inpaint_mode && preview_texture.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Inpaint Brush:")
                        .small()
                        .strong()
                        .color(Color32::from_rgb(245, 130, 130)),
                );
                if ui
                    .selectable_label(!state.image_studio.inpaint_erase, "🖌 Paint")
                    .clicked()
                {
                    state.image_studio.inpaint_erase = false;
                }
                if ui
                    .selectable_label(state.image_studio.inpaint_erase, "🧹 Erase")
                    .clicked()
                {
                    state.image_studio.inpaint_erase = true;
                }
                ui.add(
                    egui::Slider::new(&mut state.image_studio.inpaint_brush_radius, 0.015..=0.25)
                        .text("Radius")
                        .fixed_decimals(2),
                );
                ui.add(
                    egui::Slider::new(&mut state.image_studio.inpaint_brush_hardness, 0.05..=1.0)
                        .text("Hardness")
                        .fixed_decimals(2),
                );
                if ui.small_button("Invert").clicked() {
                    for px in &mut state.image_studio.inpaint_mask {
                        *px = 255 - *px;
                    }
                    state.image_studio.inpaint_mask_rev =
                        state.image_studio.inpaint_mask_rev.wrapping_add(1);
                }
                if ui.small_button("Clear").clicked() {
                    state.image_studio.inpaint_mask.fill(0);
                    state.image_studio.inpaint_mask_rev =
                        state.image_studio.inpaint_mask_rev.wrapping_add(1);
                }
                let has_mask = state.image_studio.inpaint_mask.iter().any(|&p| p > 0);
                if ui
                    .add_enabled(
                        has_mask && !state.image_studio.is_generating,
                        egui::Button::new(
                            RichText::new("🎨 Inpaint Now")
                                .small()
                                .strong()
                                .color(Color32::BLACK),
                        )
                        .fill(Color32::from_rgb(245, 165, 95)),
                    )
                    .on_hover_text(
                        "Regenerate only the red masked region while preserving the unmasked image",
                    )
                    .clicked()
                {
                    if let Some(out_path) = state.image_studio.latest_output_path.clone() {
                        state.image_studio.init_image_path = out_path;
                    }
                    if state.image_studio.denoise.trim() == "1.00"
                        || state.image_studio.denoise.trim() == "1.0"
                        || state.image_studio.denoise.trim() == "1"
                    {
                        state.image_studio.denoise = "0.75".into();
                    }
                    queue_active_graph(state, bridge);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Outpaint Pad (px):").small().weak());
                for (lbl, idx) in [("L", 0usize), ("R", 1), ("T", 2), ("B", 3)] {
                    ui.add(
                        egui::DragValue::new(&mut state.image_studio.outpaint_pad[idx])
                            .range(0..=512)
                            .speed(8.0)
                            .prefix(format!("{lbl}:")),
                    );
                }
                let has_pad = state.image_studio.outpaint_pad.iter().any(|&p| p > 0);
                if has_pad
                    && ui
                        .small_button("↔ Build Outpaint Canvas")
                        .on_hover_text(
                            "Expand latest image by L/R/T/B pixels and auto-generate border inpaint mask",
                        )
                        .clicked()
                {
                    if let Some(ref bytes) = state.image_studio.latest_png_bytes.clone() {
                        match build_outpaint_canvas_and_mask(bytes, state.image_studio.outpaint_pad)
                        {
                            Ok(res) => {
                                state.image_studio.init_image_path =
                                    res.expanded_path.display().to_string();
                                state.image_studio.inpaint_mask_size =
                                    crate::state::sanitize_inpaint_mask_size(res.mask_size);
                                state.image_studio.inpaint_mask = res.mask;
                                state.image_studio.inpaint_mask_rev =
                                    state.image_studio.inpaint_mask_rev.wrapping_add(1);
                                state.image_studio.width = res.width.to_string();
                                state.image_studio.height = res.height.to_string();
                                state.image_studio.inpaint_mode = true;
                                state.image_studio.denoise = "0.85".into();
                                state.image_studio.status_line = format!(
                                    "Outpaint canvas staged ({}x{}) with automatic border mask -> {}",
                                    res.width,
                                    res.height,
                                    res.expanded_path.display()
                                );
                            }
                            Err(err) => {
                                state.image_studio.status_line = format!("Outpaint failed: {err}");
                            }
                        }
                    }
                }
            });
            ui.add_space(2.0);
        }

        if state.image_studio.viewport_split_compare && state.image_studio.previous_png_bytes.is_some()
        {
            ui.horizontal(|ui| {
                ui.label(RichText::new("◧ Before / After Split:").small().strong());
                ui.add(
                    egui::Slider::new(&mut state.image_studio.viewport_split_ratio, 0.05..=0.95)
                        .fixed_decimals(2),
                );
            });
        }

        if !state.image_studio.regional_boxes.is_empty() {
            let mut remove_region: Option<usize> = None;
            for (ridx, rbox) in state.image_studio.regional_boxes.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    let col = Color32::from_rgb(rbox.color[0], rbox.color[1], rbox.color[2]);
                    ui.label(RichText::new(&rbox.label).small().strong().color(col));
                    ui.add(
                        egui::TextEdit::singleline(&mut rbox.prompt)
                            .desired_width(150.0)
                            .hint_text("regional prompt…"),
                    );
                    if ui.small_button("×").clicked() {
                        remove_region = Some(ridx);
                    }
                });
            }
            if let Some(idx) = remove_region {
                state.image_studio.regional_boxes.remove(idx);
            }
        }

        let vp_height = (total_avail_h - if state.image_studio.inpaint_mode { 340.0 } else { 310.0 })
            .clamp(200.0, 560.0);
        egui::Frame::canvas(ui.style())
            .fill(Color32::from_rgb(14, 16, 20))
            .show(ui, |ui| {
                let canvas_w = ui.available_width().max(160.0);
                ui.allocate_ui_with_layout(
                    Vec2::new(canvas_w, vp_height),
                    egui::Layout::top_down(egui::Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(canvas_w, vp_height));
                        ui.set_max_width(canvas_w);
                        ui.set_max_height(vp_height);
                        if let Some(tex) = preview_texture {
                            let img_resp = if state.image_studio.viewport_zoom > 0.01 {
                                let scaled = tex.size_vec2() * state.image_studio.viewport_zoom;
                                egui::ScrollArea::both()
                                    .max_height(vp_height)
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::Image::new(tex)
                                                .fit_to_exact_size(scaled)
                                                .corner_radius(6.0)
                                                .sense(if state.image_studio.inpaint_mode {
                                                    egui::Sense::click_and_drag()
                                                } else {
                                                    egui::Sense::hover()
                                                }),
                                        )
                                    })
                                    .inner
                            } else {
                                ui.centered_and_justified(|ui| {
                                    let max_sz = Vec2::new(
                                        (canvas_w - 12.0).max(64.0),
                                        (vp_height - 12.0).max(64.0),
                                    );
                                    ui.add(
                                        egui::Image::new(tex)
                                            .max_size(max_sz)
                                            .corner_radius(6.0)
                                            .sense(if state.image_studio.inpaint_mode {
                                                egui::Sense::click_and_drag()
                                            } else {
                                                egui::Sense::hover()
                                            }),
                                    )
                                })
                                .inner
                            };

                            if state.image_studio.viewport_split_compare {
                                draw_split_wipe_overlay(
                                    ui,
                                    state,
                                    &img_resp,
                                    previous_preview_texture,
                                );
                            }
                            if !state.image_studio.regional_boxes.is_empty() {
                                draw_regional_boxes_overlay(ui, state, &img_resp);
                            }
                            if state.image_studio.inpaint_mode {
                                draw_and_edit_inpaint_mask_overlay(ui, state, &img_resp);
                            }
                        } else {
                            ui.add_space((vp_height * 0.34).max(16.0));
                            ui.vertical_centered(|ui| {
                                ui.set_max_width((canvas_w - 20.0).max(120.0));
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(
                                            "Click '▶ Queue Prompt (Execute Graph)' to stream progressive latent previews and render high-resolution outputs through the node pipeline.",
                                        )
                                        .weak(),
                                    )
                                    .wrap(),
                                );
                            });
                        }
                    },
                );
            });

        // --- CONTINUOUS PREFERENCE & PROMPT LEARNING BAR ---
        ui.add_space(4.0);
        let fb = load_learned_feedback();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "🧠 Learn ({} 👍 / {} 👎):",
                    fb.liked_count, fb.rejected_count
                ))
                .strong()
                .small()
                .color(Color32::from_rgb(135, 215, 255)),
            );

            let has_render = state.image_studio.latest_output_path.is_some()
                || !state.image_studio.prompt.trim().is_empty();

            if ui
                .add_enabled(
                    has_render,
                    egui::Button::new(
                        RichText::new("👍 Like & Learn")
                            .small()
                            .color(Color32::from_rgb(110, 235, 145)),
                    ),
                )
                .on_hover_text(
                    "Saves prompt + expanded tags to data/image_studio_liked_prompts.txt and biases future LLM prompt expansions toward this style",
                )
                .clicked()
            {
                record_generation_feedback(state, true);
            }

            if ui
                .add_enabled(
                    has_render,
                    egui::Button::new(
                        RichText::new("👎 Reject")
                            .small()
                            .color(Color32::from_rgb(245, 125, 115)),
                    ),
                )
                .on_hover_text(
                    "Logs a DPO chosen/rejected pair to data/image_studio_dpo.jsonl and blocks unwanted tags",
                )
                .clicked()
            {
                record_generation_feedback(state, false);
            }

            if !fb.preferred_modifiers.is_empty()
                && ui
                    .small_button("✨ Inject Learned Tags")
                    .on_hover_text(format!(
                        "Append top learned modifiers: {}",
                        fb.preferred_modifiers.join(", ")
                    ))
                    .clicked()
            {
                let top_tags: Vec<String> = fb
                    .preferred_modifiers
                    .iter()
                    .rev()
                    .take(4)
                    .cloned()
                    .collect();
                for tag in top_tags {
                    if !state
                        .image_studio
                        .prompt
                        .to_lowercase()
                        .contains(&tag.to_lowercase())
                    {
                        state.image_studio.prompt =
                            format!("{}, {}", state.image_studio.prompt.trim_end_matches(','), tag);
                    }
                }
            }

            if ui
                .add_enabled(
                    has_render,
                    egui::Button::new(
                        RichText::new("🎓 Stage to LoRA")
                            .small()
                            .color(Color32::from_rgb(130, 225, 255)),
                    ),
                )
                .on_hover_text(
                    "Stage current render + auto-caption sidecar directly into the LoRA Trainer dataset directory",
                )
                .clicked()
            {
                if let Some(ref bytes) = state.image_studio.latest_png_bytes.clone() {
                    let dir = std::path::PathBuf::from(
                        state.image_studio.lora_trainer.image_dir.trim(),
                    );
                    let caption = if !state.image_studio.expanded_prompt.trim().is_empty() {
                        state.image_studio.expanded_prompt.clone()
                    } else {
                        state.image_studio.prompt.clone()
                    };
                    match image::load_from_memory(bytes)
                        .map_err(|e| format!("decode image failed: {e}"))
                        .and_then(|img| {
                            crate::bridge::stage_image_to_lora_dataset(
                                &img.to_rgba8(),
                                &dir,
                                &caption,
                            )
                        }) {
                        Ok((img_path, _cap_path)) => {
                            state.image_studio.status_line = format!(
                                "🎓 Staged approved render + caption to {}",
                                img_path.display()
                            );
                        }
                        Err(err) => {
                            state.image_studio.status_line = format!("LoRA staging error: {err}");
                        }
                    }
                }
            }

            if fb.liked_count > 0
                && ui
                    .small_button("🚀 Fine-Tune LLM")
                    .on_hover_text(
                        "Loads data/image_studio_liked_prompts.txt into Training Studio for continual adaptation",
                    )
                    .clicked()
            {
                state.training.data = "data/image_studio_liked_prompts.txt".into();
                state.training.expected_data_sha256.clear();
                state.view = View::Training;
            }
        });

        if !fb.preferred_modifiers.is_empty() {
            let mut remove_tag: Option<String> = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Learned tags:").small().weak());
                for tag in fb.preferred_modifiers.iter().rev().take(6) {
                    let chip = ui
                        .small_button(format!("+ {tag}"))
                        .on_hover_text("Left-click to add to prompt • Right-click to forget tag");
                    if chip.clicked()
                        && !state
                            .image_studio
                            .prompt
                            .to_lowercase()
                            .contains(&tag.to_lowercase())
                    {
                        state.image_studio.prompt =
                            format!("{}, {}", state.image_studio.prompt.trim_end_matches(','), tag);
                    }
                    if chip.secondary_clicked() {
                        remove_tag = Some(tag.clone());
                    }
                }
            });
            if let Some(rem) = remove_tag {
                let mut updated = fb.clone();
                updated.preferred_modifiers.retain(|t| t != &rem);
                save_learned_feedback(&updated);
            }
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("SQLite WAL Generation History (.zigma/zircon.db)")
                    .strong()
                    .small(),
            );
            if ui.small_button("⟳ Refresh").clicked() {
                bridge.send(BridgeCommand::LoadImageHistory);
            }
        });

        egui::ScrollArea::vertical()
            .id_salt("img-studio-history-scroll")
            .auto_shrink([false, false])
            .max_height(120.0)
            .show(ui, |ui| {
                let hist_w = ui.available_width().max(180.0);
                ui.set_width(hist_w);
                ui.set_max_width(hist_w);
                if state.image_studio.history.is_empty() {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "No saved runs yet — execute the graph to populate the gallery.",
                            )
                            .small(),
                        )
                        .wrap(),
                    );
                } else {
                    let mut restore_idx: Option<usize> = None;
                    let mut fav_idx: Option<usize> = None;
                    for (idx, row) in state.image_studio.history.iter().enumerate() {
                        let width = row.width;
                        let height = row.height;
                        let steps = row.steps;
                        let ms_per_step = row.ms_per_step;
                        let seed = row.seed;
                        let short_p = if row.prompt.chars().count() > 38 {
                            format!("{}…", row.prompt.chars().take(38).collect::<String>())
                        } else {
                            row.prompt.clone()
                        };
                        let out_path_hover = row.output_png_path.clone();
                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("↺ Restore").clicked() {
                                restore_idx = Some(idx);
                            }
                            if ui
                                .small_button("⭐")
                                .on_hover_text("Save this historical run as a Favorite Profile")
                                .clicked()
                            {
                                fav_idx = Some(idx);
                            }
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!(
                                        "[{}x{} | {} steps | {:.1} ms/step | seed {}]",
                                        width, height, steps, ms_per_step, seed
                                    ))
                                    .monospace()
                                    .small()
                                    .color(Color32::from_rgb(135, 195, 250)),
                                )
                                .wrap(),
                            );
                            ui.add(egui::Label::new(RichText::new(short_p).small()).wrap())
                                .on_hover_text(out_path_hover);
                        });
                        ui.add_space(2.0);
                    }
                    if let Some(idx) = restore_idx {
                        if let Some(row) = state.image_studio.history.get(idx).cloned() {
                            state.image_studio.prompt = row.prompt;
                            state.image_studio.expanded_prompt = row.expanded_prompt;
                            state.image_studio.negative_prompt = row.negative_prompt;
                            state.image_studio.width = row.width.to_string();
                            state.image_studio.height = row.height.to_string();
                            state.image_studio.steps = row.steps.to_string();
                            state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                            state.image_studio.seed = row.seed.to_string();
                            state.image_studio.video_playing = false;
                            state.image_studio.video_frames_png.clear();
                            state.image_studio.video_frames_rev =
                                state.image_studio.video_frames_rev.wrapping_add(1);
                            state.image_studio.active_video_frame_idx = 0;
                            state.image_studio.live_preview_png_bytes = None;
                            if let Ok(bytes) = std::fs::read(&row.output_png_path) {
                                state.image_studio.latest_png_bytes = Some(bytes);
                                state.image_studio.latest_output_path = Some(row.output_png_path);
                            }
                        }
                    }
                    if let Some(idx) = fav_idx {
                        if let Some(row) = state.image_studio.history.get(idx).cloned() {
                            state.image_studio.prompt = row.prompt;
                            state.image_studio.width = row.width.to_string();
                            state.image_studio.height = row.height.to_string();
                            state.image_studio.steps = row.steps.to_string();
                            state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                            state.image_studio.seed = row.seed.to_string();
                            let fav_name =
                                format!("⭐ Seed {} ({}x{})", row.seed, row.width, row.height);
                            let snap = capture_profile_from_state(state, fav_name.clone(), true);
                            with_profile_store(|store| {
                                store.profiles.push(snap);
                                store.active_profile_name = fav_name;
                                save_profile_store_to_disk(store);
                            });
                        }
                    }
                }
            });
    });
}

fn draw_and_edit_inpaint_mask_overlay(
    ui: &mut egui::Ui,
    state: &mut UiState,
    img_resp: &egui::Response,
) {
    type MaskOverlayCache = ((u64, usize, usize), egui::TextureHandle);
    thread_local! {
        static MASK_OVERLAY_TEX: std::cell::RefCell<Option<MaskOverlayCache>> =
            const { std::cell::RefCell::new(None) };
    }

    let rect = img_resp.rect;
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let (mw, mh) = crate::state::sanitize_inpaint_mask_size(state.image_studio.inpaint_mask_size);
    state.image_studio.inpaint_mask_size = (mw, mh);
    let mw_u = mw as usize;
    let mh_u = mh as usize;
    if state.image_studio.inpaint_mask.len() != mw_u * mh_u {
        state.image_studio.inpaint_mask = vec![0u8; mw_u * mh_u];
        state.image_studio.inpaint_mask_rev = state.image_studio.inpaint_mask_rev.wrapping_add(1);
    }

    let mut mask_mutated = false;
    if (img_resp.dragged() || img_resp.clicked()) && img_resp.interact_pointer_pos().is_some() {
        if let Some(pos) = img_resp.interact_pointer_pos() {
            let u = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
            let v = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0);
            let cx = u * (mw_u as f32);
            let cy = v * (mh_u as f32);
            let rad_x = (state.image_studio.inpaint_brush_radius * mw_u as f32).max(1.5);
            let rad_y = (state.image_studio.inpaint_brush_radius * mh_u as f32).max(1.5);
            let x0 = (cx - rad_x).floor().max(0.0) as usize;
            let x1 = (cx + rad_x).ceil().min((mw_u - 1) as f32) as usize;
            let y0 = (cy - rad_y).floor().max(0.0) as usize;
            let y1 = (cy + rad_y).ceil().min((mh_u - 1) as f32) as usize;
            let hardness = state.image_studio.inpaint_brush_hardness.clamp(0.05, 1.0);
            for y in y0..=y1 {
                let dy = (y as f32 + 0.5 - cy) / rad_y;
                for x in x0..=x1 {
                    let dx = (x as f32 + 0.5 - cx) / rad_x;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= 1.0 {
                        let falloff = if dist <= hardness {
                            1.0
                        } else {
                            ((1.0 - dist) / (1.0 - hardness).max(0.001)).clamp(0.0, 1.0)
                        };
                        let idx = y * mw_u + x;
                        let prev_px = state.image_studio.inpaint_mask[idx];
                        let next_px = if state.image_studio.inpaint_erase {
                            (f32::from(prev_px) * (1.0 - falloff)).round() as u8
                        } else {
                            let brush_alpha = (falloff * 255.0).round() as u8;
                            prev_px.max(brush_alpha)
                        };
                        if next_px != prev_px {
                            state.image_studio.inpaint_mask[idx] = next_px;
                            mask_mutated = true;
                        }
                    }
                }
            }
        }
    }
    if mask_mutated {
        state.image_studio.inpaint_mask_rev = state.image_studio.inpaint_mask_rev.wrapping_add(1);
    }

    if state.image_studio.inpaint_mask.iter().any(|&p| p > 0) {
        let key = (state.image_studio.inpaint_mask_rev, mw_u, mh_u);
        let tex_id = MASK_OVERLAY_TEX.with(|cell| {
            let mut slot = cell.borrow_mut();
            let needs_upload = slot.as_ref().map(|(k, _)| *k) != Some(key);
            if needs_upload {
                let mut rgba = Vec::with_capacity(mw_u * mh_u * 4);
                for &m in &state.image_studio.inpaint_mask {
                    if m > 0 {
                        rgba.extend_from_slice(&[240, 60, 75, 130]);
                    } else {
                        rgba.extend_from_slice(&[0, 0, 0, 0]);
                    }
                }
                let color_img = egui::ColorImage::from_rgba_unmultiplied([mw_u, mh_u], &rgba);
                if let Some((prev_key, ref mut tex)) = slot.as_mut() {
                    tex.set(color_img, egui::TextureOptions::LINEAR);
                    *prev_key = key;
                } else {
                    let tex = ui.ctx().load_texture(
                        "zigma_inpaint_mask_overlay",
                        color_img,
                        egui::TextureOptions::LINEAR,
                    );
                    *slot = Some((key, tex));
                }
            }
            slot.as_ref().map(|(_, tex)| tex.id())
        });
        if let Some(id) = tex_id {
            ui.painter().image(
                id,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    } else {
        MASK_OVERLAY_TEX.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }

    if let Some(hover) = img_resp.hover_pos() {
        let radius_px = (state.image_studio.inpaint_brush_radius * rect.width()).max(4.0);
        let stroke_color = if state.image_studio.inpaint_erase {
            Color32::from_rgb(130, 225, 255)
        } else {
            Color32::from_rgb(255, 110, 110)
        };
        ui.painter()
            .circle_stroke(hover, radius_px, egui::Stroke::new(1.5, stroke_color));
    }
}

fn draw_split_wipe_overlay(
    ui: &mut egui::Ui,
    state: &mut UiState,
    img_resp: &egui::Response,
    previous_preview_texture: Option<&egui::TextureHandle>,
) {
    let Some(prev_tex) = previous_preview_texture else {
        return;
    };
    let rect = img_resp.rect;
    if rect.width() < 4.0 || rect.height() < 4.0 {
        return;
    }
    let ratio = state.image_studio.viewport_split_ratio.clamp(0.05, 0.95);
    let split_x = rect.left() + rect.width() * ratio;

    let left_rect = egui::Rect::from_min_max(rect.min, egui::pos2(split_x, rect.bottom()));
    let uv_rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(ratio, 1.0));
    ui.painter()
        .image(prev_tex.id(), left_rect, uv_rect, Color32::WHITE);

    ui.painter().line_segment(
        [
            egui::pos2(split_x, rect.top()),
            egui::pos2(split_x, rect.bottom()),
        ],
        egui::Stroke::new(2.0, Color32::from_rgb(90, 225, 255)),
    );
    ui.painter().text(
        egui::pos2(rect.left() + 6.0, rect.top() + 12.0),
        egui::Align2::LEFT_CENTER,
        "BEFORE",
        egui::FontId::monospace(10.0),
        Color32::from_rgb(245, 210, 120),
    );
    ui.painter().text(
        egui::pos2(rect.right() - 6.0, rect.top() + 12.0),
        egui::Align2::RIGHT_CENTER,
        "AFTER",
        egui::FontId::monospace(10.0),
        Color32::from_rgb(110, 235, 165),
    );
}

fn draw_regional_boxes_overlay(ui: &mut egui::Ui, state: &UiState, img_resp: &egui::Response) {
    let rect = img_resp.rect;
    for rbox in &state.image_studio.regional_boxes {
        let min = egui::pos2(
            rect.left() + rbox.rect_norm[0].clamp(0.0, 1.0) * rect.width(),
            rect.top() + rbox.rect_norm[1].clamp(0.0, 1.0) * rect.height(),
        );
        let max = egui::pos2(
            rect.left() + rbox.rect_norm[2].clamp(0.0, 1.0) * rect.width(),
            rect.top() + rbox.rect_norm[3].clamp(0.0, 1.0) * rect.height(),
        );
        let box_rect = egui::Rect::from_min_max(min, max);
        let col = Color32::from_rgb(rbox.color[0], rbox.color[1], rbox.color[2]);
        ui.painter().rect_stroke(
            box_rect,
            3.0,
            egui::Stroke::new(1.8, col),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            egui::pos2(box_rect.left() + 4.0, box_rect.top() + 10.0),
            egui::Align2::LEFT_CENTER,
            &rbox.label,
            egui::FontId::monospace(10.0),
            col,
        );
    }
}

pub(crate) struct OutpaintCanvasResult {
    pub expanded_path: std::path::PathBuf,
    pub mask_size: (u32, u32),
    pub mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Expands a PNG image by `[left, right, top, bottom]` pixels and synthesizes a matching border
/// inpainting mask (`255` in expanded border, `0` inside preserved original image).
pub(crate) fn build_outpaint_canvas_and_mask(
    png_bytes: &[u8],
    pad: [u32; 4],
) -> Result<OutpaintCanvasResult, String> {
    let src = image::load_from_memory(png_bytes)
        .map_err(|e| format!("Failed decoding source image: {e}"))?
        .to_rgba8();
    let [pad_l, pad_r, pad_t, pad_b] = pad;
    let new_w = (((src.width() + pad_l + pad_r).clamp(256, 2048)) / 8) * 8;
    let new_h = (((src.height() + pad_t + pad_b).clamp(256, 2048)) / 8) * 8;
    let mut canvas = image::RgbaImage::from_pixel(new_w, new_h, image::Rgba([24, 26, 32, 255]));
    for y in 0..src.height() {
        let dy = y + pad_t;
        if dy >= new_h {
            break;
        }
        for x in 0..src.width() {
            let dx = x + pad_l;
            if dx >= new_w {
                break;
            }
            canvas.put_pixel(dx, dy, *src.get_pixel(x, y));
        }
    }

    let mask_w = 128u32;
    let mask_h = 128u32;
    let mut mask = vec![255u8; (mask_w * mask_h) as usize];
    let x0 = ((pad_l as f32 / new_w as f32) * mask_w as f32).round() as u32;
    let x1 =
        (((pad_l + src.width()).min(new_w) as f32 / new_w as f32) * mask_w as f32).round() as u32;
    let y0 = ((pad_t as f32 / new_h as f32) * mask_h as f32).round() as u32;
    let y1 =
        (((pad_t + src.height()).min(new_h) as f32 / new_h as f32) * mask_h as f32).round() as u32;
    for my in y0..y1.min(mask_h) {
        for mx in x0..x1.min(mask_w) {
            mask[(my * mask_w + mx) as usize] = 0;
        }
    }

    let out_dir = std::path::PathBuf::from(".zigma/outputs");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("Failed creating outputs dir: {e}"))?;
    let out_path = out_dir.join(format!("outpaint_{}.png", zigma_core::db::now_ms()));
    canvas
        .save(&out_path)
        .map_err(|e| format!("Failed saving outpaint canvas: {e}"))?;
    Ok(OutpaintCanvasResult {
        expanded_path: out_path,
        mask_size: (mask_w, mask_h),
        mask,
        width: new_w,
        height: new_h,
    })
}

#[cfg(test)]
mod tests {
    use super::build_outpaint_canvas_and_mask;

    #[test]
    fn outpaint_canvas_expands_dimensions_and_masks_only_border() {
        let src = image::RgbaImage::from_pixel(256, 256, image::Rgba([120, 140, 160, 255]));
        let mut png = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png);
        image::ImageEncoder::write_image(
            encoder,
            src.as_raw(),
            256,
            256,
            image::ExtendedColorType::Rgba8,
        )
        .expect("encode src png");

        let res = build_outpaint_canvas_and_mask(&png, [64, 64, 64, 64]).expect("outpaint canvas");
        let _ = std::fs::remove_file(&res.expanded_path);
        assert_eq!(res.width, 384);
        assert_eq!(res.height, 384);
        assert_eq!(res.mask_size, (128, 128));
        assert_eq!(res.mask.len(), 128 * 128);
        // Corner border must be masked (255); center of original image must be preserved (0).
        assert_eq!(res.mask[0], 255);
        assert_eq!(res.mask[64 * 128 + 64], 0);
    }
}
