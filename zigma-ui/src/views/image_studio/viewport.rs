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
                    if let Some(frame_bytes) = state.image_studio.video_frames_png.get(idx) {
                        state.image_studio.latest_png_bytes = Some(frame_bytes.clone());
                    }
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
                        let (mw, mh) = state.image_studio.inpaint_mask_size;
                        state.image_studio.inpaint_mask = vec![0u8; (mw as usize) * (mh as usize)];
                    }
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
                if ui.small_button("Invert").clicked() {
                    for px in &mut state.image_studio.inpaint_mask {
                        *px = 255 - *px;
                    }
                }
                if ui.small_button("Clear").clicked() {
                    state.image_studio.inpaint_mask.fill(0);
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
            ui.add_space(2.0);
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
                    for row in state.image_studio.history.clone() {
                        ui.horizontal_wrapped(|ui| {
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
                                    state.image_studio.latest_output_path =
                                        Some(row.output_png_path.clone());
                                }
                            }
                            if ui
                                .small_button("⭐")
                                .on_hover_text("Save this historical run as a Favorite Profile")
                                .clicked()
                            {
                                state.image_studio.prompt = row.prompt.clone();
                                state.image_studio.width = row.width.to_string();
                                state.image_studio.height = row.height.to_string();
                                state.image_studio.steps = row.steps.to_string();
                                state.image_studio.cfg_scale = format!("{:.1}", row.cfg_scale);
                                state.image_studio.seed = row.seed.to_string();
                                let fav_name = format!(
                                    "⭐ Seed {} ({}x{})",
                                    row.seed, row.width, row.height
                                );
                                let snap = capture_profile_from_state(state, fav_name.clone(), true);
                                with_profile_store(|store| {
                                    store.profiles.push(snap);
                                    store.active_profile_name = fav_name;
                                    save_profile_store_to_disk(store);
                                });
                            }
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!(
                                        "[{}x{} | {} steps | {:.1} ms/step | seed {}]",
                                        row.width, row.height, row.steps, row.ms_per_step, row.seed
                                    ))
                                    .monospace()
                                    .small()
                                    .color(Color32::from_rgb(135, 195, 250)),
                                )
                                .wrap(),
                            );
                            let short_p = if row.prompt.chars().count() > 38 {
                                format!("{}…", row.prompt.chars().take(38).collect::<String>())
                            } else {
                                row.prompt.clone()
                            };
                            ui.add(egui::Label::new(RichText::new(short_p).small()).wrap())
                                .on_hover_text(&row.output_png_path);
                        });
                        ui.add_space(2.0);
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
    let rect = img_resp.rect;
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let (mw, mh) = state.image_studio.inpaint_mask_size;
    let mw_u = mw as usize;
    let mh_u = mh as usize;
    if state.image_studio.inpaint_mask.len() != mw_u * mh_u {
        state.image_studio.inpaint_mask = vec![0u8; mw_u * mh_u];
    }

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
            let paint_val: u8 = if state.image_studio.inpaint_erase {
                0
            } else {
                255
            };
            for y in y0..=y1 {
                let dy = (y as f32 + 0.5 - cy) / rad_y;
                for x in x0..=x1 {
                    let dx = (x as f32 + 0.5 - cx) / rad_x;
                    if dx * dx + dy * dy <= 1.0 {
                        state.image_studio.inpaint_mask[y * mw_u + x] = paint_val;
                    }
                }
            }
        }
    }

    if state.image_studio.inpaint_mask.iter().any(|&p| p > 0) {
        let mut rgba = Vec::with_capacity(mw_u * mh_u * 4);
        for &m in &state.image_studio.inpaint_mask {
            if m > 0 {
                rgba.extend_from_slice(&[240, 60, 75, 130]);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
        let color_img = egui::ColorImage::from_rgba_unmultiplied([mw_u, mh_u], &rgba);
        let tex = ui.ctx().load_texture(
            "zigma_inpaint_mask_overlay",
            color_img,
            egui::TextureOptions::LINEAR,
        );
        ui.painter().image(
            tex.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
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
