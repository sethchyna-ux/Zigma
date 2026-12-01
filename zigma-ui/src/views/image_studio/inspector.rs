use super::profiles::with_profile_store;
use crate::state::UiState;
use crate::views::drag_num;
use eframe::egui::{self, Color32, RichText, TextEdit};
use std::path::PathBuf;

pub(super) fn scan_local_safetensors() -> Vec<String> {
    let mut found = Vec::new();
    let mut dirs: Vec<PathBuf> = vec![
        PathBuf::from("models"),
        PathBuf::from("checkpoints"),
        PathBuf::from("data"),
    ];
    if let Some(extra) = std::env::var_os("ZIGMA_MODELS_DIR") {
        dirs.insert(0, PathBuf::from(extra));
    }
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                {
                    found.push(path.display().to_string());
                }
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

pub(super) fn draw_node_inspector_and_prompt_dock(ui: &mut egui::Ui, state: &mut UiState) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let selected_title = state
                .image_studio
                .selected_node
                .and_then(|id| state.image_studio.nodes.iter().find(|n| n.id == id))
                .map(|n| n.title.as_str())
                .unwrap_or("Workflow Inspector");
            ui.label(RichText::new(format!("⚙ Node Inspector: {selected_title}")).strong());
            ui.separator();
            ui.label("Preset:");
            for (preset, w, h, steps) in [
                ("Fast 512x512", "512", "512", "20"),
                ("Portrait 512x768", "512", "768", "22"),
                ("SDXL 1024x1024", "1024", "1024", "24"),
                ("Portrait 768x1024", "768", "1024", "24"),
                ("Cinema 1024x576", "1024", "576", "24"),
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
            .num_columns(6)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Model (.safetensors)");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.model_path).desired_width(185.0),
                );
                ui.horizontal(|ui| {
                    if ui.button("Browse…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.model_path",
                            Some("Choose Diffusion Model (.safetensors)"),
                            &[("Safetensors", &["safetensors"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.model_path") {
                        state.image_studio.model_path = p.display().to_string();
                    }
                    with_profile_store(|store| {
                        if !store.discovered_models.is_empty() {
                            egui::ComboBox::from_id_salt("quick-discovered-models")
                                .width(24.0)
                                .selected_text("📂")
                                .show_ui(ui, |ui| {
                                    if ui.small_button("🔄 Rescan folders").clicked() {
                                        store.discovered_models = scan_local_safetensors();
                                    }
                                    ui.separator();
                                    for m in store.discovered_models.clone() {
                                        if ui
                                            .selectable_label(
                                                state.image_studio.model_path == m,
                                                &m,
                                            )
                                            .clicked()
                                        {
                                            state.image_studio.model_path = m;
                                        }
                                    }
                                });
                        }
                    });
                });
                ui.label("LoRA Adapter");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.lora_path)
                        .desired_width(155.0)
                        .hint_text("optional style_lora.safetensors"),
                );
                ui.horizontal(|ui| {
                    if ui.small_button("…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.lora_path",
                            Some("Choose LoRA Adapter (.safetensors)"),
                            &[("Safetensors", &["safetensors"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.lora_path") {
                        state.image_studio.lora_path = p.display().to_string();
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

                ui.label("Motion Module");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.motion_module_path)
                        .desired_width(185.0)
                        .hint_text("mm_sd_v15_v2.safetensors (or empty = zero-init)"),
                );
                ui.horizontal(|ui| {
                    if ui.small_button("Browse…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.motion_module_path",
                            Some("Choose AnimateDiff Motion Module (.safetensors)"),
                            &[("Safetensors", &["safetensors"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.motion_module_path") {
                        state.image_studio.motion_module_path = p.display().to_string();
                    }
                });
                ui.label("Video Frames");
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.num_frames,
                        2..=64,
                        1.0,
                        None,
                        Some("F:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.fps,
                        1..=30,
                        1.0,
                        None,
                        Some("FPS:"),
                    );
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
                    if ui
                        .small_button("⇄")
                        .on_hover_text("Swap Width and Height (Portrait <-> Landscape)")
                        .clicked()
                    {
                        std::mem::swap(
                            &mut state.image_studio.width,
                            &mut state.image_studio.height,
                        );
                    }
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
                ui.label("Sampler / Sched / Seed");
                ui.horizontal(|ui| {
                    let prev_sampler = state.image_studio.sampler.clone();
                    egui::ComboBox::from_id_salt("comfy-sampler")
                        .width(110.0)
                        .selected_text(&state.image_studio.sampler)
                        .show_ui(ui, |ui| {
                            for s in ["euler_ancestral", "ddim", "unipc"] {
                                ui.selectable_value(&mut state.image_studio.sampler, s.into(), s);
                            }
                        });
                    if state.image_studio.sampler != prev_sampler {
                        let valid_for_sampler: &[&str] = if state.image_studio.sampler == "unipc" {
                            &["karras", "exponential", "normal", "linspace"]
                        } else {
                            &["normal", "trailing", "linspace", "cosine", "linear"]
                        };
                        if !valid_for_sampler.contains(&state.image_studio.scheduler.as_str()) {
                            state.image_studio.scheduler = valid_for_sampler[0].into();
                        }
                    }
                    let schedulers: &[&str] = if state.image_studio.sampler == "unipc" {
                        &["karras", "exponential", "normal", "linspace"]
                    } else {
                        &["normal", "trailing", "linspace", "cosine", "linear"]
                    };
                    egui::ComboBox::from_id_salt("comfy-scheduler")
                        .width(88.0)
                        .selected_text(&state.image_studio.scheduler)
                        .show_ui(ui, |ui| {
                            for sched in schedulers {
                                ui.selectable_value(
                                    &mut state.image_studio.scheduler,
                                    (*sched).into(),
                                    *sched,
                                );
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
                    with_profile_store(|store| {
                        egui::ComboBox::from_id_salt("comfy-seed-mode")
                            .width(74.0)
                            .selected_text(match store.seed_mode.as_str() {
                                "random" => "🎲 Rand",
                                "increment" => "➕ Incr",
                                _ => "🔒 Fixed",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "fixed".into(),
                                    "🔒 Fixed Seed",
                                );
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "random".into(),
                                    "🎲 Randomize Every Run",
                                );
                                ui.selectable_value(
                                    &mut store.seed_mode,
                                    "increment".into(),
                                    "➕ Increment (+1)",
                                );
                            });
                    });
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
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "image_studio.i2v_source_image_path",
                            Some("Choose I2V Source Image"),
                            &[("Image", &["png", "jpg", "webp"])],
                        );
                    }
                    if let Some(p) = crate::file_dialog::take("image_studio.i2v_source_image_path")
                    {
                        state.image_studio.i2v_source_image_path = p.display().to_string();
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
