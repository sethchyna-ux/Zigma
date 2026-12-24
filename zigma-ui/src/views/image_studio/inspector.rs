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
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
                    })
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
        let avail_w = ui.available_width().max(300.0);
        ui.set_width(avail_w);
        ui.set_max_width(avail_w);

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

        // --- Model (.safetensors / .gguf) ---
        ui.horizontal_wrapped(|ui| {
            ui.label(if avail_w >= 540.0 {
                "Model (.safetensors / .gguf)"
            } else {
                "Model"
            })
            .on_hover_text("Diffusion / LTX Model (.safetensors or .gguf)");
            let model_w = if avail_w >= 540.0 {
                (avail_w - 290.0).clamp(150.0, 380.0)
            } else {
                (avail_w - 175.0).clamp(140.0, 300.0)
            };
            ui.add(
                TextEdit::singleline(&mut state.image_studio.model_path)
                    .desired_width(model_w)
                    .hint_text("models/checkpoint.safetensors"),
            );
            if ui.button("Browse…").clicked() {
                if state.image_studio.diffusion_engine_mode == "scratch-dit" {
                    crate::file_dialog::pick_folder(
                        ui.ctx(),
                        "image_studio.model_path",
                        Some("Choose Scratch DiT Checkpoint Directory (step_XXXXXXXX)"),
                    );
                } else {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.model_path",
                        Some("Choose Diffusion / LTX Model (.safetensors, .gguf)"),
                        &[("Models", &["safetensors", "gguf"])],
                    );
                }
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
                                    .selectable_label(state.image_studio.model_path == m, &m)
                                    .clicked()
                                {
                                    state.image_studio.model_path = m;
                                }
                            }
                        });
                }
            });
        });

        // --- LoRA Adapter (+ stacked LoRAs) ---
        if avail_w >= 560.0 {
            ui.horizontal(|ui| {
                ui.label("LoRA Adapter");
                let lora_w = (avail_w - 345.0).clamp(120.0, 280.0);
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.lora_path)
                        .desired_width(lora_w)
                        .hint_text("optional style_lora.safetensors"),
                );
                if ui
                    .small_button("…")
                    .on_hover_text("Choose LoRA Adapter (.safetensors)")
                    .clicked()
                {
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
                    -2.0..=2.0,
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
                if ui
                    .small_button("+")
                    .on_hover_text("Add another stacked LoRA adapter")
                    .clicked()
                {
                    state
                        .image_studio
                        .extra_loras
                        .push((String::new(), "0.75".into()));
                }
            });
        } else {
            ui.horizontal(|ui| {
                ui.label("LoRA Adapter");
                let lora_w = (avail_w - 135.0).clamp(120.0, 280.0);
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.lora_path)
                        .desired_width(lora_w)
                        .hint_text("optional style_lora.safetensors"),
                );
                if ui
                    .small_button("…")
                    .on_hover_text("Choose LoRA Adapter (.safetensors)")
                    .clicked()
                {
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
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("LoRA Weight / Mode");
                drag_num(
                    ui,
                    &mut state.image_studio.lora_scale,
                    -2.0..=2.0,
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
                if ui
                    .small_button("+")
                    .on_hover_text("Add another stacked LoRA adapter")
                    .clicked()
                {
                    state
                        .image_studio
                        .extra_loras
                        .push((String::new(), "0.75".into()));
                }
            });
        }

        let mut remove_lora_idx: Option<usize> = None;
        for idx in 0..state.image_studio.extra_loras.len() {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("LoRA #{}", idx + 2));
                let extra_w = (avail_w - 255.0).clamp(110.0, 260.0);
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.extra_loras[idx].0)
                        .desired_width(extra_w)
                        .hint_text("stacked_lora.safetensors"),
                );
                let dialog_key = format!("image_studio.extra_lora_{idx}");
                if ui.small_button("…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        &dialog_key,
                        Some("Choose Stacked LoRA Adapter (.safetensors)"),
                        &[("Safetensors", &["safetensors"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take(&dialog_key) {
                    state.image_studio.extra_loras[idx].0 = p.display().to_string();
                }
                drag_num(
                    ui,
                    &mut state.image_studio.extra_loras[idx].1,
                    -2.0..=2.0,
                    0.05,
                    Some(2),
                    Some("w:"),
                );
                if ui
                    .small_button("×")
                    .on_hover_text("Remove this stacked LoRA")
                    .clicked()
                {
                    remove_lora_idx = Some(idx);
                }
            });
        }
        if let Some(idx) = remove_lora_idx {
            state.image_studio.extra_loras.remove(idx);
        }

        // --- Control / Ref ---
        let has_control = !state.image_studio.control_image_path.is_empty();
        if avail_w >= 590.0 {
            ui.horizontal(|ui| {
                ui.label("Control / Ref").on_hover_text(
                    "Optional ControlNet / Reference guide image (Canny, SoftEdge, Depth, or Reference)",
                );
                let ctrl_reserve = if has_control { 385.0 } else { 335.0 };
                let ctrl_w = (avail_w - ctrl_reserve).clamp(120.0, 260.0);
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.control_image_path)
                        .desired_width(ctrl_w)
                        .hint_text("optional guide.png (canny/depth/ref)"),
                );
                if ui.small_button("…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.control_image_path",
                        Some("Choose Control / Reference Image"),
                        &[("Images", &["png", "jpg", "jpeg", "webp"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take("image_studio.control_image_path") {
                    state.image_studio.control_image_path = p.display().to_string();
                }
                egui::ComboBox::from_id_salt("comfy-control-mode")
                    .width(74.0)
                    .selected_text(&state.image_studio.control_mode)
                    .show_ui(ui, |ui| {
                        for m in ["canny", "softedge", "depth", "reference"] {
                            ui.selectable_value(
                                &mut state.image_studio.control_mode,
                                m.into(),
                                m,
                            );
                        }
                    });
                drag_num(
                    ui,
                    &mut state.image_studio.control_strength,
                    0.0..=1.5,
                    0.05,
                    Some(2),
                    Some("s:"),
                );
                if has_control
                    && ui
                        .small_button("Clear")
                        .on_hover_text("Clear Control / Reference image")
                        .clicked()
                {
                    state.image_studio.control_image_path.clear();
                }
            });
        } else {
            ui.horizontal(|ui| {
                ui.label("Control / Ref").on_hover_text(
                    "Optional ControlNet / Reference guide image (Canny, SoftEdge, Depth, or Reference)",
                );
                let ctrl_w = (avail_w - 135.0).clamp(120.0, 280.0);
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.control_image_path)
                        .desired_width(ctrl_w)
                        .hint_text("optional guide.png (canny/depth/ref)"),
                );
                if ui.small_button("…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.control_image_path",
                        Some("Choose Control / Reference Image"),
                        &[("Images", &["png", "jpg", "jpeg", "webp"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take("image_studio.control_image_path") {
                    state.image_studio.control_image_path = p.display().to_string();
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Control Mode / Strength");
                egui::ComboBox::from_id_salt("comfy-control-mode")
                    .width(74.0)
                    .selected_text(&state.image_studio.control_mode)
                    .show_ui(ui, |ui| {
                        for m in ["canny", "softedge", "depth", "reference"] {
                            ui.selectable_value(
                                &mut state.image_studio.control_mode,
                                m.into(),
                                m,
                            );
                        }
                    });
                drag_num(
                    ui,
                    &mut state.image_studio.control_strength,
                    0.0..=1.5,
                    0.05,
                    Some(2),
                    Some("s:"),
                );
                if has_control
                    && ui
                        .small_button("Clear")
                        .on_hover_text("Clear Control / Reference image")
                        .clicked()
                {
                    state.image_studio.control_image_path.clear();
                }
            });
        }

        // --- Motion Module ---
        ui.horizontal_wrapped(|ui| {
            ui.label("Motion Module");
            let has_mm = !state.image_studio.motion_module_path.is_empty();
            let mm_reserve = if has_mm { 245.0 } else { 195.0 };
            let mm_w = (avail_w - mm_reserve).clamp(130.0, 360.0);
            ui.add(
                TextEdit::singleline(&mut state.image_studio.motion_module_path)
                    .desired_width(mm_w)
                    .hint_text("mm_sd_v15_v2.safetensors (or empty = zero-init)"),
            );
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
            if has_mm
                && ui
                    .small_button("Clear")
                    .on_hover_text("Clear Motion Module path (use zero-init temporal weights on local device)")
                    .clicked()
            {
                state.image_studio.motion_module_path.clear();
            }
        });

        // --- Dimensions & Video Frames ---
        if avail_w >= 650.0 {
            ui.horizontal(|ui| {
                ui.label("Dimensions");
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
                    std::mem::swap(&mut state.image_studio.width, &mut state.image_studio.height);
                }
                ui.separator();
                ui.label("Video Frames");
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
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.label("Dimensions");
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
                    std::mem::swap(&mut state.image_studio.width, &mut state.image_studio.height);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Video Frames");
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
        }

        // --- Steps / CFG / Denoise / Temp ---
        let sampling_tip = "Steps, CFG guidance scale, Img2Img denoise strength, and LLM prompt-expander temperature (0.0 = deterministic, 0.7 = balanced, >1.0 = more creative)";
        if avail_w >= 620.0 {
            ui.horizontal(|ui| {
                ui.label("Steps / CFG / Denoise / Temp").on_hover_text(sampling_tip);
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
                drag_num(
                    ui,
                    &mut state.image_studio.temperature,
                    0.0..=2.0,
                    0.05,
                    Some(2),
                    Some("T:"),
                );
            });
        } else {
            ui.label("Steps / CFG / Denoise / Temp").on_hover_text(sampling_tip);
            if avail_w >= 430.0 {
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
                    drag_num(
                        ui,
                        &mut state.image_studio.temperature,
                        0.0..=2.0,
                        0.05,
                        Some(2),
                        Some("T:"),
                    );
                });
            } else {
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
                });
                ui.horizontal(|ui| {
                    drag_num(
                        ui,
                        &mut state.image_studio.denoise,
                        0.0..=1.0,
                        0.05,
                        Some(2),
                        Some("D:"),
                    );
                    drag_num(
                        ui,
                        &mut state.image_studio.temperature,
                        0.0..=2.0,
                        0.05,
                        Some(2),
                        Some("T:"),
                    );
                });
            }
        }

        // --- Sampler / Sched / Seed ---
        let schedulers_for = |sampler: &str| -> &'static [&'static str] {
            match sampler {
                "dpmpp_2m" | "dpmpp_2m_sde" | "dpmpp_sde" | "euler" | "heun" => &[
                    "karras",
                    "exponential",
                    "beta",
                    "sgm_uniform",
                    "normal",
                    "trailing",
                    "linspace",
                ],
                "euler_ancestral" => &[
                    "karras",
                    "exponential",
                    "beta",
                    "sgm_uniform",
                    "normal",
                    "trailing",
                    "linspace",
                    "cosine",
                    "linear",
                ],
                "lcm" => &["sgm_uniform", "karras", "normal", "trailing", "linspace"],
                "unipc" => &["karras", "exponential", "normal", "linspace"],
                "flow_match_euler" => &["shifted", "normal", "sgm_uniform", "linear"],
                _ => &["normal", "trailing", "linspace", "cosine", "linear"],
            }
        };
        if avail_w >= 610.0 {
            ui.horizontal(|ui| {
                ui.label("Sampler / Sched / Seed");
                draw_sampler_and_scheduler_combos(ui, state, schedulers_for);
                draw_seed_controls(ui, state);
            });
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.label("Sampler / Sched");
                draw_sampler_and_scheduler_combos(ui, state, schedulers_for);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Seed");
                draw_seed_controls(ui, state);
            });
        }

        ui.add_space(4.0);
        if state.image_studio.workflow_mode == "upscale" {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🔍 Image Upscaling & Img2Img Refine:")
                        .strong()
                        .color(Color32::from_rgb(130, 235, 195)),
                );
                ui.label("Source:");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.init_image_path)
                        .desired_width(200.0)
                        .hint_text(".zigma/outputs/img_...png"),
                );
                if ui.small_button("Browse…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.init_image_path",
                        Some("Choose Image to Upscale / Refine"),
                        &[("Image", &["png", "jpg", "jpeg", "webp"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take("image_studio.init_image_path") {
                    state.image_studio.init_image_path = p.display().to_string();
                }
                if let Some(latest) = state.image_studio.latest_output_path.clone() {
                    if latest.ends_with(".png") && ui.small_button("📌 Use Latest").clicked() {
                        state.image_studio.init_image_path = latest;
                    }
                }
                ui.separator();
                ui.label("Scale:");
                for (label, mult) in [("1.5×", 1.5f32), ("2×", 2.0f32), ("3×", 3.0f32), ("4×", 4.0f32)]
                {
                    if ui.small_button(label).clicked() {
                        state.image_studio.upscale_factor = format!("{mult:.1}");
                        let (src_w, src_h) = image::image_dimensions(
                            state.image_studio.init_image_path.trim(),
                        )
                        .unwrap_or((
                            state.image_studio.width.parse::<u32>().unwrap_or(512),
                            state.image_studio.height.parse::<u32>().unwrap_or(512),
                        ));
                        let tw = (((src_w as f32 * mult).round() as u32 / 8) * 8).clamp(256, 2048);
                        let th = (((src_h as f32 * mult).round() as u32 / 8) * 8).clamp(256, 2048);
                        state.image_studio.width = tw.to_string();
                        state.image_studio.height = th.to_string();
                    }
                }
                ui.separator();
                ui.label("Refine:");
                for (label, dval, tip) in [
                    ("Fast (0.00)", "0.00", "Pure Lanczos3 upscale (instant, no diffusion)"),
                    ("Subtle (0.25)", "0.25", "Crisp detail sharpening while preserving structure"),
                    ("Hi-Res (0.40)", "0.40", "Balanced diffusion detail synthesis"),
                    ("Creative (0.65)", "0.65", "Strong re-detailing & texture synthesis"),
                ] {
                    if ui
                        .small_button(label)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        state.image_studio.denoise = dval.into();
                    }
                }
            });
            ui.add_space(4.0);
        } else if state.image_studio.workflow_mode == "ltx" {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("🚀 LTX-Video 2B (3D-RoPE Flow-Matching):")
                        .strong()
                        .color(Color32::from_rgb(165, 195, 255)),
                );
                ui.label("T5-XXL GGUF:");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.ltx_t5_path)
                        .desired_width(175.0)
                        .hint_text("models/t5xxl-Q4_K_M.gguf"),
                );
                if ui.small_button("Browse…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.ltx_t5_path",
                        Some("Select T5-XXL GGUF Encoder"),
                        &[("GGUF", &["gguf"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take("image_studio.ltx_t5_path") {
                    state.image_studio.ltx_t5_path = p.display().to_string();
                }

                ui.label("LTX VAE:");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.ltx_vae_path)
                        .desired_width(155.0)
                        .hint_text("optional ltx_vae.safetensors"),
                );
                if ui.small_button("Browse…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "image_studio.ltx_vae_path",
                        Some("Select LTX Causal Video VAE"),
                        &[("Safetensors", &["safetensors"])],
                    );
                }
                if let Some(p) = crate::file_dialog::take("image_studio.ltx_vae_path") {
                    state.image_studio.ltx_vae_path = p.display().to_string();
                }

                ui.label("Frames");
                drag_num(
                    ui,
                    &mut state.image_studio.num_frames,
                    9..=65,
                    8.0,
                    None,
                    Some("F:"),
                );
                ui.label("FPS");
                drag_num(ui, &mut state.image_studio.fps, 8..=60, 1.0, None, None);
                ui.label("STG");
                drag_num(
                    ui,
                    &mut state.image_studio.ltx_stg_scale,
                    0.0..=3.0,
                    0.1,
                    Some(2),
                    None,
                );
                ui.label("I2V Anchor (opt):");
                ui.add(
                    TextEdit::singleline(&mut state.image_studio.i2v_source_image_path)
                        .desired_width(150.0)
                        .hint_text("optional frame-0 PNG"),
                );
                if let Some(latest) = state.image_studio.latest_output_path.clone() {
                    if latest.ends_with(".png") && ui.small_button("📌 Latest").clicked() {
                        state.image_studio.i2v_source_image_path = latest;
                    }
                }
            });
            ui.add_space(4.0);
        } else if state.image_studio.workflow_mode != "t2i" {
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

        if avail_w >= 620.0 {
            ui.columns(2, |cols| {
                draw_positive_prompt_editor(&mut cols[0], state);
                draw_negative_prompt_editor(&mut cols[1], state);
            });
        } else {
            draw_positive_prompt_editor(ui, state);
            ui.add_space(4.0);
            draw_negative_prompt_editor(ui, state);
        }

        if !state.image_studio.expanded_prompt.is_empty() {
            ui.add(
                egui::Label::new(
                    RichText::new(format!(
                        "✨ Zigma LLM Expanded Conditioning: {}",
                        state.image_studio.expanded_prompt
                    ))
                    .small()
                    .color(Color32::from_rgb(120, 220, 180)),
                )
                .wrap(),
            );
        }
    });
}

fn draw_sampler_and_scheduler_combos(
    ui: &mut egui::Ui,
    state: &mut UiState,
    schedulers_for: impl Fn(&str) -> &'static [&'static str],
) {
    let prev_sampler = state.image_studio.sampler.clone();
    egui::ComboBox::from_id_salt("comfy-sampler")
        .width(118.0)
        .selected_text(&state.image_studio.sampler)
        .show_ui(ui, |ui| {
            for s in [
                "dpmpp_2m",
                "dpmpp_2m_sde",
                "dpmpp_sde",
                "euler",
                "euler_ancestral",
                "heun",
                "lcm",
                "unipc",
                "ddim",
                "flow_match_euler",
            ] {
                ui.selectable_value(&mut state.image_studio.sampler, s.into(), s);
            }
        });
    if state.image_studio.sampler != prev_sampler {
        let valid_for_sampler = schedulers_for(&state.image_studio.sampler);
        if !valid_for_sampler.contains(&state.image_studio.scheduler.as_str()) {
            if let Some(first) = valid_for_sampler.first() {
                state.image_studio.scheduler = (*first).into();
            }
        }
    }
    let schedulers = schedulers_for(&state.image_studio.sampler);
    egui::ComboBox::from_id_salt("comfy-scheduler")
        .width(92.0)
        .selected_text(&state.image_studio.scheduler)
        .show_ui(ui, |ui| {
            for sched in schedulers {
                ui.selectable_value(&mut state.image_studio.scheduler, (*sched).into(), *sched);
            }
        });
}

fn draw_seed_controls(ui: &mut egui::Ui, state: &mut UiState) {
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
                ui.selectable_value(&mut store.seed_mode, "fixed".into(), "🔒 Fixed Seed");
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
}

fn draw_positive_prompt_editor(ui: &mut egui::Ui, state: &mut UiState) {
    let pos_tokens = estimate_clip_tokens(&state.image_studio.prompt);
    let pos_tok_color = if pos_tokens > 75 {
        Color32::from_rgb(245, 110, 110)
    } else if pos_tokens > 65 {
        Color32::from_rgb(245, 200, 100)
    } else {
        Color32::from_rgb(130, 220, 165)
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Positive Conditioning Prompt")
                .strong()
                .color(Color32::from_rgb(130, 230, 155)),
        );
        ui.label(
            RichText::new(format!("~{pos_tokens} / 75 CLIP tok"))
                .monospace()
                .small()
                .color(pos_tok_color),
        );
    });
    ui.add(
        TextEdit::multiline(&mut state.image_studio.prompt)
            .desired_width(f32::INFINITY)
            .desired_rows(2),
    );
}

fn draw_negative_prompt_editor(ui: &mut egui::Ui, state: &mut UiState) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Negative Conditioning Prompt")
                .strong()
                .color(Color32::from_rgb(245, 130, 120)),
        );
        if ui.small_button("Clean").clicked() {
            state.image_studio.negative_prompt =
                "blurry, low quality, deformed, watermark, artifacts".into();
        }
        if ui.small_button("Photoreal").clicked() {
            state.image_studio.negative_prompt = "blurry, low quality, deformed, watermark, plastic skin, cgi, 3d render, oversaturated, artifacts, extra fingers, bad anatomy".into();
        }
        if ui.small_button("Clear").clicked() {
            state.image_studio.negative_prompt.clear();
        }
    });
    ui.add(
        TextEdit::multiline(&mut state.image_studio.negative_prompt)
            .desired_width(f32::INFINITY)
            .desired_rows(2),
    );
}

fn estimate_clip_tokens(prompt: &str) -> usize {
    prompt
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | ')' | '|'))
        .filter(|tok| !tok.is_empty())
        .map(|tok| (tok.len() / 6).max(1))
        .sum()
}
