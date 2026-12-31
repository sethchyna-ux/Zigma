use super::super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand, ImageLoraLaunch};
use crate::file_dialog;
use crate::state::UiState;
use eframe::egui::{self, Color32, RichText, TextEdit};
use egui_plot::{Line, Plot, PlotPoints};
use std::path::PathBuf;

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    preview_texture: Option<&egui::TextureHandle>,
) {
    fill_available_width(ui);
    if let Some(path) = file_dialog::take("lora_model_path") {
        state.image_studio.lora_trainer.model_path = path.display().to_string();
    }
    if let Some(path) = file_dialog::take("lora_image_dir") {
        state.image_studio.lora_trainer.image_dir = path.display().to_string();
    }
    if let Some(path) = file_dialog::take("lora_output_path") {
        state.image_studio.lora_trainer.output_path = path.display().to_string();
    }
    if let Some(path) = file_dialog::take("lora_motion_module_path") {
        state.image_studio.lora_trainer.motion_module_path = path.display().to_string();
    }

    fn cached_safetensors(force_rescan: bool) -> Vec<String> {
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<Option<Vec<String>>>> = OnceLock::new();
        let cell = CACHE.get_or_init(|| Mutex::new(None));
        if !force_rescan {
            if let Ok(guard) = cell.lock() {
                if let Some(list) = guard.as_ref() {
                    return list.clone();
                }
            }
        }
        let scanned = super::inspector::scan_local_safetensors();
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(scanned.clone());
        }
        scanned
    }

    let mut discovered = cached_safetensors(false);
    let is_training = state.image_studio.lora_trainer.is_training;
    let is_video_mode = state.image_studio.lora_trainer.mode == "video";

    ui.horizontal_wrapped(|ui| {
        ui.heading(if is_video_mode {
            "Video / Motion LoRA Trainer"
        } else {
            "Diffusion LoRA Trainer"
        });
        if ui.small_button("🔄 Rescan Models").clicked() {
            discovered = cached_safetensors(true);
        }
        ui.separator();

        if ui
            .selectable_label(!is_video_mode, "🖼 Image LoRA")
            .clicked()
            && !is_training
        {
            state.image_studio.lora_trainer.mode = "image".into();
        }
        if ui
            .selectable_label(is_video_mode, "🎬 Video / Motion LoRA")
            .clicked()
            && !is_training
        {
            state.image_studio.lora_trainer.mode = "video".into();
            if state.image_studio.lora_trainer.resolution == "512" {
                state.image_studio.lora_trainer.resolution = "256".into();
            }
            if state.image_studio.lora_trainer.output_path.ends_with("trained_image_lora.safetensors") {
                state.image_studio.lora_trainer.output_path =
                    "models/trained_video_lora.safetensors".into();
            }
        }
        ui.separator();

        ui.label("Target:");
        egui::ComboBox::from_id_salt("lora_exec_target")
            .selected_text(
                if state.image_studio.lora_trainer.execution_target == "remote" {
                    "Remote zigma-node (gRPC)"
                } else {
                    "Local Device"
                },
            )
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.image_studio.lora_trainer.execution_target,
                    "local".into(),
                    "Local Device",
                );
                ui.selectable_value(
                    &mut state.image_studio.lora_trainer.execution_target,
                    "remote".into(),
                    "Remote zigma-node (gRPC)",
                );
            });

        if state.image_studio.lora_trainer.execution_target == "remote" {
            ui.label("Worker:");
            if state.image_studio.lora_trainer.worker_endpoint.trim().is_empty() {
                state.image_studio.lora_trainer.worker_endpoint = state.worker_endpoint.clone();
            }
            ui.add(
                TextEdit::singleline(&mut state.image_studio.lora_trainer.worker_endpoint)
                    .desired_width(180.0)
                    .hint_text("192.168.1.50:50051"),
            );
        }

        ui.separator();

        if !is_training {
            if ui
                .button(RichText::new("▶ Start LoRA Training").strong())
                .clicked()
            {
                start_lora_training(state, bridge);
            }
        } else if ui
            .button(RichText::new("⏹ Cancel Training").color(Color32::from_rgb(245, 130, 120)))
            .clicked()
        {
            state.image_studio.lora_trainer.status_line = "Cancelling LoRA training…".into();
            bridge.send(BridgeCommand::CancelImageLoraTraining);
        }

        if ui.button("📈 Load ZirconDb History").clicked() {
            bridge.send(BridgeCommand::LoadLatestDbRun {
                preset: "image_lora".into(),
            });
        }

        let candidate_lora = state
            .image_studio
            .lora_trainer
            .finished_lora_path
            .clone()
            .unwrap_or_else(|| state.image_studio.lora_trainer.output_path.clone());
        if ui
            .add_enabled(
                !candidate_lora.trim().is_empty(),
                egui::Button::new("🧩 Load into LoraPatcher"),
            )
            .on_hover_text(
                "Injects the trained .safetensors path into the Image Studio graph's LoraPatcher node",
            )
            .clicked()
        {
            let res = super::profiles::with_profile_store(|store| {
                crate::state::load_lora_into_patcher(
                    state,
                    &candidate_lora,
                    &mut store.bypassed_nodes,
                )
            });
            match res {
                Ok(node_id) => {
                    state.image_studio.active_tab = "graph".into();
                    state.image_studio.selected_node = Some(node_id);
                    state.image_studio.status_line = format!(
                        "Loaded trained LoRA into LoraPatcher (node #{node_id}): {candidate_lora}"
                    );
                }
                Err(err) => {
                    state.image_studio.lora_trainer.status_line = format!("Load failed: {err}");
                }
            }
        }
    });

    ui.separator();

    let avail = ui.available_size();

    egui::Panel::left("lora_trainer_config_pane")
        .resizable(true)
        .default_size((avail.x * 0.48).clamp(420.0, 600.0))
        .size_range(380.0..=(avail.x - 280.0).max(400.0))
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    egui::Frame::group(ui.style())
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            fill_available_width(ui);
                            let field_w = (ui.available_width() - 215.0).clamp(210.0, 360.0);
                            ui.label(RichText::new("Dataset & Checkpoint Paths").strong());
                            egui::Grid::new("lora_paths_grid")
                                .num_columns(3)
                                .spacing([8.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label("Base Checkpoint");
                                    crate::views::grid_text_edit(
                                        ui,
                                        &mut state.image_studio.lora_trainer.model_path,
                                        210.0,
                                        field_w,
                                        "models/checkpoint.safetensors",
                                    );
                                    ui.horizontal(|ui| {
                                        if ui.button("📂").clicked() {
                                            file_dialog::pick_file(
                                                ui.ctx(),
                                                "lora_model_path",
                                                Some("Select Base Diffusion Checkpoint"),
                                                &[("Safetensors", &["safetensors"])],
                                            );
                                        }
                                        if !discovered.is_empty() {
                                            egui::ComboBox::from_id_salt("lora_ckpt_pick")
                                                .selected_text("Pick")
                                                .width(55.0)
                                                .show_ui(ui, |ui| {
                                                    for ckpt in &discovered {
                                                        let short = std::path::Path::new(ckpt)
                                                            .file_name()
                                                            .and_then(|n| n.to_str())
                                                            .unwrap_or(ckpt);
                                                        ui.selectable_value(
                                                            &mut state
                                                                .image_studio
                                                                .lora_trainer
                                                                .model_path,
                                                            ckpt.clone(),
                                                            short,
                                                        );
                                                    }
                                                });
                                        }
                                    });
                                    ui.end_row();

                                    ui.label(if is_video_mode {
                                        "Video Clip Folder"
                                    } else {
                                        "Dataset Folder"
                                    });
                                    crate::views::grid_text_edit(
                                        ui,
                                        &mut state.image_studio.lora_trainer.image_dir,
                                        210.0,
                                        field_w,
                                        "data/lora_images",
                                    );
                                    if ui.button("📂 Folder…").clicked() {
                                        file_dialog::pick_folder(
                                            ui.ctx(),
                                            "lora_image_dir",
                                            Some(if is_video_mode {
                                                "Select Video Clips + Captions Folder"
                                            } else {
                                                "Select Image + Caption Dataset Folder"
                                            }),
                                        );
                                    }
                                    ui.end_row();

                                    if is_video_mode {
                                        ui.label("Motion Module");
                                        crate::views::grid_text_edit(
                                            ui,
                                            &mut state.image_studio.lora_trainer.motion_module_path,
                                            210.0,
                                            field_w,
                                            "optional mm_sd_v15_v2.safetensors",
                                        );
                                        if ui.button("📂").clicked() {
                                            file_dialog::pick_file(
                                        ui.ctx(),
                                        "lora_motion_module_path",
                                        Some("Select AnimateDiff Motion Module (.safetensors)"),
                                        &[("Safetensors", &["safetensors"])],
                                    );
                                        }
                                        ui.end_row();

                                        ui.label("Train Target");
                                        egui::ComboBox::from_id_salt("video_train_target_combo")
                                            .selected_text(
                                                &state.image_studio.lora_trainer.video_train_target,
                                            )
                                            .show_ui(ui, |ui| {
                                                for target in [
                                                    "motion-lora",
                                                    "joint-lora",
                                                    "temporal-adapter",
                                                ] {
                                                    ui.selectable_value(
                                                        &mut state
                                                            .image_studio
                                                            .lora_trainer
                                                            .video_train_target,
                                                        target.into(),
                                                        target,
                                                    );
                                                }
                                            });
                                        ui.horizontal(|ui| {
                                            ui.label("F:");
                                            ui.add(
                                                TextEdit::singleline(
                                                    &mut state.image_studio.lora_trainer.num_frames,
                                                )
                                                .desired_width(36.0),
                                            );
                                            ui.label("Stride:");
                                            ui.add(
                                                TextEdit::singleline(
                                                    &mut state
                                                        .image_studio
                                                        .lora_trainer
                                                        .frame_stride,
                                                )
                                                .desired_width(32.0),
                                            );
                                        });
                                        ui.end_row();
                                    }

                                    ui.label("Output LoRA");
                                    crate::views::grid_text_edit(
                                        ui,
                                        &mut state.image_studio.lora_trainer.output_path,
                                        210.0,
                                        field_w,
                                        "models/trained_image_lora.safetensors",
                                    );
                                    if ui.button("📂").clicked() {
                                        file_dialog::pick_file(
                                            ui.ctx(),
                                            "lora_output_path",
                                            Some("Choose Output .safetensors Path"),
                                            &[("Safetensors", &["safetensors"])],
                                        );
                                    }
                                    ui.end_row();

                                    ui.label("Default Caption");
                                    crate::views::grid_text_edit(
                                        ui,
                                        &mut state.image_studio.lora_trainer.default_caption,
                                        210.0,
                                        field_w,
                                        "photo of subject",
                                    );
                                    ui.label("fallback .txt");
                                    ui.end_row();
                                });
                        });

                    ui.add_space(6.0);

                    egui::Frame::group(ui.style())
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("LoRA Hyperparameters & Pascal Guardrails").strong(),
                            );
                            egui::Grid::new("lora_hparams_grid")
                                .num_columns(4)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label("Rank (r)");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.rank,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.label("Alpha");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.alpha,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.end_row();

                                    ui.label("Steps");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.steps,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.label("Micro-batches");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.micro_batches,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.end_row();

                                    ui.label("Learning Rate");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.learning_rate,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.label("Min-SNR gamma");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.min_snr_gamma,
                                        )
                                        .desired_width(70.0)
                                        .hint_text("5.0"),
                                    );
                                    ui.end_row();

                                    ui.label("Resolution");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.resolution,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.label("Preview Every");
                                    ui.add(
                                        TextEdit::singleline(
                                            &mut state.image_studio.lora_trainer.preview_interval,
                                        )
                                        .desired_width(70.0),
                                    );
                                    ui.end_row();
                                });

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label("Preview Prompt");
                                ui.add(
                                    TextEdit::singleline(
                                        &mut state.image_studio.lora_trainer.preview_prompt,
                                    )
                                    .desired_width(f32::INFINITY)
                                    .hint_text(
                                        "optional validation prompt (defaults to dataset caption)",
                                    ),
                                );
                            });

                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(
                                    &mut state.image_studio.lora_trainer.base_storage_f16,
                                    "Store frozen base in FP16 (F32 compute on Pascal)",
                                );
                                ui.checkbox(
                                    &mut state.image_studio.lora_trainer.allow_cuda_sdxl,
                                    "Allow SDXL on <12GB Pascal",
                                );
                            });
                        });

                    ui.add_space(6.0);

                    egui::Frame::group(ui.style())
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            let lt = &state.image_studio.lora_trainer;
                            let prog = if lt.total_steps > 0 {
                                (lt.current_step as f32 / lt.total_steps as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            ui.add(
                                egui::ProgressBar::new(prog)
                                    .text(format!(
                                        "Step {}/{} · LR {:.2e}",
                                        lt.current_step, lt.total_steps, lt.current_lr
                                    ))
                                    .animate(lt.is_training),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(&lt.status_line)
                                    .small()
                                    .color(Color32::from_gray(205)),
                            );
                            if let Some(ref saved) = lt.finished_lora_path {
                                ui.label(
                                    RichText::new(format!("Exported Kohya .safetensors: {saved}"))
                                        .small()
                                        .color(Color32::from_rgb(130, 225, 160)),
                                );
                            }
                        });
                });
        });

    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                fill_available_width(ui);
                egui::Frame::group(ui.style())
                    .inner_margin(10.0)
                    .show(ui, |ui| {
                    ui.label(RichText::new("LoRA Loss Telemetry (ZirconDb: image_lora)").strong());
                    let points: PlotPoints = state
                        .image_studio
                        .lora_trainer
                        .loss_points
                        .iter()
                        .copied()
                        .collect();
                    Plot::new("image_lora_loss_plot")
                        .height(190.0)
                        .show_axes([true, true])
                        .show(ui, |plot_ui| {
                            if !state.image_studio.lora_trainer.loss_points.is_empty() {
                                plot_ui.line(
                                    Line::new("loss", points)
                                        .color(Color32::from_rgb(90, 200, 250))
                                        .width(2.0_f32),
                                );
                            }
                        });
                });

            ui.add_space(6.0);

            egui::Frame::group(ui.style())
                .inner_margin(10.0)
                .show(ui, |ui| {
                    let preview_label = match state.image_studio.lora_trainer.preview_step {
                        Some(step) => format!("Validation Preview (step {step})"),
                        None => "Validation Preview".to_string(),
                    };
                    ui.label(RichText::new(preview_label).strong());
                    if let Some(tex) = preview_texture {
                        let avail_w = ui.available_width().max(180.0);
                        let avail_h = (ui.available_height() - 16.0).clamp(160.0, 380.0);
                        let tex_size = tex.size_vec2();
                        let scale = (avail_w / tex_size.x.max(1.0))
                            .min(avail_h / tex_size.y.max(1.0))
                            .min(1.0);
                        ui.centered_and_justified(|ui| {
                            ui.image((tex.id(), tex_size * scale));
                        });
                    } else {
                        ui.label(
                            RichText::new(
                                "Set Preview Every > 0 to render live validation images during LoRA training.",
                            )
                            .small()
                            .color(Color32::GRAY),
                        );
                    }
                });
            });
        });
}

fn start_lora_training(state: &mut UiState, bridge: &Bridge) {
    let lt = &mut state.image_studio.lora_trainer;
    let model_path = PathBuf::from(lt.model_path.trim());
    let image_dir = PathBuf::from(lt.image_dir.trim());
    let output_path = PathBuf::from(lt.output_path.trim());
    if lt.model_path.trim().is_empty()
        || lt.image_dir.trim().is_empty()
        || lt.output_path.trim().is_empty()
    {
        lt.status_line = "Specify Base Checkpoint, Dataset Folder, and Output LoRA path.".into();
        return;
    }

    let resolution = lt.resolution.trim().parse::<usize>().unwrap_or(512).max(64);
    let rank = lt.rank.trim().parse::<usize>().unwrap_or(8).max(1);
    let alpha = lt.alpha.trim().parse::<f32>().unwrap_or(8.0);
    let steps = lt.steps.trim().parse::<usize>().unwrap_or(100).max(1);
    let micro_batches = lt.micro_batches.trim().parse::<usize>().unwrap_or(1).max(1);
    let learning_rate = lt.learning_rate.trim().parse::<f64>().unwrap_or(1e-4);
    let min_snr_gamma = if lt.min_snr_gamma.trim().is_empty() {
        None
    } else {
        lt.min_snr_gamma
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| *v > 0.0)
    };
    let preview_interval = lt.preview_interval.trim().parse::<usize>().unwrap_or(0);
    let preview_prompt =
        (!lt.preview_prompt.trim().is_empty()).then(|| lt.preview_prompt.trim().to_string());
    let worker_endpoint = if lt.execution_target == "remote" {
        let ep = if lt.worker_endpoint.trim().is_empty() {
            state.worker_endpoint.trim().to_string()
        } else {
            lt.worker_endpoint.trim().to_string()
        };
        (!ep.is_empty()).then_some(ep)
    } else {
        None
    };

    lt.is_training = true;
    lt.current_step = 0;
    lt.total_steps = steps;
    lt.current_lr = learning_rate;
    lt.loss_points.clear();
    lt.preview_png_bytes = None;
    lt.preview_step = None;
    lt.finished_lora_path = None;
    lt.status_line = if worker_endpoint.is_some() {
        "Connecting to remote zigma-node for TrainImageLora…".into()
    } else {
        "Starting local Diffusion LoRA training…".into()
    };

    let is_video = lt.mode == "video";
    let motion_module_path = (!lt.motion_module_path.trim().is_empty())
        .then(|| PathBuf::from(lt.motion_module_path.trim()));
    let num_frames = lt
        .num_frames
        .trim()
        .parse::<usize>()
        .unwrap_or(8)
        .clamp(2, 64);
    let frame_stride = lt.frame_stride.trim().parse::<usize>().unwrap_or(2).max(1);

    bridge.send(BridgeCommand::StartImageLoraTraining(Box::new(
        ImageLoraLaunch {
            is_video,
            motion_module_path,
            video_train_target: lt.video_train_target.clone(),
            num_frames,
            frame_stride,
            model_path,
            image_dir,
            output_path,
            default_caption: lt.default_caption.clone(),
            resolution,
            micro_batches,
            steps,
            learning_rate,
            grad_clip_norm: 1.0,
            warmup_steps: (steps / 10).min(20),
            rank,
            alpha,
            min_snr_gamma,
            base_storage_f16: lt.base_storage_f16,
            allow_cuda_sdxl: lt.allow_cuda_sdxl,
            preview_interval,
            preview_prompt,
            worker_endpoint,
            seed: state.image_studio.seed.trim().parse::<u64>().unwrap_or(42),
        },
    )));
}
