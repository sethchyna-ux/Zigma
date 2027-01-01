use super::{drag_num, fill_available_width, responsive_field_width};
use crate::bridge::{Bridge, BridgeCommand, TrainingLaunch};
use crate::state::{compute_ema, lttb_downsample, UiState, View};
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, Color32, RichText, TextEdit};
use egui_plot::{Corner, HLine, Legend, Line, LineStyle, Plot, PlotPoints};
use std::path::PathBuf;
use zigma_core::training::{
    ModularTokenizer, Tokenizer, TokenizerConfig, TokenizerKind, TransformerConfig,
};

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    ui_kit::surface_header(
        ui,
        "PAUSABLE HETEROGENEOUS PIPELINE",
        "Distributed Training Studio",
        "Configure Transformer/Vision/Audio architectures, multi-GPU split placement, and live EMA loss telemetry.",
        CardTone::CyanNode,
        |ui| {
            ui_kit::status_pill(
                ui,
                if state.training_running {
                    "TRAINING: ACTIVE"
                } else {
                    "TRAINING: IDLE"
                },
                if state.training_running {
                    CardTone::EmeraldSecure
                } else {
                    CardTone::Neutral
                },
            );
            if let Some(&[_, loss]) = state.loss_points.last() {
                ui_kit::status_pill(ui, &format!("LOSS: {loss:.4}"), CardTone::CyanNode);
            }
        },
    );

    let avail_h = ui.available_height();
    // Always leave room for the loss plot and the always-visible training log.
    let max_top = (avail_h - 300.0).max(110.0);
    let default_top = (avail_h * 0.44).clamp(110.0, max_top);
    let mut total_steps = 100usize;

    egui::Panel::top("training_controls_pane")
        .resizable(true)
        .default_size(default_top)
        .size_range(80.0..=max_top)
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::ScrollArea::vertical()
                .id_salt("training_studio_main_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    fill_available_width(ui);
                    total_steps = draw_training_controls_body(ui, state, bridge);
                });
        });

    egui::CentralPanel::default().show(ui, |ui| {
        fill_available_width(ui);
        let lower_avail_h = ui.available_height();
        let log_height = (lower_avail_h * 0.30).clamp(115.0, 220.0);
        egui::ScrollArea::vertical()
            .id_salt("training_plot_and_log_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                fill_available_width(ui);
                draw_training_loss_plot(ui, state, total_steps, lower_avail_h, log_height);
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);
                draw_training_log(ui, state, log_height);
            });
    });
}

fn draw_training_controls_body(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) -> usize {
    if let Some(ref attached) = state.attached_process {
        ui.horizontal_wrapped(|ui| {
            let kind = if attached.is_external {
                "SYNCED EXTERNAL CLI"
            } else {
                "SYNCED CLI"
            };
            ui.colored_label(
                Color32::from_rgb(80, 200, 120),
                format!(
                    "{kind}: PID {} ({}) | offset {} bytes | {}",
                    attached.pid,
                    attached.run_id,
                    attached.log_offset,
                    if state.attach_read_only {
                        "Read-Only"
                    } else {
                        "Control Enabled (SIGINT pause)"
                    }
                ),
            )
            .on_hover_text(attached.cmdline.join(" "));
            if ui.button("Detach").clicked() {
                bridge.send(BridgeCommand::DetachExternalRun);
            }
        });
        ui.separator();
    }

    if let Some(ref alert) = state.circuit_breaker_triggered.clone() {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(Color32::from_rgb(240, 90, 80), alert);
            if ui.button("Dismiss alert").clicked() {
                state.circuit_breaker_triggered = None;
            }
        });
        ui.separator();
    }

    // --- ROW 1: Top-level Mode & Preset Bar ---
    let is_custom_arch = state.training.model_size == "custom";
    ui.horizontal_wrapped(|ui| {
        ui.label("Mode");
        let prev_mode = state.training.training_mode.clone();
        egui::ComboBox::from_id_salt("training-mode-selector")
            .selected_text(if state.training.training_mode == "vlm" {
                "Vision (VLM)"
            } else {
                "Text LLM"
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.training.training_mode, "text".into(), "Text LLM");
                ui.selectable_value(&mut state.training.training_mode, "vlm".into(), "Vision (VLM)");
            })
            .response
            .on_hover_text("Select Text LLM pretraining or Multimodal Vision-Language (VLM) stage-split training");
        if state.training.training_mode != prev_mode {
            state.to_persisted().save();
        }
        if state.training.training_mode == "vlm" {
            let prev_freeze = state.training.freeze_llm;
            ui.checkbox(&mut state.training.freeze_llm, "Stage 1 (--freeze-llm)")
                .on_hover_text("Stage 1: freeze LLM weights and train ViT + mm_proj only; uncheck for Stage 2 joint fine-tuning");
            if state.training.freeze_llm != prev_freeze {
                state.to_persisted().save();
            }
            if ui.button("📈 Load VLM Curve").clicked() {
                bridge.send(BridgeCommand::LoadLatestDbRun {
                    preset: "vlm".into(),
                });
            }
        }
        ui.separator();

        ui.label("Preset");
        egui::ComboBox::from_id_salt("model-preset")
            .selected_text(&state.training.model_size)
            .show_ui(ui, |ui| {
                for preset in [
                    "fast-300ms",
                    "micro",
                    "default",
                    "15m",
                    "15m-bpe",
                    "50m",
                    "custom",
                ] {
                    if ui
                        .selectable_value(&mut state.training.model_size, preset.into(), preset)
                        .clicked()
                    {
                        state.training.apply_preset(preset);
                    }
                }
            })
            .response
            .on_hover_text("Select an architecture preset (micro, 15m, 50m) or choose custom to edit dimensions manually");
        ui.label("Backend");
        egui::ComboBox::from_id_salt("training-backend")
            .selected_text(match state.training.backend.as_str() {
                "metal" => "Native Metal (MPS + FA2)",
                "native-cuda" => "Native CUDA (cuBLAS + FA2)",
                "wgpu" => "WGPU autodiff",
                _ => "CPU / Burn Flex",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.training.backend,
                    "metal".into(),
                    "Native Metal (MPS + FA2)",
                );
                ui.selectable_value(
                    &mut state.training.backend,
                    "native-cuda".into(),
                    "Native CUDA (cuBLAS + FA2)",
                );
                ui.selectable_value(&mut state.training.backend, "wgpu".into(), "WGPU autodiff");
                ui.selectable_value(&mut state.training.backend, "cpu".into(), "CPU / Burn Flex");
            })
            .response
            .on_hover_text("Choose Native Metal (MPS + FlashAttention-2 on Apple Silicon), Native CUDA (cuBLAS + FA2), Burn WGPU, or Burn Flex CPU");
        ui.label("Tokenizer");
        egui::ComboBox::from_id_salt("tokenizer")
            .selected_text(&state.training.tokenizer)
            .show_ui(ui, |ui| {
                for value in [
                    "auto",
                    "byte",
                    "char",
                    "bpe",
                    "gpt2-bpe",
                    "hf",
                    "hf-bpe",
                    "wordpiece",
                    "unigram",
                    "wordlevel",
                    "corpus-bpe",
                    "byte-patch",
                ] {
                    if ui
                        .selectable_value(&mut state.training.tokenizer, value.into(), value)
                        .clicked()
                    {
                        match value {
                            "byte" => {
                                state.training.tokenizer_path.clear();
                                state.training.vocab_size = "256".into();
                            }
                            "byte-patch" => {
                                state.training.tokenizer_path.clear();
                                state.training.vocab_size = "261".into();
                            }
                            "bpe" | "gpt2-bpe" => {
                                if state.training.tokenizer_path.trim().is_empty() {
                                    state.training.vocab_size = "50257".into();
                                } else {
                                    let cfg = TokenizerConfig::new(
                                        TokenizerKind::Auto,
                                        Some(PathBuf::from(state.training.tokenizer_path.trim())),
                                    );
                                    if let Ok(tok) = ModularTokenizer::load(cfg) {
                                        state.training.vocab_size = tok.vocab_size().to_string();
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            })
            .response
            .on_hover_text("Tokenization mode: byte (256), char, or BPE (tokenizer.json / GPT-2)");
        if state.training.tokenizer == "byte-patch" {
            ui.horizontal(|ui| {
                ui.label("Layout");
                egui::ComboBox::from_id_salt("training-byte-layout")
                    .selected_text(state.training.patch_layout.clone())
                    .show_ui(ui, |ui| {
                        for layout in ["byte-grid", "patch-pooled"] {
                            ui.selectable_value(
                                &mut state.training.patch_layout,
                                layout.into(),
                                layout,
                            );
                        }
                    });
                ui.label("Patch stride");
                ui.add(egui::TextEdit::singleline(&mut state.training.patch_stride).desired_width(52.0));
                ui.checkbox(&mut state.training.patch_utf8_safe, "UTF-8 safe boundaries");
            });
            egui::ComboBox::from_id_salt("training-byte-denoise")
                .selected_text(format!("Denoising: {}", state.training.denoise_mode))
                .show_ui(ui, |ui| {
                    for mode in ["off", "patch-span", "block-byte", "noisy-byte", "latent-patch"] {
                        ui.selectable_value(&mut state.training.denoise_mode, mode.into(), mode);
                    }
                });
            match state.training.denoise_mode.as_str() {
                "patch-span" | "block-byte" => {
                    ui.horizontal(|ui| {
                        ui.label("Mask ratio");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_mask_ratio)
                                .desired_width(56.0),
                        );
                    });
                }
                "noisy-byte" => {
                    ui.horizontal(|ui| {
                        ui.label("Swap prob");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_swap_prob)
                                .desired_width(56.0),
                        );
                        ui.label("Drop prob");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_drop_prob)
                                .desired_width(56.0),
                        );
                        ui.label("Typo prob");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_typo_prob)
                                .desired_width(56.0),
                        );
                    });
                }
                "latent-patch" => {
                    ui.horizontal(|ui| {
                        ui.label("Latent sigma");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_latent_sigma)
                                .desired_width(56.0),
                        );
                        ui.label("Latent dropout");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.training.denoise_latent_dropout)
                                .desired_width(56.0),
                        );
                    });
                }
                _ => {}
            }
        }
        ui.label("Boundary");
        let prev_boundary = state.training.boundary_dtype.clone();
        egui::ComboBox::from_id_salt("training-boundary-dtype")
            .selected_text(match state.training.boundary_dtype.as_str() {
                "f32" => "FP32 (exact)",
                "fp16" => "FP16 (Pascal wire)",
                "int8" => "INT8 (3.8x smaller, block-64)",
                _ => "BF16 (2x smaller)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.training.boundary_dtype,
                    "bf16".into(),
                    "BF16 (2x smaller)",
                );
                ui.selectable_value(
                    &mut state.training.boundary_dtype,
                    "fp16".into(),
                    "FP16 (Pascal wire)",
                );
                ui.selectable_value(
                    &mut state.training.boundary_dtype,
                    "int8".into(),
                    "INT8 (3.8x smaller, block-64)",
                );
                ui.selectable_value(
                    &mut state.training.boundary_dtype,
                    "f32".into(),
                    "FP32 (exact)",
                );
            })
            .response
            .on_hover_text(
                "Precision for distributed gRPC pipeline boundary activations and gradients (--boundary-dtype)",
            );
        if state.training.boundary_dtype != prev_boundary {
            state.to_persisted().save();
        }
        ui.label("Ckpt");
        egui::ComboBox::from_id_salt("training-grad-ckpt")
            .selected_text(match state.training.gradient_checkpointing.as_str() {
                "on" => "On (low VRAM)",
                "off" => "Off (fast)",
                _ => "Auto (fast)",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.training.gradient_checkpointing,
                    "auto".into(),
                    "Auto (fast)",
                );
                ui.selectable_value(
                    &mut state.training.gradient_checkpointing,
                    "on".into(),
                    "On (low VRAM)",
                );
                ui.selectable_value(
                    &mut state.training.gradient_checkpointing,
                    "off".into(),
                    "Off (fast)",
                );
            })
            .response
            .on_hover_text("Stage 1 gradient checkpointing (--gradient-checkpointing)");
        ui.label("AMP");
        egui::ComboBox::from_id_salt("training-amp-mode")
            .selected_text(match state.training.amp.as_str() {
                "fp16" => "FP16 (M4)",
                _ => "FP32",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.training.amp, "fp16".into(), "FP16 (M4)");
                ui.selectable_value(&mut state.training.amp, "fp32".into(), "FP32");
            })
            .response
            .on_hover_text("Stage 1 mixed-precision compute (--amp); FP32 master weights & norms");
        if state.training.distributed {
            ui.label("Worker");
            egui::ComboBox::from_id_salt("training-worker-backend")
                .selected_text(match state.training.worker_backend.as_str() {
                    "native-cuda" => "Native CUDA (cuBLAS+FA2)",
                    "metal" => "Native Metal (MPS+FA2)",
                    "cuda" => "CUDA",
                    "wgpu" => "WGPU",
                    "cpu" => "CPU",
                    _ => "Auto",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.training.worker_backend, "auto".into(), "Auto");
                    ui.selectable_value(
                        &mut state.training.worker_backend,
                        "native-cuda".into(),
                        "Native CUDA (cuBLAS+FA2)",
                    );
                    ui.selectable_value(
                        &mut state.training.worker_backend,
                        "metal".into(),
                        "Native Metal (MPS+FA2)",
                    );
                    ui.selectable_value(&mut state.training.worker_backend, "wgpu".into(), "WGPU");
                    ui.selectable_value(&mut state.training.worker_backend, "cuda".into(), "CUDA");
                    ui.selectable_value(&mut state.training.worker_backend, "cpu".into(), "CPU");
                })
                .response
                .on_hover_text("Remote zigma-node compute backend (--worker-backend)");
        }
        let dist_changed = ui
            .checkbox(&mut state.training.distributed, "Distributed pipeline")
            .on_hover_text("Split layers or tensor rows between this coordinator and a remote zigma-node gRPC worker")
            .changed();
        if dist_changed {
            if state.training.distributed
                && state.training.worker.trim().is_empty()
                && !state.worker_endpoint.trim().is_empty()
            {
                state.training.worker = state.worker_endpoint.clone();
            } else if !state.training.distributed
                && !state.training.execution_plan.trim().is_empty()
                && state
                    .planner_plan
                    .as_ref()
                    .map(|p| p.memory_plan.devices.len() > 1)
                    .unwrap_or(true)
            {
                // Avoid carrying a multi-device --from-plan into local single-node training.
                state.training.execution_plan.clear();
            }
        }
    });

    // --- ROW 1B: Distributed Pipeline Partition & Split Controls ---
    if state.training.distributed {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Distributed topology:")
                        .strong()
                        .color(Color32::from_rgb(100, 200, 255)),
                );
                ui.label("Split mode");
                egui::ComboBox::from_id_salt("training-split-mode")
                    .selected_text(match state.training.split_mode.as_str() {
                        "row" => "Tensor / row",
                        _ => "Layer pipeline",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.training.split_mode,
                            "layer".into(),
                            "Layer pipeline",
                        );
                        ui.selectable_value(
                            &mut state.training.split_mode,
                            "row".into(),
                            "Tensor / row",
                        );
                    });

                if state.training.split_mode == "layer" {
                    let total_layers = state.training.layers.parse::<usize>().unwrap_or(2).max(1);
                    let max_split = (total_layers.saturating_sub(1)).max(1);
                    let current_split = state
                        .training
                        .stage_split_layer
                        .trim()
                        .parse::<usize>()
                        .unwrap_or(1);
                    if current_split < 1 || current_split > max_split {
                        state.training.stage_split_layer =
                            current_split.clamp(1, max_split).to_string();
                    }

                    ui.label("Split layer");
                    let split_enabled = !state.training_running && total_layers >= 2;
                    ui.add_enabled_ui(split_enabled, |ui| {
                        let response = ui.horizontal(|ui| {
                            drag_num(
                                ui,
                                &mut state.training.stage_split_layer,
                                1..=max_split,
                                1.0,
                                None,
                                None,
                            );
                        });
                        if state.training_running {
                            response.response.on_hover_text(
                                "Pipeline stage split is locked while a training session is active.",
                            );
                        } else if total_layers <= 2 {
                            response.response.on_hover_text(
                                "Model has 2 layers (L0 & L1) - only 1 pipeline split is possible (L0 <-> L1). Use custom architecture or a larger preset (>= 4 layers) to adjust split position.",
                            );
                        }
                    });
                    let split_val = state
                        .training
                        .stage_split_layer
                        .parse::<usize>()
                        .unwrap_or(1)
                        .clamp(1, max_split);
                    let partition_tag = if total_layers <= 1 {
                        "(need >=2 layers for pipeline split)".to_string()
                    } else if split_val == 1 && total_layers == 2 {
                        "Stage 0 / Local: L0 (1 layer) <-> Stage 1 / Worker: L1 (1 layer) [fixed for 2-layer model]".to_string()
                    } else {
                        format!(
                            "Stage 0 / Local: L0..L{} ({} layers) <-> Stage 1 / Worker: L{}..L{} ({} layers)",
                            split_val.saturating_sub(1),
                            split_val,
                            split_val,
                            total_layers.saturating_sub(1),
                            total_layers.saturating_sub(split_val)
                        )
                    };
                    let tag_label = ui.label(
                        RichText::new(partition_tag)
                            .color(Color32::from_rgb(130, 220, 255))
                            .size(11.5),
                    );
                    if total_layers <= 2 {
                        tag_label.on_hover_text(
                            "With 2 layers, Stage 0 executes Layer 0 and Stage 1 executes Layer 1. Select a larger preset (e.g. default, 15m, 50m) to unlock multi-layer splits.",
                        );
                    }

                    let b: usize = state.training.batch_size.parse().unwrap_or(4);
                    let s: usize = state.training.seq_len.parse().unwrap_or(64);
                    let d: usize = state.training.d_model.parse().unwrap_or(64);
                    let boundary_bytes = b * s * d * 4;
                    let boundary_kib = boundary_bytes as f64 / 1024.0;
                    ui.label(
                        RichText::new(format!(
                            "[boundary: [{}, {}, {}] = {:.1} KiB f32, {:.1} KiB bf16]",
                            b, s, d, boundary_kib, boundary_kib / 2.0
                        ))
                        .color(Color32::from_rgb(170, 180, 200))
                        .size(11.0),
                    );
                } else {
                    ui.label("Tensor split");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.training.tensor_split)
                            .desired_width(70.0)
                            .hint_text("1,1"),
                    );
                    for preset in ["1,1", "2,1", "3,1"] {
                        if ui.small_button(preset).clicked() {
                            state.training.tensor_split = preset.to_string();
                        }
                    }
                    ui.label(
                        RichText::new("(e.g. 1,1 splits heads/d_ff evenly between local & worker)")
                            .color(Color32::from_rgb(140, 140, 140))
                            .size(11.0),
                    );
                }
            });
        });
    }

    // --- ROW 2: Safety & Circuit Breaker Toggles ---
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(
            &mut state.circuit_breaker_enabled,
            "Auto-pause & snapshot if loss > 3x moving avg or NaN",
        )
        .on_hover_text("Automatically pauses training and saves an atomic checkpoint if loss spikes >3x EMA or becomes NaN");
        ui.add_space(8.0);
        ui.checkbox(
            &mut state.preflight_security_gate,
            "Pre-flight SecretGuardrail + SHA-256 dataset gate",
        )
        .on_hover_text("Scans text/JSONL datasets for leaked secrets/keys, checks .bin sidecars, and verifies expected SHA-256 before launching");
    });
    ui.horizontal(|ui| {
        ui.label("Expected SHA-256");
        ui.add(
            egui::TextEdit::singleline(&mut state.training.expected_data_sha256)
                .desired_width(360.0)
                .hint_text("optional sha256:... for pre-flight & CLI check"),
        );
        if ui
            .add_enabled(
                !state.dataset_fingerprint.is_empty(),
                egui::Button::new("Pin current"),
            )
            .on_hover_text(
                "Copy the currently inspected dataset fingerprint into expected_data_sha256",
            )
            .clicked()
        {
            state.training.expected_data_sha256 = state.dataset_fingerprint.clone();
        }
        if ui
            .add_enabled(
                !state.training.expected_data_sha256.trim().is_empty(),
                egui::Button::new("Clear"),
            )
            .on_hover_text("Clear expected SHA-256 restriction")
            .clicked()
        {
            state.training.expected_data_sha256.clear();
        }
    });

    ui.separator();

    if !state.datasets.is_empty() {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Quick Dataset:")
                    .color(Color32::from_rgb(100, 180, 240))
                    .size(12.0),
            );
            egui::ComboBox::from_id_salt("quick-dataset-picker")
                .selected_text(
                    state
                        .datasets
                        .iter()
                        .find(|d| d.path.display().to_string() == state.training.data)
                        .map(|d| d.file_name.as_str())
                        .unwrap_or("Select from scanned datasets…"),
                )
                .show_ui(ui, |ui| {
                    for d in &state.datasets {
                        let path_str = d.path.display().to_string();
                        let is_active = state.training.data == path_str;
                        let item_text = format!("{} ({})", d.file_name, d.format.badge_name());
                        if ui.selectable_label(is_active, item_text).clicked() {
                            if state.training.data != path_str {
                                state.training.data = path_str;
                                state.training.expected_data_sha256.clear();
                            }
                            if let Some(ref hash) = d.sha256 {
                                state.dataset_fingerprint = hash.clone();
                            }
                        }
                    }
                });
            if ui.small_button("Manage Datasets ↗").clicked() {
                state.view = View::Datasets;
            }
        });
        ui.add_space(4.0);
    }

    // --- SECTION 1: Two-Column File Paths & Endpoints Grid (Responsive + Horizontal Scroll Fallback) ---
    let path_field_w = ((ui.available_width() - 400.0) * 0.5).clamp(170.0, 275.0);
    egui::ScrollArea::horizontal()
        .id_salt("training_paths_grid_hscroll")
        .auto_shrink([false, true])
        .show(ui, |ui| {
            egui::Grid::new("training_paths_grid")
                .num_columns(4)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
            if state.training.training_mode == "vlm" {
                ui.label("Vision data");
                path_with_file_or_folder_browse(
                    ui,
                    &mut state.training.vision_data,
                    path_field_w,
                    "data/vision folder or captions.jsonl",
                    "Choose VLM vision dataset folder or manifest",
                );

                ui.label("Val vision data");
                path_with_file_or_folder_browse(
                    ui,
                    &mut state.training.val_vision_data,
                    path_field_w,
                    "optional val vision folder or .jsonl",
                    "Choose validation VLM dataset",
                );
                ui.end_row();

                ui.label("Vision ckpt dir");
                path_with_browse(
                    ui,
                    &mut state.training.vision_checkpoint,
                    path_field_w,
                    "./checkpoints/vision_lora",
                    "Choose Vision/mm_proj checkpoint dir",
                    true,
                );

                ui.label("Vision LR / LLM LR");
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut state.training.vision_lr)
                            .desired_width(110.0)
                            .hint_text("1e-4 (vision)"),
                    );
                    ui.label("/");
                    ui.add(
                        TextEdit::singleline(&mut state.training.llm_lr)
                            .desired_width(110.0)
                            .hint_text("2e-5 (llm)"),
                    );
                });
                ui.end_row();

                ui.label("CLIP vision tower");
                path_with_browse(
                    ui,
                    &mut state.training.clip_vision_model,
                    path_field_w,
                    "optional CLIP .safetensors (blank = scratch ViT)",
                    "Choose pretrained CLIP vision .safetensors",
                    false,
                );

                ui.label("CLIP preset");
                ui.horizontal(|ui| {
                    let clip_models = discover_local_clip_vision_models();
                    let current = state.training.clip_vision_model.trim().to_string();
                    let selected_label = if current.is_empty() {
                        "None (From-Scratch Burn ViT)".to_string()
                    } else {
                        clip_models
                            .iter()
                            .find(|(_, path)| path == &current)
                            .map(|(label, _)| label.clone())
                            .unwrap_or_else(|| {
                                PathBuf::from(&current)
                                    .parent()
                                    .and_then(|p| p.file_name())
                                    .and_then(|n| n.to_str())
                                    .map(|s| format!("Custom ({s})"))
                                    .unwrap_or_else(|| "Custom CLIP".to_string())
                            })
                    };
                    egui::ComboBox::from_id_salt("vlm-clip-preset-picker")
                        .width(210.0)
                        .selected_text(selected_label)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(current.is_empty(), "None (From-Scratch Burn ViT)")
                                .clicked()
                            {
                                state.training.clip_vision_model.clear();
                                state.to_persisted().save();
                            }
                            for (label, path) in &clip_models {
                                if ui.selectable_label(&current == path, label).clicked() {
                                    state.training.clip_vision_model = path.clone();
                                    state.to_persisted().save();
                                }
                            }
                        })
                        .response
                        .on_hover_text(
                            "Select a local pretrained OpenAI CLIP vision safetensors tower under models/vision/ (freezes CLIP & trains a 2-layer GELU mm_proj)",
                        );
                    if !current.is_empty() && ui.small_button("Clear").clicked() {
                        state.training.clip_vision_model.clear();
                        state.to_persisted().save();
                    }
                });
                ui.end_row();

                let using_clip = !state.training.clip_vision_model.trim().is_empty();
                ui.label("ViT geometry");
                ui.add_enabled_ui(!using_clip, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("img");
                        ui.add(
                            TextEdit::singleline(&mut state.training.vision_image_size)
                                .desired_width(44.0),
                        );
                        ui.label("patch");
                        ui.add(
                            TextEdit::singleline(&mut state.training.vision_patch_size)
                                .desired_width(36.0),
                        );
                        ui.label("dim");
                        ui.add(
                            TextEdit::singleline(&mut state.training.vision_dim)
                                .desired_width(48.0),
                        );
                        ui.label("L");
                        ui.add(
                            TextEdit::singleline(&mut state.training.vision_layers)
                                .desired_width(32.0),
                        );
                        ui.label("H");
                        ui.add(
                            TextEdit::singleline(&mut state.training.vision_heads)
                                .desired_width(32.0),
                        );
                    });
                })
                .response
                .on_disabled_hover_text(
                    "Geometry is read automatically from the selected CLIP tower's config.json",
                );
                ui.label("");
                let stage_summary = match (using_clip, state.training.freeze_llm) {
                    (true, true) => {
                        "Stage 1: Frozen CLIP + 2-layer GELU mm_proj update; LLM frozen"
                    }
                    (true, false) => {
                        "Stage 2: Frozen CLIP + joint mm_proj & LLM fine-tuning"
                    }
                    (false, true) => "Stage 1: ViT + mm_proj update; LLM weights frozen",
                    (false, false) => "Stage 2: Joint ViT + mm_proj + LLM fine-tuning",
                };
                ui.label(
                    RichText::new(stage_summary)
                        .small()
                        .color(if using_clip {
                            Color32::from_rgb(134, 239, 172)
                        } else {
                            Color32::from_gray(195)
                        }),
                );
                ui.end_row();
            } else {
                ui.label("Training data");
                if path_with_browse(
                    ui,
                    &mut state.training.data,
                    path_field_w,
                    "data/train.txt or .bin",
                    "Choose training data",
                    false,
                ) {
                    state.training.expected_data_sha256.clear();
                }

                ui.label("Validation data");
                path_with_browse(
                    ui,
                    &mut state.training.val_data,
                    path_field_w,
                    "optional data/val.txt",
                    "Choose validation data",
                    false,
                );
                ui.end_row();
            }

            ui.label("Checkpoint dir");
            if path_with_browse(
                ui,
                &mut state.training.checkpoint_dir,
                path_field_w,
                "./checkpoints",
                "Choose checkpoint directory",
                true,
            ) {
                let dir_str = state.training.checkpoint_dir.clone();
                state.checkpoints_dir = dir_str.clone();
                state.record_recent_checkpoint_dir(&dir_str);
                state.to_persisted().save();
                bridge.send(BridgeCommand::SetCheckpointWatchDir {
                    dir: PathBuf::from(dir_str.trim()),
                    auto_watch: state.auto_watch_checkpoints,
                });
            }

            ui.label("Execution plan");
            if path_with_browse(
                ui,
                &mut state.training.execution_plan,
                path_field_w,
                "optional plans/split_plan.json",
                "Choose execution plan JSON",
                false,
            ) {
                let plan_path = state.training.execution_plan.trim().to_string();
                state.to_persisted().save();
                if !plan_path.is_empty() {
                    state.planner_plan_path = plan_path.clone();
                    state.apply_loaded_plan_to_training = true;
                    bridge.send(BridgeCommand::LoadPlan(PathBuf::from(plan_path)));
                }
            }
            ui.end_row();

            ui.label("Exact resume");
            if path_with_browse(
                ui,
                &mut state.training.resume,
                path_field_w,
                "Exact resume checkpoint.json or tensors.zbin",
                "Choose checkpoint for exact resume",
                false,
            ) {
                let raw = state.training.resume.clone();
                if state.populate_from_checkpoint_path(&raw, true) {
                    bridge.send(BridgeCommand::SetCheckpointWatchDir {
                        dir: PathBuf::from(state.training.checkpoint_dir.trim()),
                        auto_watch: state.auto_watch_checkpoints,
                    });
                } else {
                    state.training.warm_start.clear();
                }
            }

            ui.label("Warm start");
            if path_with_browse(
                ui,
                &mut state.training.warm_start,
                path_field_w,
                "Warm start checkpoint.json or tensors.zbin",
                "Choose checkpoint for warm start",
                false,
            ) {
                let raw = state.training.warm_start.clone();
                if state.populate_from_checkpoint_path(&raw, false) {
                    bridge.send(BridgeCommand::SetCheckpointWatchDir {
                        dir: PathBuf::from(state.training.checkpoint_dir.trim()),
                        auto_watch: state.auto_watch_checkpoints,
                    });
                } else {
                    state.training.resume.clear();
                }
            }
            ui.end_row();

            ui.label("Worker endpoint");
            ui.horizontal(|ui| {
                let response = ui.add(
                    TextEdit::singleline(&mut state.training.worker)
                        .desired_width(path_field_w.min(240.0))
                        .hint_text("http://127.0.0.1:50051"),
                );
                if response.changed() && !state.training.worker.trim().is_empty() {
                    state.training.distributed = true;
                }
                if !state.worker_endpoint.trim().is_empty()
                    && state.training.worker.trim() != state.worker_endpoint.trim()
                    && ui.button("Use probed").clicked()
                {
                    state.training.worker = state.worker_endpoint.trim().to_string();
                    state.training.distributed = true;
                }
                if crate::rpc_token::is_configured() {
                    ui.colored_label(Color32::from_rgb(80, 200, 120), "🔒 Token active")
                        .on_hover_text(
                            "RPC auth token is configured and will be transmitted via gRPC Authorization metadata.",
                        );
                }
            });

            ui.label("RPC Auth Token");
            ui.horizontal(|ui| {
                let mut token_val = crate::rpc_token::get().unwrap_or_default();
                let resp = ui.add(
                    TextEdit::singleline(&mut token_val)
                        .password(true)
                        .desired_width((path_field_w - 50.0).clamp(130.0, 180.0))
                        .hint_text("Set bearer token"),
                );
                if resp.changed() {
                    crate::rpc_token::set(&token_val);
                }
                if ui
                    .button("Save")
                    .on_hover_text("Persist token into .zigma/rpc_token (0600)")
                    .clicked()
                {
                    let token_to_save = token_val.trim();
                    let opt = (!token_to_save.is_empty()).then_some(token_to_save);
                    match crate::rpc_token::save_workspace_token(opt) {
                        Ok(()) => {
                            state.last_error = None;
                        }
                        Err(err) => {
                            state.last_error = Some(format!("RPC token save failed: {err}"));
                        }
                    }
                }
            });
            ui.end_row();

            ui.label("Tokenizer JSON");
            if path_with_browse(
                ui,
                &mut state.training.tokenizer_path,
                path_field_w.min(210.0),
                "optional tokenizer.json",
                "Choose BPE tokenizer JSON",
                false,
            ) {
                let trimmed = state.training.tokenizer_path.trim();
                if !trimmed.is_empty() {
                    let config = TokenizerConfig::new(
                        TokenizerKind::Auto,
                        Some(std::path::PathBuf::from(trimmed)),
                    );
                    match ModularTokenizer::load(config) {
                        Ok(tokenizer) => {
                            state.training.tokenizer = "auto".into();
                            state.training.vocab_size = tokenizer.vocab_size().to_string();
                            state.last_error = None;
                        }
                        Err(error) => {
                            state.last_error = Some(format!("Tokenizer: {error}"));
                        }
                    }
                }
            }

            ui.label("LoRA patches").on_hover_text(
                "Optional JSON array of LoraPatch entries (--lora-patches). For --train, set Planner LoRA Application to 'Immediate patch'; cannot be combined with Exact resume.",
            );
            if path_with_browse(
                ui,
                &mut state.training.lora_patches,
                path_field_w,
                "optional lora_patches.json",
                "Choose LoRA patches JSON",
                false,
            ) {
                state.to_persisted().save();
            }
            ui.end_row();

            ui.label("Labeled tokenizer");
            crate::views::tokenizers::draw_labeled_tokenizer_picker(
                ui,
                state,
                "training_labeled_tokenizer_picker",
                crate::views::tokenizers::TokenizerPickerTarget::Training,
            );
            ui.label("");
            let has_resume_or_warm = !state.training.resume.trim().is_empty()
                || !state.training.warm_start.trim().is_empty();
            if ui
                .add_enabled(
                    has_resume_or_warm,
                    egui::Button::new("Clear resume / warm start"),
                )
                .clicked()
            {
                state.training.resume.clear();
                state.training.warm_start.clear();
            }
            ui.end_row();
                });
        });

    ui.add_space(6.0);

    // --- SECTION 2: Compact Numeric Hyperparameters Grid (DragValues) ---
    // Six columns (three label/value pairs per row) keep every control visible even
    // at the minimum window width; the previous eight-column layout clipped the
    // right-most fields (notably Vocab size).
    egui::Grid::new("training_hyperparams_grid")
        .num_columns(6)
        .spacing([14.0, 6.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label("Steps");
            drag_num(
                ui,
                &mut state.training.steps,
                1..=10_000_000,
                10.0,
                None,
                None,
            );

            ui.label("Context");
            drag_num(ui, &mut state.training.seq_len, 8..=32_768, 8.0, None, None);

            ui.label("Batch size");
            drag_num(
                ui,
                &mut state.training.batch_size,
                1..=2048,
                1.0,
                None,
                None,
            );
            ui.end_row();

            ui.label("Micro-batches");
            drag_num(
                ui,
                &mut state.training.micro_batches,
                1..=512,
                1.0,
                None,
                None,
            );

            ui.label("Ckpt interval");
            drag_num(
                ui,
                &mut state.training.interval,
                1..=100_000,
                5.0,
                None,
                None,
            );

            ui.label("Keep ckpts");
            drag_num(ui, &mut state.training.keep, 1..=100, 1.0, None, None);
            ui.end_row();

            ui.label("Eval interval");
            drag_num(
                ui,
                &mut state.training.eval_interval,
                0..=100_000,
                5.0,
                None,
                None,
            );

            ui.label("Eval steps");
            drag_num(
                ui,
                &mut state.training.eval_steps,
                1..=10_000,
                1.0,
                None,
                None,
            );

            ui.label("d_model");
            ui.add_enabled_ui(is_custom_arch && !state.training_running, |ui| {
                drag_num(ui, &mut state.training.d_model, 16..=8192, 16.0, None, None);
            });
            ui.end_row();

            ui.label("Layers");
            ui.add_enabled_ui(is_custom_arch && !state.training_running, |ui| {
                drag_num(ui, &mut state.training.layers, 1..=128, 1.0, None, None);
            });

            ui.label("Heads");
            ui.add_enabled_ui(is_custom_arch && !state.training_running, |ui| {
                drag_num(ui, &mut state.training.heads, 1..=128, 1.0, None, None);
            });

            ui.label("d_ff");
            ui.add_enabled_ui(is_custom_arch && !state.training_running, |ui| {
                drag_num(ui, &mut state.training.d_ff, 32..=32_768, 32.0, None, None);
            });
            ui.end_row();

            ui.label("Vocab size");
            ui.add_enabled_ui(is_custom_arch && !state.training_running, |ui| {
                drag_num(
                    ui,
                    &mut state.training.vocab_size,
                    64..=256_000,
                    16.0,
                    None,
                    None,
                );
            });

            ui.label("Seed");
            drag_num(ui, &mut state.training.seed, 0..=u64::MAX, 1.0, None, None);

            ui.label("Parameters");
            match config_from_form(&state.training).map(|config| config.parameter_count()) {
                Ok(count) => {
                    ui.label(
                        RichText::new(format!("{count} ({:.2}M)", count as f64 / 1_000_000.0))
                            .strong()
                            .color(Color32::from_rgb(130, 200, 255)),
                    );
                }
                Err(_) => {
                    ui.colored_label(Color32::RED, "Invalid dimensions");
                }
            }
            ui.end_row();

            ui.label("Learning rate");
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut state.training.learning_rate)
                            .desired_width(68.0)
                            .hint_text("3e-4"),
                    )
                    .on_hover_text(
                        "Optimizer learning rate (--learning-rate / --lr), e.g. 3e-4 or 1e-4",
                    )
                    .changed()
                {
                    state.to_persisted().save();
                }
                for preset in ["1e-4", "3e-4", "1e-3"] {
                    if ui.small_button(preset).clicked() {
                        state.training.learning_rate = preset.into();
                        state.to_persisted().save();
                    }
                }
            });
            ui.label("Grad clip");
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut state.training.grad_clip)
                            .desired_width(52.0)
                            .hint_text("1.0"),
                    )
                    .on_hover_text(
                        "Global gradient L2 norm clipping threshold (--grad-clip). Set 0 to disable.",
                    )
                    .changed()
                {
                    state.to_persisted().save();
                }
                for preset in ["0", "0.5", "1.0"] {
                    if ui.small_button(preset).clicked() {
                        state.training.grad_clip = preset.into();
                        state.to_persisted().save();
                    }
                }
            });
            ui.label("");
            ui.label("");
            ui.end_row();
        });

    ui.add_space(6.0);

    // --- SECTION 3: Action Controls & Live Progress Bar ---
    ui.horizontal(|ui| {
        let can_launch = !state.training_running && state.attached_process.is_none();
        if ui
            .add_enabled(can_launch, egui::Button::new("▶ Start new run"))
            .on_hover_text("Starts a fresh run from step 0 (ignores and clears Exact resume path)")
            .clicked()
        {
            state.training.resume.clear();
            state.training.warm_start.clear();
            start_training(state, bridge, false, false);
        }
        if ui
            .add_enabled(
                can_launch && !state.training.resume.trim().is_empty(),
                egui::Button::new("↻ Exact resume"),
            )
            .clicked()
        {
            start_training(state, bridge, true, false);
        }
        if ui
            .add_enabled(
                can_launch && !state.training.warm_start.trim().is_empty(),
                egui::Button::new("⚡ Warm start"),
            )
            .clicked()
        {
            start_training(state, bridge, false, true);
        }

        let can_pause_external = state
            .attached_process
            .as_ref()
            .filter(|_| !state.attach_read_only)
            .map(|proc_state| proc_state.pid);
        if ui
            .add_enabled(
                state.training_running || can_pause_external.is_some(),
                egui::Button::new("⏸ Pause & save checkpoint"),
            )
            .clicked()
        {
            if state.training_running {
                bridge.send(BridgeCommand::PauseTraining);
            } else if let Some(pid) = can_pause_external {
                bridge.send(BridgeCommand::PauseExternalRun(pid));
            }
        }
        if ui
            .button("🛑 Kill CLI")
            .on_hover_text(
                "Force-terminate any running or stuck zigma-cli training process and detach",
            )
            .clicked()
        {
            state.training_running = false;
            state.attached_process = None;
            bridge.send(BridgeCommand::KillAllCliRuns);
        }
        if ui
            .button("🧹 Flush Stale")
            .on_hover_text("Flush dead/stale CLI run records from SQLite and .zigma/runs")
            .clicked()
        {
            bridge.send(BridgeCommand::FlushStaleRuns);
        }
    });

    // Live ETA & Token Budget Progress Bar
    let total_steps = state
        .target_steps
        .max(state.training.steps.parse::<usize>().unwrap_or(0))
        .max(1);
    let seq_len = state.training.seq_len.parse::<usize>().unwrap_or(64);
    let effective_batch = state
        .training
        .batch_size
        .parse::<usize>()
        .unwrap_or(1)
        .max(1);
    let micro = state
        .training
        .micro_batches
        .parse::<usize>()
        .unwrap_or(1)
        .max(1);
    let tokens_per_step = effective_batch
        .saturating_mul(micro)
        .saturating_mul(seq_len);
    let tokens_done = state.current_step.saturating_mul(tokens_per_step);
    let token_budget = total_steps.saturating_mul(tokens_per_step);
    let avg_tps = state.rolling_avg_tok_per_sec();
    let remaining_tokens = token_budget.saturating_sub(tokens_done);
    let eta_text = if avg_tps > 0.0 && state.current_step < total_steps {
        format_eta(remaining_tokens as f64 / avg_tps)
    } else if state.current_step >= total_steps && state.current_step > 0 {
        "00:00:00 (done)".into()
    } else {
        "--:--:--".into()
    };
    let progress = (state.current_step as f32 / total_steps as f32).clamp(0.0, 1.0);
    ui.add(egui::ProgressBar::new(progress).text(format!(
        "Step {}/{} ({:.1}%) · Tokens {}/{} · Avg {:.1} tok/s · ETA {}",
        state.current_step,
        total_steps,
        progress * 100.0,
        tokens_done,
        token_budget,
        avg_tps,
        eta_text
    )));

    ui.horizontal_wrapped(|ui| {
        ui.label(if state.training_running {
            "Training process is running in a background worker."
        } else if state.attached_process.is_some() {
            "Attached to external zigma-cli session."
        } else {
            "Training process is idle."
        });
        ui.separator();
        ui.label(format!("Throughput: {:.1} tok/s", state.tokens_per_second));
        ui.label(format!("Step: {:.1} ms", state.step_time_ms));
        ui.label(format!("LR: {:.3e}", state.learning_rate));
        ui.label(format!("Grad norm: {:.4}", state.gradient_norm));
        let vram_label = if let Some(bytes) = state.live_vram_bytes.filter(|&b| b > 0) {
            format!("VRAM: {:.2} GiB", bytes as f64 / 1024.0 / 1024.0 / 1024.0)
        } else if let Some((used, total)) = ui.ctx().data(|d| {
            d.get_temp::<(Option<u64>, Option<u64>)>(egui::Id::unique("zigma_sysmon_vram_bytes"))
        }) {
            match (used, total) {
                (Some(u), Some(t)) => format!(
                    "VRAM: {}/{} GiB",
                    crate::sysmon::fmt_gib(u),
                    crate::sysmon::fmt_gib(t)
                ),
                (Some(u), None) => format!("VRAM: {} GiB", crate::sysmon::fmt_gib(u)),
                _ => "VRAM: --".into(),
            }
        } else {
            "VRAM: --".into()
        };
        ui.label(vram_label)
            .on_hover_text("Active GPU/VRAM usage (training telemetry or local Metal/GPU monitor)");
        if state.training.distributed {
            ui.label(format!("Boundary: {:.1} KiB", state.boundary_kib));
            ui.label(format!("Worker RPC: {:.1} ms", state.rpc_ms));
        }
    });

    total_steps
}

fn draw_training_log(ui: &mut egui::Ui, state: &mut UiState, log_height: f32) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("Training log · {} lines", state.training_log.len())).strong(),
        );
        ui.separator();
        ui.label(
            RichText::new("Live output · newest first")
                .small()
                .color(Color32::from_rgb(145, 195, 250)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Clear").clicked() {
                state.training_log.clear();
            }
        });
    });
    ui_kit::console_well(ui, None, |ui| {
        egui::ScrollArea::vertical()
            .id_salt("training_log_scroll")
            .auto_shrink([false, false])
            .max_height(log_height)
            .show(ui, |ui| {
                ui.set_min_height(log_height);
                fill_available_width(ui);
                for line in state.training_log.iter().rev().take(200) {
                    ui.label(
                        RichText::new(line)
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                    );
                }
            });
    });
}

fn draw_training_loss_plot(
    ui: &mut egui::Ui,
    state: &mut UiState,
    total_steps: usize,
    lower_avail_h: f32,
    log_height: f32,
) {
    let y_start = ui.cursor().top();
    let targets = compute_model_target_metrics(&state.training);
    let latest_train_loss = state.loss_points.last().map(|p| p[1]);
    let latest_val_loss = state.validation_points.last().map(|p| p[1]);
    let best_val_loss = state
        .validation_points
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let best_val_loss = best_val_loss.is_finite().then_some(best_val_loss);

    // --- SECTION 3.5: Live Perplexity & Parameter-Adjusted Target Metrics ---
    egui::Frame::new()
        .fill(Color32::from_rgb(20, 25, 34))
        .stroke(egui::Stroke::new(1.0, Color32::from_rgb(46, 58, 78)))
        .corner_radius(egui::CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            fill_available_width(ui);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "🎯 {} (V={})",
                        format_param_count(targets.estimated_params),
                        targets.vocab_size
                    ))
                    .strong()
                    .color(Color32::from_rgb(135, 200, 255)),
                );
                ui.separator();

                if let Some(tl) = latest_train_loss {
                    let tppl = tl.clamp(0.0, 20.0).exp();
                    ui.label(
                        RichText::new(format!("Train PPL: {tppl:.2} ({tl:.3})"))
                            .color(Color32::from_rgb(110, 205, 255)),
                    );
                } else {
                    ui.label(RichText::new("Train PPL: --").weak());
                }

                ui.separator();
                if let Some(vl) = latest_val_loss {
                    let vppl = vl.clamp(0.0, 20.0).exp();
                    let val_color = if vl <= targets.great_val_loss {
                        Color32::from_rgb(80, 235, 145)
                    } else if vl <= targets.good_val_loss {
                        Color32::from_rgb(145, 225, 120)
                    } else {
                        Color32::from_rgb(255, 185, 85)
                    };
                    let best_suffix = best_val_loss
                        .map(|b| format!(" · Best {:.2}", b.clamp(0.0, 20.0).exp()))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!("Val PPL: {vppl:.2} ({vl:.3}){best_suffix}"))
                            .strong()
                            .color(val_color),
                    );
                } else {
                    ui.label(RichText::new("Val PPL: --").weak());
                }

                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Good ≤ {:.2} (PPL {:.1}) · Great ≤ {:.2} (PPL {:.1})",
                        targets.good_val_loss,
                        targets.good_val_loss.exp(),
                        targets.great_val_loss,
                        targets.great_val_loss.exp()
                    ))
                    .small()
                    .color(Color32::from_rgb(140, 220, 165)),
                )
                .on_hover_text(
                    "Scaling-law target validation loss & perplexity dynamically adjusted for your active parameter count and vocabulary size.",
                );

                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Run: {} / Chinchilla {}",
                        format_token_count(targets.planned_run_tokens),
                        format_token_count(targets.chinchilla_tokens)
                    ))
                    .small()
                    .weak(),
                );
            });
        });
    ui.add_space(4.0);

    // --- SECTION 4: Plot Controls & Always-On Loss Plot Canvas ---
    let mut reset_plot_bounds = false;
    ui.horizontal_wrapped(|ui| {
        ui.label("EMA smoothing (alpha)");
        if ui
            .add_enabled(state.ema_alpha > 0.0, egui::Button::new("−").small())
            .clicked()
        {
            state.ema_alpha = (state.ema_alpha - 0.05).max(0.0);
        }
        ui.add(egui::Slider::new(&mut state.ema_alpha, 0.0..=0.99).fixed_decimals(2));
        if ui
            .add_enabled(state.ema_alpha < 0.99, egui::Button::new("+").small())
            .clicked()
        {
            state.ema_alpha = (state.ema_alpha + 0.05).min(0.99);
        }
        ui.checkbox(&mut state.plot_log_y, "Log10 Y-axis");
        ui.checkbox(&mut state.lock_x_to_max_steps, "Full step horizon");
        if ui
            .small_button("🧹 Reset Graph")
            .on_hover_text("Clear plotted train/val loss points and reset chart zoom (useful when switching datasets or starting a fresh run)")
            .clicked()
        {
            state.loss_points.clear();
            state.validation_points.clear();
            state.cached_raw_plot.clear();
            state.cached_ema_plot.clear();
            state.cached_val_plot.clear();
            state.cached_plot_key = None;
            state.rolling_tok_per_sec.clear();
            reset_plot_bounds = true;
        }
        ui.label(
            RichText::new(format!(
                "Points: {} raw (LTTB cap {})",
                state.loss_points.len(),
                state.lttb_max_points
            ))
            .small()
            .weak(),
        );
    });

    let plot_key = (
        state.loss_points.len(),
        state.validation_points.len(),
        state.ema_alpha.to_bits(),
        state.lttb_max_points,
        state.plot_log_y,
    );
    if state.cached_plot_key != Some(plot_key) {
        let log_y = state.plot_log_y;
        let transform = |pts: Vec<[f64; 2]>| -> Vec<[f64; 2]> {
            if !log_y {
                return pts;
            }
            pts.into_iter()
                .map(|[x, y]| [x, y.max(1e-6).log10()])
                .collect()
        };
        state.cached_raw_plot =
            transform(lttb_downsample(&state.loss_points, state.lttb_max_points));
        state.cached_ema_plot = transform(lttb_downsample(
            &compute_ema(&state.loss_points, state.ema_alpha),
            state.lttb_max_points,
        ));
        state.cached_val_plot = transform(lttb_downsample(
            &state.validation_points,
            state.lttb_max_points,
        ));
        state.cached_plot_key = Some(plot_key);
    }

    let min_observed_step = state.loss_points.first().map(|p| p[0]).unwrap_or(0.0);
    let max_observed_step = state.loss_points.last().map(|p| p[0]).unwrap_or(100.0);

    let x_max = if state.lock_x_to_max_steps {
        total_steps.max(100) as f64
    } else {
        (max_observed_step * 1.15).max(min_observed_step + 100.0)
    };

    ui.add_space(4.0);
    let controls_h = (ui.cursor().top() - y_start).max(0.0);
    let log_reserve = log_height + 56.0;
    let plot_height = (lower_avail_h - controls_h - log_reserve).clamp(170.0, 420.0);
    let mut plot = Plot::new("training_loss_plot")
        .height(plot_height)
        .legend(Legend::default().position(Corner::RightTop))
        .include_x(min_observed_step)
        .include_x(x_max)
        .include_y(0.0)
        .include_y(if state.plot_log_y { 1.0 } else { 4.0 })
        .set_margin_fraction(egui::vec2(0.01, 0.08))
        .allow_zoom(true)
        .allow_drag(true)
        .x_axis_label("Step")
        .y_axis_label(if state.plot_log_y {
            "log10(Loss)"
        } else {
            "Loss"
        });
    if reset_plot_bounds {
        plot = plot.reset();
    }
    plot.show(ui, |plot_ui| {
        let good_y = if state.plot_log_y {
            targets.good_val_loss.max(1e-6).log10()
        } else {
            targets.good_val_loss
        };
        let great_y = if state.plot_log_y {
            targets.great_val_loss.max(1e-6).log10()
        } else {
            targets.great_val_loss
        };
        plot_ui.hline(
            HLine::new(
                format!(
                    "Target Good ({:.2} / PPL {:.1})",
                    targets.good_val_loss,
                    targets.good_val_loss.exp()
                ),
                good_y,
            )
            .color(Color32::from_rgba_unmultiplied(120, 215, 140, 150))
            .style(LineStyle::dashed_dense()),
        );
        plot_ui.hline(
            HLine::new(
                format!(
                    "Target Great ({:.2} / PPL {:.1})",
                    targets.great_val_loss,
                    targets.great_val_loss.exp()
                ),
                great_y,
            )
            .color(Color32::from_rgba_unmultiplied(70, 235, 165, 190))
            .style(LineStyle::dashed_loose()),
        );
        if !state.cached_raw_plot.is_empty() {
            plot_ui.line(
                Line::new(
                    "Train Loss (Raw)",
                    PlotPoints::from(state.cached_raw_plot.clone()),
                )
                .color(Color32::from_rgba_unmultiplied(
                    palette::VIOLET.r(),
                    palette::VIOLET.g(),
                    palette::VIOLET.b(),
                    140,
                )),
            );
        }
        if !state.cached_ema_plot.is_empty() && state.ema_alpha > 0.0 {
            plot_ui.line(
                Line::new(
                    format!("Train Loss (EMA {:.2})", state.ema_alpha),
                    PlotPoints::from(state.cached_ema_plot.clone()),
                )
                .color(palette::CYAN)
                .width(2.0_f32),
            );
        }
        if !state.cached_val_plot.is_empty() {
            plot_ui.line(
                Line::new(
                    "Validation Loss",
                    PlotPoints::from(state.cached_val_plot.clone()),
                )
                .color(palette::EMERALD)
                .width(2.0_f32),
            );
        }
    });
}

fn discover_local_clip_vision_models() -> Vec<(String, String)> {
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    type ClipModelCache = (Instant, Vec<(String, String)>);
    static CACHE: OnceLock<Mutex<ClipModelCache>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        Mutex::new((
            Instant::now() - Duration::from_secs(60),
            Vec::new(),
        ))
    });
    if let Ok(guard) = cache.lock() {
        if guard.0.elapsed() < Duration::from_secs(5) {
            return guard.1.clone();
        }
    }

    let mut found: Vec<(String, String)> = Vec::new();
    let root = PathBuf::from("models/vision");
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("clip.safetensors")
                    .to_string();
                found.push((name, p.display().to_string()));
            } else if p.is_dir() {
                let dir_name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("clip")
                    .to_string();
                if let Ok(sub_entries) = std::fs::read_dir(&p) {
                    for sub in sub_entries.flatten() {
                        let sp = sub.path();
                        if sp.is_file()
                            && sp
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                        {
                            let fname = sp
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("vision_model.safetensors");
                            found.push((format!("{dir_name} ({fname})"), sp.display().to_string()));
                        }
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    if let Ok(mut guard) = cache.lock() {
        *guard = (Instant::now(), found.clone());
    }
    found
}

fn path_with_browse(
    ui: &mut egui::Ui,
    value: &mut String,
    width: f32,
    hint: &str,
    dialog_title: &str,
    folder: bool,
) -> bool {
    let mut picked = false;
    ui.horizontal(|ui| {
        let dialog_key = format!("training.browse:{dialog_title}");
        if ui.button("Browse…").clicked() {
            if folder {
                crate::file_dialog::pick_folder(ui.ctx(), &dialog_key, Some(dialog_title));
            } else {
                crate::file_dialog::pick_file(ui.ctx(), &dialog_key, Some(dialog_title), &[]);
            }
        }
        if let Some(path) = crate::file_dialog::take(&dialog_key) {
            *value = path.display().to_string();
            picked = true;
        }
        let resp = ui.add(
            TextEdit::singleline(value)
                .desired_width(responsive_field_width(ui, width, 16.0).min(width + 240.0))
                .hint_text(hint),
        );
        if resp.lost_focus() && !value.trim().is_empty() {
            picked = true;
        }
    });
    picked
}

fn path_with_file_or_folder_browse(
    ui: &mut egui::Ui,
    value: &mut String,
    width: f32,
    hint: &str,
    dialog_title: &str,
) -> bool {
    let mut picked = false;
    ui.horizontal(|ui| {
        let folder_key = format!("training.folder:{dialog_title}");
        let file_key = format!("training.file:{dialog_title}");
        if ui.small_button("Folder…").clicked() {
            crate::file_dialog::pick_folder(ui.ctx(), &folder_key, Some(dialog_title));
        }
        if ui.small_button("Manifest…").clicked() {
            crate::file_dialog::pick_file(ui.ctx(), &file_key, Some(dialog_title), &[]);
        }
        if let Some(path) =
            crate::file_dialog::take(&folder_key).or_else(|| crate::file_dialog::take(&file_key))
        {
            *value = path.display().to_string();
            picked = true;
        }
        let response = ui.add(
            TextEdit::singleline(value)
                .desired_width(responsive_field_width(ui, width, 16.0).min(width + 200.0))
                .hint_text(hint),
        );
        if response.lost_focus() && !value.trim().is_empty() {
            picked = true;
        }
    });
    picked
}

fn format_eta(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--:--:--".into();
    }
    let total = seconds.round() as u64;
    let days = total / 86_400;
    let hrs = (total % 86_400) / 3600;
    let mins = (total % 3600) / 60;
    let secs = total % 60;
    if days > 0 {
        format!("{days}d {hrs:02}h {mins:02}m")
    } else {
        format!("{hrs:02}:{mins:02}:{secs:02}")
    }
}

fn config_from_form(form: &crate::state::TrainingForm) -> Result<TransformerConfig, String> {
    let config = TransformerConfig {
        vocab_size: form.vocab_size.parse().map_err(|_| "vocab_size")?,
        d_model: form.d_model.parse().map_err(|_| "d_model")?,
        num_layers: form.layers.parse().map_err(|_| "layers")?,
        num_heads: form.heads.parse().map_err(|_| "heads")?,
        num_kv_heads: form.heads.parse().map_err(|_| "heads")?,
        d_ff: form.d_ff.parse().map_err(|_| "d_ff")?,
        max_seq_len: form.seq_len.parse().map_err(|_| "seq_len")?,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
    };
    config
        .validate()
        .map_err(|error| error.to_string())
        .map(|_| config)
}

pub fn start_training_public(
    state: &mut UiState,
    bridge: &Bridge,
    exact_resume: bool,
    warm_start: bool,
) {
    start_training(state, bridge, exact_resume, warm_start);
}

fn start_training(state: &mut UiState, bridge: &Bridge, exact_resume: bool, warm_start: bool) {
    let parse = |value: &str| value.parse::<usize>().unwrap_or(0);
    let parse_f64 = |value: &str, fallback: f64| -> f64 {
        value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .unwrap_or(fallback)
    };
    let learning_rate = match state
        .training
        .learning_rate
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|lr| lr.is_finite() && *lr > 0.0)
    {
        Some(lr) => lr,
        None => {
            state.last_error = Some(format!(
                "Invalid learning rate '{}': expected a positive finite number such as 3e-4",
                state.training.learning_rate.trim()
            ));
            return;
        }
    };
    let grad_clip = if state.training.grad_clip.trim().is_empty() {
        0.0
    } else {
        match state
            .training
            .grad_clip
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            Some(v) => v,
            None => {
                state.last_error = Some(format!(
                    "Invalid grad clip '{}': expected a non-negative finite number (0 disables clipping)",
                    state.training.grad_clip.trim()
                ));
                return;
            }
        }
    };
    let mut allow_resume_overrides = false;
    if exact_resume && !state.training.resume.trim().is_empty() {
        let user_lr = state.training.learning_rate.clone();
        let user_grad_clip = state.training.grad_clip.clone();
        let user_backend = state.training.backend.clone();
        let user_steps = state.training.steps.clone();
        let user_interval = state.training.interval.clone();
        let user_keep = state.training.keep.clone();
        let user_micro = state.training.micro_batches.clone();
        let user_batch = state.training.batch_size.clone();
        let user_seq = state.training.seq_len.clone();
        let raw = state.training.resume.clone();
        if let Ok(resolved) = zigma_core::training::CheckpointManager::resolve_checkpoint_file(
            std::path::Path::new(raw.trim()),
        ) {
            if let Ok(meta) = zigma_core::training::CheckpointManager::load_metadata(&resolved) {
                if let Some(ref trainer) = meta.trainer {
                    allow_resume_overrides = (learning_rate - trainer.learning_rate).abs() > 1e-12
                        || (grad_clip - trainer.grad_clip_norm).abs() > 1e-12
                        || parse(&user_batch).max(1) != trainer.batch_size.max(1)
                        || parse(&user_micro).max(1) != trainer.gradient_accumulation_steps.max(1)
                        || (trainer.seq_len > 0 && parse(&user_seq) != trainer.seq_len);
                }
            }
        }
        state.populate_from_checkpoint_path(&raw, true);
        state.training.learning_rate = user_lr;
        state.training.grad_clip = user_grad_clip;
        state.training.backend = user_backend;
        state.training.steps = user_steps;
        state.training.interval = user_interval;
        state.training.keep = user_keep;
        state.training.micro_batches = user_micro;
        state.training.batch_size = user_batch;
        state.training.seq_len = user_seq;
    } else if warm_start && !state.training.warm_start.trim().is_empty() {
        let user_lr = state.training.learning_rate.clone();
        let user_grad_clip = state.training.grad_clip.clone();
        let user_backend = state.training.backend.clone();
        let user_steps = state.training.steps.clone();
        let raw = state.training.warm_start.clone();
        state.populate_from_checkpoint_path(&raw, false);
        state.training.learning_rate = user_lr;
        state.training.grad_clip = user_grad_clip;
        state.training.backend = user_backend;
        state.training.steps = user_steps;
    }
    if state.training.distributed && state.training.worker.trim().is_empty() {
        state.last_error = Some(
            "Distributed pipeline requires an --arch-worker endpoint (for example http://127.0.0.1:50051)".into(),
        );
        return;
    }
    let config = match config_from_form(&state.training) {
        Ok(config) => config,
        Err(error) => {
            state.last_error = Some(error);
            return;
        }
    };
    let steps = parse(&state.training.steps);
    let sanitize_ckpt = |val: &str| -> Option<PathBuf> {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return None;
        }
        let p = PathBuf::from(trimmed);
        if let Ok(resolved) = zigma_core::training::CheckpointManager::resolve_checkpoint_file(&p) {
            return Some(resolved);
        }
        Some(p)
    };

    let vision_lr = (!state.training.vision_lr.trim().is_empty())
        .then(|| state.training.vision_lr.trim().parse::<f64>().ok())
        .flatten();
    let llm_lr = (!state.training.llm_lr.trim().is_empty())
        .then(|| state.training.llm_lr.trim().parse::<f64>().ok())
        .flatten();

    let launch = TrainingLaunch {
        training_mode: state.training.training_mode.clone(),
        model_size: state.training.model_size.clone(),
        backend: state.training.backend.clone(),
        boundary_dtype: state.training.boundary_dtype.clone(),
        learning_rate,
        grad_clip,
        allow_resume_overrides,
        tokenizer: state.training.tokenizer.clone(),
        denoise_mode: state.training.denoise_mode.clone(),
        denoise_mask_ratio: parse_f64(&state.training.denoise_mask_ratio, 0.15),
        patch_layout: if state.training.patch_layout.trim().is_empty() {
            "byte-grid".into()
        } else {
            state.training.patch_layout.trim().to_string()
        },
        denoise_swap_prob: parse_f64(&state.training.denoise_swap_prob, 0.05),
        denoise_drop_prob: parse_f64(&state.training.denoise_drop_prob, 0.05),
        denoise_typo_prob: parse_f64(&state.training.denoise_typo_prob, 0.05),
        denoise_latent_sigma: parse_f64(&state.training.denoise_latent_sigma, 0.1),
        denoise_latent_dropout: parse_f64(&state.training.denoise_latent_dropout, 0.0),
        patch_stride: state
            .training
            .patch_stride
            .trim()
            .parse::<usize>()
            .unwrap_or(4)
            .clamp(1, 4096),
        patch_utf8_safe: state.training.patch_utf8_safe,
        tokenizer_path: (!state.training.tokenizer_path.trim().is_empty())
            .then(|| PathBuf::from(state.training.tokenizer_path.trim())),
        data: (!state.training.data.trim().is_empty())
            .then(|| PathBuf::from(state.training.data.trim())),
        execution_plan: (!state.training.execution_plan.trim().is_empty()
            && (state.training.distributed
                || state
                    .planner_plan
                    .as_ref()
                    .is_some_and(|p| p.memory_plan.devices.len() <= 1)))
        .then(|| PathBuf::from(state.training.execution_plan.trim())),
        lora_patches: (!state.training.lora_patches.trim().is_empty()
            && state.training.resume.trim().is_empty())
        .then(|| PathBuf::from(state.training.lora_patches.trim())),
        split_mode: state.training.split_mode.clone(),
        stage_split_layer: (state.training.split_mode == "layer" && state.training.distributed)
            .then(|| {
                state
                    .training
                    .stage_split_layer
                    .trim()
                    .parse::<usize>()
                    .unwrap_or(1)
            }),
        tensor_split: (state.training.split_mode == "row"
            && state.training.distributed
            && !state.training.tensor_split.trim().is_empty())
        .then(|| state.training.tensor_split.trim().to_string()),
        checkpoint_dir: PathBuf::from(state.training.checkpoint_dir.trim()),
        worker: (state.training.distributed && !state.training.worker.trim().is_empty())
            .then(|| state.training.worker.trim().to_string()),
        steps,
        interval: parse(&state.training.interval),
        keep: parse(&state.training.keep),
        seq_len: config.max_seq_len,
        batch_size: parse(&state.training.batch_size),
        micro_batches: parse(&state.training.micro_batches).max(1),
        val_data: (!state.training.val_data.trim().is_empty())
            .then(|| PathBuf::from(state.training.val_data.trim())),
        eval_interval: parse(&state.training.eval_interval),
        eval_steps: parse(&state.training.eval_steps).max(1),
        d_model: config.d_model,
        layers: config.num_layers,
        heads: config.num_heads,
        d_ff: config.d_ff,
        vocab_size: config.vocab_size,
        seed: state.training.seed.parse().unwrap_or(42),
        auto_snapshot_on_failure: state.circuit_breaker_enabled,
        loss_spike_multiplier: if state.circuit_breaker_enabled {
            3.0
        } else {
            0.0
        },
        resume: exact_resume
            .then(|| sanitize_ckpt(&state.training.resume))
            .flatten(),
        warm_start: warm_start
            .then(|| sanitize_ckpt(&state.training.warm_start))
            .flatten(),
        expected_data_sha256: (!state.training.expected_data_sha256.trim().is_empty())
            .then(|| state.training.expected_data_sha256.trim().to_string()),
        vision_data: (!state.training.vision_data.trim().is_empty())
            .then(|| PathBuf::from(state.training.vision_data.trim())),
        val_vision_data: (!state.training.val_vision_data.trim().is_empty())
            .then(|| PathBuf::from(state.training.val_vision_data.trim())),
        vision_checkpoint: (!state.training.vision_checkpoint.trim().is_empty())
            .then(|| PathBuf::from(state.training.vision_checkpoint.trim())),
        clip_vision_model: (!state.training.clip_vision_model.trim().is_empty())
            .then(|| PathBuf::from(state.training.clip_vision_model.trim())),
        freeze_llm: state.training.freeze_llm,
        vision_lr,
        llm_lr,
        vision_image_size: parse(&state.training.vision_image_size).max(16),
        vision_patch_size: parse(&state.training.vision_patch_size).max(4),
        vision_dim: parse(&state.training.vision_dim).max(32),
        vision_layers: parse(&state.training.vision_layers).max(1),
        vision_heads: parse(&state.training.vision_heads).max(1),
        gradient_checkpointing: state.training.gradient_checkpointing.clone(),
        amp: state.training.amp.clone(),
        worker_backend: state.training.worker_backend.clone(),
    };
    state.record_recent_checkpoint_dir(&state.training.checkpoint_dir.clone());
    state.to_persisted().save();
    state.training_running = true;
    state.current_step = 0;
    state.target_steps = steps;
    state.rolling_tok_per_sec.clear();
    state.circuit_breaker_triggered = None;
    state.training_log.clear();
    state.loss_points.clear();
    state.validation_points.clear();
    bridge.send(BridgeCommand::StartTraining {
        launch: Box::new(launch),
        preflight_gate: state.preflight_security_gate,
    });
}

#[derive(Debug, Clone, Copy)]
struct ModelTargetMetrics {
    estimated_params: u64,
    vocab_size: usize,
    good_val_loss: f64,
    great_val_loss: f64,
    chinchilla_tokens: u64,
    planned_run_tokens: u64,
}

fn compute_model_target_metrics(form: &crate::state::TrainingForm) -> ModelTargetMetrics {
    let parse_u64 = |s: &str, fallback: u64| {
        s.trim()
            .parse::<u64>()
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or(fallback)
    };
    let d_model = parse_u64(&form.d_model, 768);
    let layers = parse_u64(&form.layers, 12);
    let d_ff = parse_u64(&form.d_ff, d_model.saturating_mul(3));
    let vocab = parse_u64(&form.vocab_size, 8192);
    let batch = parse_u64(&form.batch_size, 1);
    let micro = parse_u64(&form.micro_batches, 1);
    let seq = parse_u64(&form.seq_len, 512);
    let steps = parse_u64(&form.steps, 1000);

    // SwiGLU + MHA Transformer parameter estimate:
    // Embeddings + LM head (untied) + L * (4*D^2 attn + 3*D*F SwiGLU + 2*D norms) + final norm
    let emb_and_head = 2u64.saturating_mul(vocab).saturating_mul(d_model);
    let per_layer = 4u64
        .saturating_mul(d_model)
        .saturating_mul(d_model)
        .saturating_add(3u64.saturating_mul(d_model).saturating_mul(d_ff))
        .saturating_add(2u64.saturating_mul(d_model));
    let estimated_params = emb_and_head
        .saturating_add(layers.saturating_mul(per_layer))
        .saturating_add(d_model)
        .max(100_000);

    // Scaling-law target val_loss anchored to Zigma's observed 8k-BPE FineWeb-Edu calibration:
    //   50M  (8k) -> Good ~3.00 (PPL 20.1), Great ~2.88 (PPL 17.8)
    //   135M (8k) -> Good ~2.80 (PPL 16.4), Great ~2.70 (PPL 14.9)
    //   200M (8k) -> Good ~2.72 (PPL 15.2), Great ~2.62 (PPL 13.7)
    //   500M (8k) -> Good ~2.55 (PPL 12.8), Great ~2.45 (PPL 11.6)
    // Adjusts smoothly for vocab_size via +0.32 * ln(vocab / 8192).
    let n_millions = (estimated_params as f64) / 1_000_000.0;
    let scale_term = 1.65 + 4.30 * n_millions.max(1.0).powf(-0.26);
    let vocab_shift = 0.32 * ((vocab.max(64) as f64) / 8192.0).ln();
    let good_val_loss = (scale_term + vocab_shift).clamp(0.75, 5.50);
    let great_val_loss = (good_val_loss - 0.10).clamp(0.65, 5.40);

    let chinchilla_tokens = estimated_params.saturating_mul(20);
    let planned_run_tokens = steps
        .saturating_mul(batch)
        .saturating_mul(micro)
        .saturating_mul(seq);

    ModelTargetMetrics {
        estimated_params,
        vocab_size: vocab as usize,
        good_val_loss,
        great_val_loss,
        chinchilla_tokens,
        planned_run_tokens,
    }
}

fn format_param_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else {
        format!("{:.0}K", n as f64 / 1_000.0)
    }
}

fn format_token_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B tok", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.0}M tok", n as f64 / 1_000_000.0)
    } else {
        format!("{:.0}K tok", n as f64 / 1_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_model_target_metrics, format_eta};

    #[test]
    fn formats_eta_sub_day_and_multi_day() {
        assert_eq!(format_eta(45.0), "00:00:45");
        assert_eq!(format_eta(3665.0), "01:01:05");
        assert_eq!(format_eta(90000.0), "1d 01h 00m"); // 25 hours
        assert_eq!(
            format_eta(86400.0 * 12.0 + 3600.0 * 2.0 + 60.0 * 14.0),
            "12d 02h 14m"
        );
        assert_eq!(format_eta(-1.0), "--:--:--");
    }

    #[test]
    fn target_metrics_scale_down_with_more_params_and_up_with_larger_vocab() {
        let small = crate::state::TrainingForm {
            d_model: "512".into(),
            layers: "12".into(),
            d_ff: "1536".into(),
            vocab_size: "8192".into(),
            ..crate::state::TrainingForm::default()
        };
        let m_small = compute_model_target_metrics(&small);

        let mut big = small.clone();
        big.d_model = "768".into();
        big.layers = "24".into();
        big.d_ff = "2304".into();
        let m_big = compute_model_target_metrics(&big);

        assert!(m_big.estimated_params > m_small.estimated_params);
        assert!(m_big.good_val_loss < m_small.good_val_loss);
        assert!(m_big.great_val_loss < m_big.good_val_loss);

        let mut big_50k = big.clone();
        big_50k.vocab_size = "50257".into();
        let m_50k = compute_model_target_metrics(&big_50k);
        assert!(m_50k.good_val_loss > m_big.good_val_loss);
    }
}
