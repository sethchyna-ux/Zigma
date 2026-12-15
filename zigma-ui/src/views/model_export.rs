use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::file_dialog;
use crate::state::{UiState, View};
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, RichText, TextEdit};
use std::path::PathBuf;
use zigma_core::inference::model_exporter::{ExportFormat, ModelExportRequest};

fn default_output_for_format(model_name: &str, format: ExportFormat) -> String {
    let slug: String = model_name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let clean = if slug.trim_matches('-').is_empty() {
        "zigma-model".to_string()
    } else {
        slug.trim_matches('-').to_string()
    };
    match format {
        ExportFormat::GgufQ8_0 => format!("models/{clean}-q8_0.gguf"),
        ExportFormat::GgufF32 => format!("models/{clean}-f32.gguf"),
        ExportFormat::SafetensorsF16 => format!("models/{clean}-hf-f16"),
        ExportFormat::SafetensorsF32 => format!("models/{clean}-hf-f32"),
        ExportFormat::ZigmaInferenceClean => format!("models/{clean}.zigma"),
    }
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    if let Some(path) = file_dialog::take("model_export_checkpoint") {
        let p_str = path.display().to_string();
        state.model_export.checkpoint_path = p_str.clone();
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            state.model_export.model_name = stem.to_string();
            state.model_export.output_path =
                default_output_for_format(stem, state.model_export.format);
        }
        state.model_export.is_inspecting = true;
        state.model_export.status_line = format!("Inspecting checkpoint {p_str}…");
        bridge.send(BridgeCommand::InspectCheckpointForExport(path));
    }
    if let Some(path) = file_dialog::take("model_export_tokenizer") {
        state.model_export.tokenizer_path = path.display().to_string();
    }
    if let Some(path) = file_dialog::take("model_export_output") {
        state.model_export.output_path = path.display().to_string();
    }

    ui_kit::surface_header(
        ui,
        "DEPLOYMENT & QUANTIZATION PIPELINE",
        "Checkpoint -> Standalone Model Exporter",
        &state.model_export.status_line,
        CardTone::CyanNode,
        |ui| {
            ui_kit::status_pill(
                ui,
                &format!("EXPORTED: {}", state.model_export.history.len()),
                CardTone::EmeraldSecure,
            );
            ui_kit::status_pill(
                ui,
                state.model_export.format.label(),
                CardTone::VioletProgram,
            );
        },
    );

    let avail_w = ui.available_width().max(640.0);
    let default_left = (avail_w * 0.44).clamp(340.0, 470.0);
    let max_left = (avail_w * 0.58).max(360.0);

    egui::Panel::left("model_export_controls")
        .resizable(true)
        .default_size(default_left)
        .size_range(300.0..=max_left)
        .show(ui, |ui| {
            let pane_w = (ui.available_width() - 10.0).max(260.0);
            let field_w = (pane_w - 28.0).max(210.0);
            egui::ScrollArea::vertical()
                .id_salt("model_export_left_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(pane_w);
                    ui.set_max_width(pane_w);

                    ui_kit::section_card(
                        ui,
                        "1. Source Zigma Checkpoint",
                        CardTone::VioletProgram,
                        |ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.model_export.checkpoint_path)
                                    .desired_width(field_w)
                                    .hint_text("checkpoints/run/checkpoint_step_500.zigma"),
                            );
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("📂 Browse…").clicked() {
                                    file_dialog::pick_file(
                                        ui.ctx(),
                                        "model_export_checkpoint",
                                        Some("Select Zigma Checkpoint (.zigma)"),
                                        &[("Zigma Checkpoint", &["zigma"])],
                                    );
                                }
                                if ui
                                    .add_enabled(
                                        !state.model_export.checkpoint_path.trim().is_empty()
                                            && !state.model_export.is_inspecting,
                                        egui::Button::new("🔍 Inspect Shape"),
                                    )
                                    .clicked()
                                {
                                    let p = PathBuf::from(
                                        state.model_export.checkpoint_path.trim(),
                                    );
                                    state.model_export.is_inspecting = true;
                                    state.model_export.status_line =
                                        format!("Inspecting {}…", p.display());
                                    bridge.send(BridgeCommand::InspectCheckpointForExport(p));
                                }
                            });

                            if !state.checkpoints.is_empty() {
                                ui.add_space(4.0);
                                let mut picked: Option<String> = None;
                                egui::ComboBox::from_id_salt("model_export_discovered_ckpts")
                                    .width(field_w)
                                    .selected_text("Pick from discovered checkpoints…")
                                    .show_ui(ui, |ui| {
                                        for ckpt in &state.checkpoints {
                                            let p_str = ckpt.path.display().to_string();
                                            let name = ckpt
                                                .path
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("checkpoint");
                                            let label = format!(
                                                "{name} (step {}, loss {:.4})",
                                                ckpt.step, ckpt.loss
                                            );
                                            if ui
                                                .selectable_label(
                                                    state.model_export.checkpoint_path == p_str,
                                                    label,
                                                )
                                                .clicked()
                                            {
                                                picked = Some(p_str);
                                            }
                                        }
                                    });
                                if let Some(p_str) = picked {
                                    let p = PathBuf::from(&p_str);
                                    state.model_export.checkpoint_path = p_str;
                                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                                        state.model_export.model_name = stem.to_string();
                                        state.model_export.output_path =
                                            default_output_for_format(
                                                stem,
                                                state.model_export.format,
                                            );
                                    }
                                    state.model_export.is_inspecting = true;
                                    bridge.send(BridgeCommand::InspectCheckpointForExport(p));
                                }
                            }
                        },
                    );

                    ui.add_space(8.0);

                    ui_kit::section_card(
                        ui,
                        "2. Target Format, Tokenizer & Destination",
                        CardTone::CyanNode,
                        |ui| {
                            let prev_fmt = state.model_export.format;
                            for fmt in [
                                ExportFormat::GgufQ8_0,
                                ExportFormat::GgufF32,
                                ExportFormat::SafetensorsF16,
                                ExportFormat::SafetensorsF32,
                                ExportFormat::ZigmaInferenceClean,
                            ] {
                                ui.radio_value(
                                    &mut state.model_export.format,
                                    fmt,
                                    fmt.label(),
                                );
                            }
                            if state.model_export.format != prev_fmt {
                                state.model_export.output_path = default_output_for_format(
                                    &state.model_export.model_name,
                                    state.model_export.format,
                                );
                            }

                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label("Model Name:");
                                let name_w = (ui.available_width() - 4.0).max(100.0);
                                if ui
                                    .add(
                                        TextEdit::singleline(
                                            &mut state.model_export.model_name,
                                        )
                                        .desired_width(name_w),
                                    )
                                    .changed()
                                {
                                    state.model_export.output_path = default_output_for_format(
                                        &state.model_export.model_name,
                                        state.model_export.format,
                                    );
                                }
                            });

                            ui.add_space(4.0);
                            let is_dir_format = matches!(
                                state.model_export.format,
                                ExportFormat::SafetensorsF16 | ExportFormat::SafetensorsF32
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Output Path:");
                                if ui
                                    .small_button(if is_dir_format {
                                        "Browse Folder…"
                                    } else {
                                        "Save As…"
                                    })
                                    .clicked()
                                {
                                    match state.model_export.format {
                                        ExportFormat::GgufQ8_0 | ExportFormat::GgufF32 => {
                                            file_dialog::save_file(
                                                ui.ctx(),
                                                "model_export_output",
                                                Some("Save GGUF Model"),
                                                &[("GGUF Model", &["gguf"])],
                                            );
                                        }
                                        ExportFormat::ZigmaInferenceClean => {
                                            file_dialog::save_file(
                                                ui.ctx(),
                                                "model_export_output",
                                                Some("Save Clean Zigma Model"),
                                                &[("Zigma Model", &["zigma"])],
                                            );
                                        }
                                        ExportFormat::SafetensorsF16
                                        | ExportFormat::SafetensorsF32 => {
                                            file_dialog::pick_folder(
                                                ui.ctx(),
                                                "model_export_output",
                                                Some("Choose Safetensors Output Directory"),
                                            );
                                        }
                                    }
                                }
                            });
                            ui.add(
                                TextEdit::singleline(&mut state.model_export.output_path)
                                    .desired_width(field_w),
                            );

                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Bundle Tokenizer:");
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_file(
                                        ui.ctx(),
                                        "model_export_tokenizer",
                                        Some("Select Tokenizer JSON"),
                                        &[("JSON", &["json"])],
                                    );
                                }
                                let tok_entries =
                                    state.tokenizer_studio.registry.entries.clone();
                                if !tok_entries.is_empty() {
                                    egui::ComboBox::from_id_salt("model_export_tok_picker")
                                        .selected_text("🏷 Labeled…")
                                        .show_ui(ui, |ui| {
                                            for entry in &tok_entries {
                                                let lbl = format!(
                                                    "{} [{}]",
                                                    entry.label, entry.domain
                                                );
                                                if ui
                                                    .selectable_label(
                                                        state.model_export.tokenizer_path
                                                            == entry.path,
                                                        lbl,
                                                    )
                                                    .clicked()
                                                {
                                                    state.model_export.tokenizer_path =
                                                        entry.path.clone();
                                                }
                                            }
                                        });
                                }
                            });
                            ui.add(
                                TextEdit::singleline(&mut state.model_export.tokenizer_path)
                                    .desired_width(field_w)
                                    .hint_text("optional tokenizer.json"),
                            );

                            ui.add_space(6.0);
                            ui_kit::labeled_toggle_row(
                                ui,
                                "Overwrite existing target artifact",
                                &mut state.model_export.overwrite,
                                "When off, automatically appends _v2 / _v3 to avoid overwriting",
                            );

                            ui.add_space(8.0);
                            let can_export = !state.model_export.is_exporting
                                && !state.model_export.checkpoint_path.trim().is_empty()
                                && !state.model_export.output_path.trim().is_empty();
                            if ui
                                .add_enabled(
                                    can_export,
                                    egui::Button::new(
                                        RichText::new(if state.model_export.is_exporting {
                                            "⏳ Exporting Model…"
                                        } else {
                                            "🚀 Convert Checkpoint to Model"
                                        })
                                        .strong()
                                        .size(13.5)
                                        .color(palette::CYAN),
                                    )
                                    .min_size(egui::vec2(field_w, 34.0)),
                                )
                                .clicked()
                            {
                                state.model_export.is_exporting = true;
                                state.model_export.status_line = format!(
                                    "Exporting {} as {}…",
                                    state.model_export.checkpoint_path,
                                    state.model_export.format.label()
                                );
                                let req = ModelExportRequest {
                                    checkpoint_path: PathBuf::from(
                                        state.model_export.checkpoint_path.trim(),
                                    ),
                                    output_path: PathBuf::from(
                                        state.model_export.output_path.trim(),
                                    ),
                                    model_name: state.model_export.model_name.clone(),
                                    format: state.model_export.format,
                                    tokenizer_path: (!state
                                        .model_export
                                        .tokenizer_path
                                        .trim()
                                        .is_empty())
                                    .then(|| {
                                        PathBuf::from(state.model_export.tokenizer_path.trim())
                                    }),
                                    overwrite: state.model_export.overwrite,
                                };
                                bridge.send(BridgeCommand::ExportCheckpointToModel(Box::new(req)));
                            }
                        },
                    );
                });
        });

    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical()
            .id_salt("model_export_right_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                fill_available_width(ui);

                ui_kit::section_card(
                    ui,
                    "Checkpoint Architecture & Size Footprint",
                    CardTone::Neutral,
                    |ui| {
                        if state.model_export.is_inspecting {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label("Inspecting checkpoint tensor headers…");
                            });
                        } else if let Some(ref pv) = state.model_export.preview {
                            ui.horizontal_wrapped(|ui| {
                                ui_kit::metric_tile(
                                    ui,
                                    "Parameters",
                                    &format!("{:.2}M", pv.param_count as f64 / 1_000_000.0),
                                    palette::CYAN,
                                    115.0,
                                );
                                ui_kit::metric_tile(
                                    ui,
                                    "Step / Loss",
                                    &format!("{} · {:.4}", pv.step, pv.loss),
                                    palette::EMERALD,
                                    135.0,
                                );
                                ui_kit::metric_tile(
                                    ui,
                                    "Shape",
                                    &format!(
                                        "d{} · {}L · {}H",
                                        pv.d_model, pv.num_layers, pv.num_heads
                                    ),
                                    palette::VIOLET,
                                    145.0,
                                );
                                ui_kit::metric_tile(
                                    ui,
                                    "Vocab / Context",
                                    &format!("{} / {}", pv.vocab_size, pv.max_seq_len),
                                    palette::TEXT_PRIMARY,
                                    135.0,
                                );
                            });
                            ui.add_space(6.0);
                            ui_kit::console_well(ui, None, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "Est. Footprint:  GGUF Q8_0 ~{:.1} MiB   |   Safetensors FP16 ~{:.1} MiB   |   FP32 ~{:.1} MiB",
                                        pv.est_gguf_q8_mib,
                                        pv.est_safetensors_f16_mib,
                                        pv.est_f32_mib
                                    ))
                                    .monospace()
                                    .size(11.5)
                                    .color(palette::TEXT_SECONDARY),
                                );
                            });
                        } else {
                            ui.label(
                                RichText::new(
                                    "Select a .zigma checkpoint on the left and click 'Inspect Shape' to preview tensor dimensions.",
                                )
                                .color(palette::TEXT_MUTED),
                            );
                        }
                    },
                );

                ui.add_space(10.0);

                ui_kit::section_card(
                    ui,
                    &format!(
                        "Exported Standalone Models ({})",
                        state.model_export.history.len()
                    ),
                    CardTone::Neutral,
                    |ui| {
                        if state.model_export.history.is_empty() {
                            ui.label(
                                RichText::new(
                                    "Converted GGUF, HuggingFace Safetensors, and clean inference artifacts will appear here.",
                                )
                                .color(palette::TEXT_MUTED),
                            );
                        } else {
                            let history = state.model_export.history.clone();
                            for item in history.iter().rev() {
                                ui_kit::console_well(ui, Some(palette::BORDER_SUBTLE), |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui_kit::status_pill(
                                            ui,
                                            item.format.label(),
                                            CardTone::EmeraldSecure,
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{:.2} MiB · {} tensors · {:.0} ms",
                                                item.output_bytes as f64 / (1024.0 * 1024.0),
                                                item.tensor_count,
                                                item.elapsed_ms
                                            ))
                                            .monospace()
                                            .small()
                                            .color(palette::TEXT_SECONDARY),
                                        );
                                    });
                                    ui.label(
                                        RichText::new(
                                            item.model_file_path.display().to_string(),
                                        )
                                        .monospace()
                                        .size(11.5)
                                        .color(palette::CYAN),
                                    );
                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.small_button("🤖 Load in Agent Studio").clicked() {
                                            state.agent.backend_mode = "local".into();
                                            state.agent.local_model_path =
                                                item.model_file_path.display().to_string();
                                            state.agent.discovered_models =
                                                crate::agent_state::scan_local_agent_models();
                                            state.view = View::Agent;
                                        }
                                        if ui.small_button("🧪 Load in Inference").clicked() {
                                            state.inference_checkpoint =
                                                item.model_file_path.display().to_string();
                                            state.view = View::Inference;
                                        }
                                        if ui.small_button("📂 Reveal").clicked() {
                                            let _ = std::process::Command::new("open")
                                                .arg("-R")
                                                .arg(&item.model_file_path)
                                                .spawn();
                                        }
                                    });
                                });
                                ui.add_space(6.0);
                            }
                        }
                    },
                );
            });
    });
}
