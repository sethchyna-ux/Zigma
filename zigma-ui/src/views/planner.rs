use super::{drag_num, fill_available_width};
use crate::bridge::{Bridge, BridgeCommand, PlanLaunch};
use crate::state::{UiState, View};
use eframe::egui::{self, Color32, RichText, TextEdit};
use zigma_core::compute::SplitMode;

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);

    if let Some(path) = crate::file_dialog::take("planner.open_plan") {
        state.planner_applied_status = None;
        state.planner_error = None;
        state.planner_plan_path = path.display().to_string();
        state.to_persisted().save();
        bridge.send(BridgeCommand::LoadPlan(path));
    }
    if let Some(path) = crate::file_dialog::take("planner.save_plan") {
        state.planner_applied_status = None;
        state.planner_error = None;
        state.planner_plan_path = path.display().to_string();
        state.to_persisted().save();
        if let Some(ref existing_plan) = state.planner_plan {
            bridge.send(BridgeCommand::SavePlan {
                path,
                plan: Box::new(existing_plan.clone()),
            });
        } else {
            bridge.send(BridgeCommand::Plan(Box::new(build_plan_launch(
                state,
                Some(path),
            ))));
        }
    }

    crate::ui_kit::surface_header(
        ui,
        "AUTO-FIT VRAM BUDGETING & SPLIT PLACEMENT",
        "Compute Planner & Memory Topology",
        "Calculate activation/optimizer footprints, pipeline layer splits, and tensor-parallel device ratios.",
        crate::ui_kit::CardTone::VioletProgram,
        |ui| {
            crate::ui_kit::status_pill(
                ui,
                if state.planner_plan.is_some() {
                    "PLAN READY"
                } else {
                    "UNPLANNED"
                },
                if state.planner_plan.is_some() {
                    crate::ui_kit::CardTone::EmeraldSecure
                } else {
                    crate::ui_kit::CardTone::Neutral
                },
            );
        },
    );

    let avail_w = ui.available_width().max(640.0);
    let default_left = (avail_w * 0.47).clamp(360.0, 540.0);
    let max_left = (avail_w * 0.60).max(380.0);

    // Snapshot planner inputs so any edit invalidates a stale computed plan.
    let planner_inputs_before = planner_input_fingerprint(state);

    // =========================================================================
    // LEFT PANE: Grouped Configuration Cards (Clipped & Vertically Scrollable)
    // =========================================================================
    egui::Panel::left("planner_left_pane")
        .resizable(true)
        .default_size(default_left)
        .size_range(320.0..=max_left)
        .show(ui, |ui| {
            let pane_w = (ui.available_width() - 12.0).max(280.0);
            let card_w = (pane_w - 20.0).max(240.0);
            let field_w = (card_w - 135.0).max(120.0);

            egui::ScrollArea::vertical()
                .id_salt("planner_left_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(pane_w);
                    ui.set_max_width(pane_w);

                    // CARD 1: Model & Batch Geometry
                    egui::Frame::group(ui.style())
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.set_width(card_w);
                            ui.set_max_width(card_w);
                            ui.label(RichText::new("1. Model & Batch Geometry").strong());
                            ui.add_space(4.0);
                            egui::Grid::new("planner_model_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label("Model");
                                    ui.add(
                                        TextEdit::singleline(&mut state.planner_model)
                                            .desired_width(field_w),
                                    );
                                    ui.end_row();

                                    ui.label("Split mode");
                                    egui::ComboBox::from_id_salt("planner-split-mode")
                                        .selected_text(match state.planner_split_mode.as_str() {
                                            "row" => "Tensor / row",
                                            _ => "Layer",
                                        })
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut state.planner_split_mode,
                                                "layer".into(),
                                                "Layer",
                                            );
                                            ui.selectable_value(
                                                &mut state.planner_split_mode,
                                                "row".into(),
                                                "Tensor / row",
                                            );
                                        })
                                        .response
                                        .on_hover_text("Partition model across coordinator and worker by transformer layers or tensor rows");
                                    ui.end_row();

                                    if state.planner_split_mode == "layer" {
                                        let planner_layers = state
                                            .planner_layers
                                            .parse::<usize>()
                                            .unwrap_or(2)
                                            .max(1);
                                        let max_split = (planner_layers.saturating_sub(1)).max(1);
                                        ui.label("Split layer");
                                        ui.horizontal_wrapped(|ui| {
                                            drag_num(
                                                ui,
                                                &mut state.planner_split_layer,
                                                1..=max_split,
                                                1.0,
                                                None,
                                                None,
                                            );
                                            let split_val = state
                                                .planner_split_layer
                                                .parse::<usize>()
                                                .unwrap_or(1)
                                                .clamp(1, max_split);
                                            ui.label(
                                                RichText::new(format!(
                                                    "Coord L0..L{} ({}) <-> Worker L{}..L{} ({})",
                                                    split_val.saturating_sub(1),
                                                    split_val,
                                                    split_val,
                                                    planner_layers.saturating_sub(1),
                                                    planner_layers.saturating_sub(split_val)
                                                ))
                                                .weak()
                                                .size(11.0),
                                            );
                                        });
                                        ui.end_row();
                                    } else {
                                        ui.label("Tensor split");
                                        ui.horizontal_wrapped(|ui| {
                                            ui.add(
                                                TextEdit::singleline(
                                                    &mut state.planner_tensor_split,
                                                )
                                                .desired_width(100.0)
                                                .hint_text("1,1"),
                                            );
                                            ui.label(
                                                RichText::new("Proportions (e.g. 1,1 or 3,1)")
                                                    .weak()
                                                    .size(11.0),
                                            );
                                        });
                                        ui.end_row();
                                    }

                                    ui.label("Layers / Heads / KV");
                                    ui.horizontal_wrapped(|ui| {
                                        drag_num(
                                            ui,
                                            &mut state.planner_layers,
                                            1..=256,
                                            1.0,
                                            None,
                                            Some("L: "),
                                        );
                                        drag_num(
                                            ui,
                                            &mut state.planner_heads,
                                            1..=256,
                                            1.0,
                                            None,
                                            Some("H: "),
                                        );
                                        drag_num(
                                            ui,
                                            &mut state.planner_kv_heads,
                                            1..=256,
                                            1.0,
                                            None,
                                            Some("KV: "),
                                        );
                                    });
                                    ui.end_row();

                                    ui.label("Hidden / Vocab");
                                    ui.horizontal_wrapped(|ui| {
                                        drag_num(
                                            ui,
                                            &mut state.planner_hidden,
                                            16..=16_384,
                                            16.0,
                                            None,
                                            Some("D: "),
                                        );
                                        drag_num(
                                            ui,
                                            &mut state.planner_vocab_size,
                                            128..=262_144,
                                            128.0,
                                            None,
                                            Some("V: "),
                                        );
                                    });
                                    ui.end_row();

                                    ui.label("Feed-forward");
                                    drag_num(
                                        ui,
                                        &mut state.planner_ff,
                                        32..=65_536,
                                        32.0,
                                        None,
                                        None,
                                    );
                                    ui.end_row();

                                    ui.label("Batch / Context");
                                    ui.horizontal_wrapped(|ui| {
                                        drag_num(
                                            ui,
                                            &mut state.planner_batch,
                                            1..=2048,
                                            1.0,
                                            None,
                                            Some("B: "),
                                        );
                                        drag_num(
                                            ui,
                                            &mut state.planner_seq,
                                            8..=32_768,
                                            8.0,
                                            None,
                                            Some("Ctx: "),
                                        );
                                    });
                                    ui.end_row();
                                });
                        });

                    ui.add_space(6.0);

                    // CARD 2: Cluster Memory & Interconnect
                    egui::Frame::group(ui.style())
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.set_width(card_w);
                            ui.set_max_width(card_w);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("2. Cluster VRAM & Interconnect").strong());
                                if ui
                                    .small_button("⟳ Pull from probed hardware")
                                    .on_hover_text("Populate coordinator VRAM and adapter info from the latest hardware probe")
                                    .clicked()
                                {
                                    pull_from_probed_hardware(state);
                                }
                            });
                            ui.add_space(4.0);

                            let coord_vram_max = state
                                .planner_coordinator_vram
                                .trim()
                                .parse::<u64>()
                                .unwrap_or(8192)
                                .max(128);
                            let worker_vram_max = state
                                .planner_worker_vram
                                .trim()
                                .parse::<u64>()
                                .unwrap_or(8192)
                                .max(128);

                            egui::Grid::new("planner_cluster_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label("Coord VRAM (MiB)");
                                    ui.horizontal_wrapped(|ui| {
                                        ui.small("Total");
                                        drag_num(
                                            ui,
                                            &mut state.planner_coordinator_vram,
                                            256..=524_288,
                                            128.0,
                                            None,
                                            None,
                                        );
                                        ui.small("Free");
                                        drag_num(
                                            ui,
                                            &mut state.planner_coordinator_free,
                                            128..=coord_vram_max,
                                            128.0,
                                            None,
                                            None,
                                        );
                                    });
                                    ui.end_row();

                                    ui.label("Worker VRAM (MiB)");
                                    ui.horizontal_wrapped(|ui| {
                                        ui.small("Total");
                                        drag_num(
                                            ui,
                                            &mut state.planner_worker_vram,
                                            256..=524_288,
                                            128.0,
                                            None,
                                            None,
                                        );
                                        ui.small("Free");
                                        drag_num(
                                            ui,
                                            &mut state.planner_worker_free,
                                            128..=worker_vram_max,
                                            128.0,
                                            None,
                                            None,
                                        );
                                    });
                                    ui.end_row();

                                    ui.label("Interconnect");
                                    ui.horizontal_wrapped(|ui| {
                                        ui.small("BW");
                                        drag_num(
                                            ui,
                                            &mut state.planner_link_bandwidth,
                                            0.01..=800.0,
                                            0.1,
                                            Some(2),
                                            None,
                                        );
                                        ui.small("GB/s");
                                        ui.small("Lat");
                                        drag_num(
                                            ui,
                                            &mut state.planner_link_latency,
                                            1.0..=1_000_000.0,
                                            10.0,
                                            Some(0),
                                            None,
                                        );
                                        ui.small("µs");
                                    });
                                    ui.end_row();

                                    ui.label("Worker adapter");
                                    ui.add(
                                        TextEdit::singleline(&mut state.planner_worker_adapter)
                                            .desired_width(field_w),
                                    );
                                    ui.end_row();

                                    ui.label("Native P2P");
                                    ui.checkbox(&mut state.planner_link_p2p, "available");
                                    ui.end_row();
                                });
                        });

                    ui.add_space(6.0);

                    // CARD 3: LoRA Adapter & Serialization
                    let lora_rank = state.planner_lora_rank.trim().parse::<usize>().unwrap_or(0);
                    egui::Frame::group(ui.style())
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.set_width(card_w);
                            ui.set_max_width(card_w);
                            ui.label(RichText::new("3. LoRA Adapter & Serialization").strong());
                            ui.add_space(4.0);
                            egui::Grid::new("planner_lora_grid")
                                .num_columns(2)
                                .spacing([10.0, 6.0])
                                .show(ui, |ui| {
                                    ui.label("LoRA rank / alpha");
                                    ui.horizontal_wrapped(|ui| {
                                        ui.small("Rank");
                                        drag_num(
                                            ui,
                                            &mut state.planner_lora_rank,
                                            0..=512,
                                            1.0,
                                            None,
                                            None,
                                        );
                                        ui.small("Alpha");
                                        ui.add_enabled_ui(lora_rank > 0, |ui| {
                                            drag_num(
                                                ui,
                                                &mut state.planner_lora_alpha,
                                                1.0..=1024.0,
                                                1.0,
                                                Some(1),
                                                None,
                                            );
                                        });
                                    });
                                    ui.end_row();

                                    ui.label("Target modules");
                                    ui.add_enabled(
                                        lora_rank > 0,
                                        TextEdit::singleline(&mut state.planner_lora_targets)
                                            .desired_width(field_w),
                                    );
                                    ui.end_row();

                                    ui.label("Application");
                                    ui.add_enabled_ui(lora_rank > 0, |ui| {
                                        egui::ComboBox::from_id_salt("planner-lora-mode")
                                            .selected_text(&state.planner_lora_mode)
                                            .show_ui(ui, |ui| {
                                                ui.selectable_value(
                                                    &mut state.planner_lora_mode,
                                                    "runtime".into(),
                                                    "Runtime activation",
                                                );
                                                ui.selectable_value(
                                                    &mut state.planner_lora_mode,
                                                    "immediately".into(),
                                                    "Immediate patch",
                                                );
                                            })
                                            .response
                                            .on_hover_text(
                                                "Use 'Immediate patch' for --train with --lora-patches; 'Runtime activation' is for --generate.",
                                            );
                                    });
                                    ui.end_row();
                                });

                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Plan JSON path");
                                if ui.small_button("Browse…").clicked() {
                                    crate::file_dialog::pick_file(
                                        ui.ctx(),
                                        "planner.open_plan",
                                        Some("Choose execution plan JSON"),
                                        &[("Execution Plan JSON", &["json"])],
                                    );
                                }
                                if ui.small_button("Save as…").clicked() {
                                    crate::file_dialog::save_file(
                                        ui.ctx(),
                                        "planner.save_plan",
                                        Some("Save execution plan JSON"),
                                        &[("Execution Plan JSON", &["json"])],
                                    );
                                }
                            });
                            ui.add(
                                TextEdit::singleline(&mut state.planner_plan_path)
                                    .desired_width(card_w),
                            );

                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("▶ Run live planner & save").clicked() {
                                    state.planner_error = None;
                                    let current_trimmed = state.planner_plan_path.trim();
                                    let is_json_path = current_trimmed
                                        .to_ascii_lowercase()
                                        .ends_with(".json");
                                    if current_trimmed.is_empty() || !is_json_path {
                                        let slug = state
                                            .planner_model
                                            .trim()
                                            .chars()
                                            .map(|c| {
                                                if c.is_ascii_alphanumeric()
                                                    || c == '-'
                                                    || c == '_'
                                                {
                                                    c
                                                } else {
                                                    '_'
                                                }
                                            })
                                            .collect::<String>();
                                        let slug = if slug.is_empty() {
                                            "model"
                                        } else {
                                            slug.as_str()
                                        };
                                        state.planner_plan_path =
                                            format!("plans/{slug}_plan.json");
                                    }
                                    state.planner_applied_status =
                                        Some("Computing execution plan…".into());
                                    state.to_persisted().save();
                                    let out_path =
                                        std::path::PathBuf::from(state.planner_plan_path.trim());
                                    bridge.send(BridgeCommand::Plan(Box::new(build_plan_launch(
                                        state,
                                        Some(out_path),
                                    ))));
                                }
                                if ui.button("📂 Load plan JSON").clicked() {
                                    state.planner_applied_status = None;
                                    state.planner_error = None;
                                    let trimmed = state.planner_plan_path.trim();
                                    let candidate = std::path::PathBuf::from(trimmed);
                                    let exists_and_json = !trimmed.is_empty()
                                        && trimmed.to_ascii_lowercase().ends_with(".json")
                                        && candidate.is_file();
                                    if !exists_and_json {
                                        crate::file_dialog::pick_file(
                                            ui.ctx(),
                                            "planner.open_plan",
                                            Some("Choose execution plan JSON"),
                                            &[("Execution Plan JSON", &["json"])],
                                        );
                                    } else {
                                        bridge.send(BridgeCommand::LoadPlan(candidate));
                                    }
                                }
                                let can_apply_to_training = state
                                    .planner_plan
                                    .as_ref()
                                    .is_some_and(|p| {
                                        p.split_mode == SplitMode::Layer
                                            && p.memory_plan.fits_in_vram
                                    });
                                let apply_disabled_reason = state.planner_plan.as_ref().map(|p| {
                                    if p.split_mode != SplitMode::Layer {
                                        "Distributed training currently requires Layer split mode (row/tensor-parallel plans cannot be launched via --train --from-plan)"
                                    } else if !p.memory_plan.fits_in_vram {
                                        "Computed plan exceeds available VRAM; reduce model/batch/context or enable LoRA until fit = yes"
                                    } else {
                                        ""
                                    }
                                });
                                let apply_btn = ui.add_enabled(
                                    can_apply_to_training,
                                    egui::Button::new("⚡ Apply Plan to Training Studio"),
                                );
                                let apply_btn = if let Some(reason) = apply_disabled_reason {
                                    if !reason.is_empty() {
                                        apply_btn.on_disabled_hover_text(reason)
                                    } else {
                                        apply_btn
                                    }
                                } else {
                                    apply_btn.on_disabled_hover_text(
                                        "Run the planner or load a valid plan JSON first",
                                    )
                                };
                                if apply_btn.clicked() {
                                    apply_plan_to_training_studio(state);
                                }
                            });

                            if let Some(ref err) = state.planner_error {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!("⚠️ {err}"))
                                            .color(Color32::from_rgb(240, 95, 95)),
                                    )
                                    .wrap(),
                                );
                            }
                            if let Some(ref applied) = state.planner_applied_status {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(applied)
                                            .color(Color32::from_rgb(80, 200, 120)),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                });
        });

    if planner_input_fingerprint(state) != planner_inputs_before {
        state.planner_plan = None;
        state.planner_applied_status = None;
    }

    // =========================================================================
    // RIGHT PANE: Visual VRAM Placement Bars, Telemetry & Execution Report
    // =========================================================================
    egui::CentralPanel::default().show(ui, |ui| {
        let right_w = (ui.available_width() - 12.0).max(260.0);
        let right_card_w = (right_w - 20.0).max(220.0);

        egui::ScrollArea::vertical()
            .id_salt("planner_right_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(right_w);
                ui.set_max_width(right_w);

                egui::Frame::group(ui.style())
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.set_width(right_card_w);
                        ui.set_max_width(right_card_w);
                        ui.label(RichText::new("Placement & Memory Budget Estimate").strong());
                        ui.add_space(6.0);

                        if let Some(plan) = state.planner_plan.as_ref() {
                            ui.label(format!(
                                "Computed Plan · Mode: {} | {} stages | fit: {}",
                                plan.split_mode,
                                plan.execution_stages.len(),
                                if plan.memory_plan.fits_in_vram {
                                    "yes"
                                } else {
                                    "no"
                                }
                            ));
                            ui.add_space(4.0);
                            for (idx, device) in plan.memory_plan.devices.iter().enumerate() {
                                let total = device.available_free_bytes.max(1) as f32;
                                let used = device.total_accounted_bytes as f32;
                                let fraction = (used / total).clamp(0.0, 1.0);
                                let fill_color = if fraction > 0.9 || device.is_oom {
                                    Color32::from_rgb(220, 80, 60)
                                } else if idx == 0 {
                                    Color32::from_rgb(60, 140, 230)
                                } else {
                                    Color32::from_rgb(80, 190, 130)
                                };
                                let layers = device
                                    .assigned_layer_range
                                    .map(|(s, e)| format!("layers {s}..{e}"))
                                    .unwrap_or_else(|| "tensor-parallel".into());
                                ui.label(format!(
                                    "GPU {} ({}) · {} · {:.0} / {:.0} MiB free",
                                    device.device_id,
                                    device.device_name,
                                    layers,
                                    device.total_accounted_bytes as f64 / 1024.0 / 1024.0,
                                    device.available_free_bytes as f64 / 1024.0 / 1024.0
                                ));
                                ui.add(
                                    egui::ProgressBar::new(fraction)
                                        .text(format!("{:.1}% of free VRAM", fraction * 100.0))
                                        .fill(fill_color),
                                );
                                ui.small(format!(
                                    "weights {:.1} GiB · scratch {:.1} GiB · comm {:.1} GiB · reserve {:.0} MiB · headroom {:.1} GiB",
                                    device.weight_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                                    device.scratch_buffer_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                                    device.communication_buffer_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                                    device.safety_reserve_bytes as f64 / 1024.0 / 1024.0,
                                    device.remaining_headroom_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                                ));
                                ui.add_space(6.0);
                            }

                            ui.separator();
                            ui.label(RichText::new("Layer and tensor placement").strong());
                            egui::ScrollArea::horizontal()
                                .id_salt("planner_placement_hscroll")
                                .show(ui, |ui| {
                                    egui::Grid::new("planner-placement-table")
                                        .striped(true)
                                        .num_columns(5)
                                        .spacing([12.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.strong("Device");
                                            ui.strong("Layers");
                                            ui.strong("Shard");
                                            ui.strong("Status");
                                            ui.strong("Headroom");
                                            ui.end_row();
                                            for device in &plan.memory_plan.devices {
                                                let layers = device
                                                    .assigned_layer_range
                                                    .map(|(start, end)| format!("{start}..{end}"))
                                                    .unwrap_or_else(|| "tensor-parallel".into());
                                                let shard = device
                                                    .row_split_fraction
                                                    .map(|fraction| {
                                                        format!("{:.1}%", fraction * 100.0)
                                                    })
                                                    .unwrap_or_else(|| "—".into());
                                                ui.label(format!(
                                                    "{} {}",
                                                    device.device_id, device.device_name
                                                ));
                                                ui.label(layers);
                                                ui.label(shard);
                                                ui.label(if device.is_oom {
                                                    "OOM"
                                                } else {
                                                    "ready"
                                                });
                                                ui.label(format!(
                                                    "{:.1} GiB",
                                                    device.remaining_headroom_bytes as f64
                                                        / 1024.0
                                                        / 1024.0
                                                        / 1024.0
                                                ));
                                                ui.end_row();
                                            }
                                        });
                                });
                        } else {
                            let est = estimate_placement(state);
                            let coord_free = state
                                .planner_coordinator_free
                                .trim()
                                .parse::<f32>()
                                .unwrap_or(7168.0)
                                .max(1.0);
                            let coord_total = state
                                .planner_coordinator_vram
                                .trim()
                                .parse::<u64>()
                                .unwrap_or(8192);
                            let coord_ratio = (est.coord_mib / coord_free).clamp(0.0, 1.0);
                            ui.label(format!(
                                "Coordinator Node: {} layers · Est. {:.0} MiB / {:.0} MiB free ({} MiB total)",
                                est.coord_layers, est.coord_mib, coord_free, coord_total
                            ));
                            ui.add(
                                egui::ProgressBar::new(coord_ratio)
                                    .text(format!(
                                        "{:.1}% of free Coordinator VRAM",
                                        coord_ratio * 100.0
                                    ))
                                    .fill(if coord_ratio > 0.9 {
                                        Color32::from_rgb(220, 80, 60)
                                    } else {
                                        Color32::from_rgb(60, 140, 230)
                                    }),
                            );

                            ui.add_space(8.0);
                            let worker_free = state
                                .planner_worker_free
                                .trim()
                                .parse::<f32>()
                                .unwrap_or(6144.0)
                                .max(1.0);
                            let worker_total = state
                                .planner_worker_vram
                                .trim()
                                .parse::<u64>()
                                .unwrap_or(8192);
                            let worker_ratio = (est.worker_mib / worker_free).clamp(0.0, 1.0);
                            ui.label(format!(
                                "Worker Node ({}): {} layers · Est. {:.0} MiB / {:.0} MiB free ({} MiB total)",
                                state.planner_worker_adapter,
                                est.worker_layers,
                                est.worker_mib,
                                worker_free,
                                worker_total
                            ));
                            ui.add(
                                egui::ProgressBar::new(worker_ratio)
                                    .text(format!(
                                        "{:.1}% of free Worker VRAM",
                                        worker_ratio * 100.0
                                    ))
                                    .fill(if worker_ratio > 0.9 {
                                        Color32::from_rgb(220, 80, 60)
                                    } else {
                                        Color32::from_rgb(80, 190, 130)
                                    }),
                            );

                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(format!(
                                    "Estimated activation boundary transfer: {:.2} MiB/step · Predicted RPC overhead: {:.2} ms/step",
                                    est.boundary_kib / 1024.0,
                                    est.rpc_ms
                                ))
                                .small()
                                .weak(),
                            );
                            ui.small("Click '▶ Run live planner & save' for exact MultiGpuPlanner buffer accounting.");
                        }
                    });

                ui.add_space(8.0);

                egui::Frame::group(ui.style())
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.set_width(right_card_w);
                        ui.set_max_width(right_card_w);
                        ui.label(
                            RichText::new("Live hardware & pipeline telemetry overlay").strong(),
                        );
                        ui.separator();
                        ui.add(egui::Label::new(RichText::new(&state.hardware).small()).wrap());
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(RichText::new(&state.worker_status).small()).wrap(),
                        );
                        ui.add_space(4.0);
                        let vram_label = state
                            .live_vram_bytes
                            .filter(|&bytes| bytes > 0)
                            .map(|bytes| {
                                format!("{:.2} GiB", bytes as f64 / 1024.0 / 1024.0 / 1024.0)
                            })
                            .unwrap_or_else(|| "N/A".into());
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!(
                                    "Observed runtime stream: step {} | boundary {:.1} KiB | RPC {:.1} ms | reported VRAM {}",
                                    state.current_step,
                                    state.boundary_kib,
                                    state.rpc_ms,
                                    vram_label
                                ))
                                .small()
                                .color(Color32::from_rgb(130, 200, 255)),
                            )
                            .wrap(),
                        );
                    });

                if !state.planner_output.trim().is_empty() {
                    ui.add_space(8.0);
                    egui::Frame::group(ui.style())
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.set_width(right_card_w);
                            ui.set_max_width(right_card_w);
                            egui::CollapsingHeader::new("Planner execution report")
                                .default_open(true)
                                .show(ui, |ui| {
                                    egui::ScrollArea::both()
                                        .id_salt("planner_report_scroll")
                                        .auto_shrink([false, false])
                                        .max_height(320.0)
                                        .show(ui, |ui| {
                                            ui.monospace(&state.planner_output);
                                        });
                                });
                        });
                }
            });
    });
}

struct HeuristicEstimate {
    coord_mib: f32,
    worker_mib: f32,
    coord_layers: usize,
    worker_layers: usize,
    boundary_kib: f64,
    rpc_ms: f64,
}

fn estimate_placement(state: &UiState) -> HeuristicEstimate {
    let layers = state
        .planner_layers
        .trim()
        .parse::<usize>()
        .unwrap_or(12)
        .max(1);
    let hidden = state.planner_hidden.trim().parse::<f64>().unwrap_or(768.0);
    let ff = state.planner_ff.trim().parse::<f64>().unwrap_or(3072.0);
    let batch = state.planner_batch.trim().parse::<f64>().unwrap_or(8.0);
    let seq = state.planner_seq.trim().parse::<f64>().unwrap_or(768.0);
    let bw = state
        .planner_link_bandwidth
        .trim()
        .parse::<f64>()
        .unwrap_or(0.06)
        .max(0.01);
    let lat_us = state
        .planner_link_latency
        .trim()
        .parse::<f64>()
        .unwrap_or(5000.0);

    // FP32 training footprint per layer: weights + gradients + AdamW m + AdamW v (16 bytes/param)
    // plus an approximate activation checkpointing / attention scratch allowance per layer.
    let params_per_layer = 4.0 * hidden * hidden + 3.0 * hidden * ff;
    let activation_bytes_per_layer = batch * seq * hidden * 16.0;
    let bytes_per_layer = params_per_layer * 16.0 + activation_bytes_per_layer;

    let (coord_layers, worker_layers, coord_mib, worker_mib) = if state.planner_split_mode == "row"
    {
        let fractions = crate::state::parse_tensor_split(&state.planner_tensor_split)
            .unwrap_or_else(|| vec![0.5, 0.5]);
        let total_frac: f64 = fractions.iter().sum();
        let c_frac = fractions.first().copied().unwrap_or(0.5) / total_frac.max(0.001);
        let w_frac = fractions.get(1).copied().unwrap_or(0.5) / total_frac.max(0.001);
        let total_weight_mib = (layers as f64 * bytes_per_layer) / (1024.0 * 1024.0);
        (
            layers,
            layers,
            (total_weight_mib * c_frac) as f32,
            (total_weight_mib * w_frac) as f32,
        )
    } else {
        let req_split = state
            .planner_split_layer
            .parse::<usize>()
            .unwrap_or(layers / 2);
        let c_layers = req_split.clamp(1, (layers.saturating_sub(1)).max(1));
        let w_layers = layers.saturating_sub(c_layers);
        let c_mib = ((c_layers as f64 * bytes_per_layer) / (1024.0 * 1024.0)) as f32;
        let w_mib = ((w_layers as f64 * bytes_per_layer) / (1024.0 * 1024.0)) as f32;
        (c_layers, w_layers, c_mib, w_mib)
    };
    let boundary_elem_bytes = if state.training.boundary_dtype == "int8"
        || state.training.boundary_dtype == "q8"
    {
        1.0625
    } else if state.training.boundary_dtype == "bf16" || state.training.boundary_dtype == "fp16" {
        2.0
    } else {
        4.0
    };
    let boundary_bytes = batch * seq * hidden * boundary_elem_bytes;
    let boundary_kib = boundary_bytes / 1024.0;
    let transfer_ms = (boundary_bytes / (bw * 1_000_000_000.0)) * 1000.0;
    let rpc_ms = transfer_ms * 2.0 + (lat_us / 1000.0) * 2.0;

    HeuristicEstimate {
        coord_mib,
        worker_mib,
        coord_layers,
        worker_layers,
        boundary_kib,
        rpc_ms,
    }
}

fn planner_input_fingerprint(state: &UiState) -> Vec<String> {
    vec![
        state.planner_model.clone(),
        state.planner_split_mode.clone(),
        state.planner_split_layer.clone(),
        state.planner_tensor_split.clone(),
        state.planner_layers.clone(),
        state.planner_heads.clone(),
        state.planner_kv_heads.clone(),
        state.planner_hidden.clone(),
        state.planner_ff.clone(),
        state.planner_vocab_size.clone(),
        state.planner_batch.clone(),
        state.planner_seq.clone(),
        state.planner_coordinator_vram.clone(),
        state.planner_coordinator_free.clone(),
        state.planner_worker_vram.clone(),
        state.planner_worker_free.clone(),
        state.planner_worker_adapter.clone(),
        state.planner_link_bandwidth.clone(),
        state.planner_link_latency.clone(),
        state.planner_link_p2p.to_string(),
        state.planner_lora_rank.clone(),
        state.planner_lora_alpha.clone(),
        state.planner_lora_targets.clone(),
        state.planner_lora_mode.clone(),
    ]
}

fn pull_from_probed_hardware(state: &mut UiState) {
    if let Some((total_mib, free_mib)) = extract_coordinator_vram_mib(&state.hardware) {
        state.planner_coordinator_vram = total_mib.to_string();
        state.planner_coordinator_free = free_mib.to_string();
        state.planner_error = None;
    } else {
        state.planner_error = Some(
            "Local hardware probe reported host RAM only (not discrete GPU VRAM); enter coordinator VRAM manually."
                .into(),
        );
    }
    if state.worker_status.contains("session=") {
        if let Some((adapter_label, _)) = state.worker_status.split_once('|') {
            state.planner_worker_adapter = adapter_label.trim().to_string();
        }
    }
    if let Some(active_node) = state.cluster_nodes.iter().find(|n| {
        n.endpoint
            .trim()
            .eq_ignore_ascii_case(state.worker_endpoint.trim())
            && n.vram_bytes > 0
    }) {
        let mib = 1024 * 1024;
        let total_mib = (active_node.vram_bytes / mib).max(256);
        let free_mib = (active_node
            .vram_bytes
            .saturating_sub(active_node.vram_used_bytes)
            / mib)
            .clamp(128, total_mib);
        state.planner_worker_vram = total_mib.to_string();
        state.planner_worker_free = free_mib.to_string();
        if !active_node.node_id.trim().is_empty() {
            state.planner_worker_adapter = active_node.node_id.clone();
        }
    }
}

fn extract_coordinator_vram_mib(summary: &str) -> Option<(u64, u64)> {
    // Explicit discrete VRAM telemetry when present.
    if let Some(rest) = summary.split("VRAM: ").nth(1) {
        if let Some(num) = rest.split_whitespace().next() {
            if let Ok(gib) = num.parse::<f64>() {
                if gib.is_finite() && gib > 0.0 {
                    let total_mib = (gib * 1024.0).round() as u64;
                    let free_mib = (gib * 0.85 * 1024.0).round() as u64;
                    return Some((total_mib, free_mib));
                }
            }
        }
    }
    // Apple Silicon / unified memory shares physical RAM with the GPU.
    if summary.contains("Unified") {
        if let Some(rest) = summary.split("Unified RAM: ").nth(1) {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(gib) = num.parse::<f64>() {
                    if gib.is_finite() && gib > 0.0 {
                        let total_mib = (gib * 1024.0).round() as u64;
                        let free_mib = (gib * 0.75 * 1024.0).round() as u64;
                        return Some((total_mib, free_mib));
                    }
                }
            }
        }
    }
    None
}

fn build_plan_launch(state: &UiState, output: Option<std::path::PathBuf>) -> PlanLaunch {
    let lora_rank = state.planner_lora_rank.trim().parse::<usize>().unwrap_or(0);
    PlanLaunch {
        model: state.planner_model.clone(),
        split_mode: if state.planner_split_mode == "row" {
            SplitMode::Row
        } else {
            SplitMode::Layer
        },
        layers: state.planner_layers.parse().unwrap_or(1),
        heads: state.planner_heads.parse().unwrap_or(1),
        kv_heads: state.planner_kv_heads.parse().unwrap_or(1),
        hidden: state.planner_hidden.parse().unwrap_or(64),
        ff: state.planner_ff.parse().unwrap_or(160),
        vocab_size: state.planner_vocab_size.parse().unwrap_or(256),
        batch: state.planner_batch.parse().unwrap_or(1),
        seq: state.planner_seq.parse().unwrap_or(64),
        coordinator_vram_mib: state.planner_coordinator_vram.parse().unwrap_or(8192),
        coordinator_free_mib: state.planner_coordinator_free.parse().unwrap_or(7168),
        worker_vram_mib: state.planner_worker_vram.parse().unwrap_or(8192),
        worker_free_mib: state.planner_worker_free.parse().unwrap_or(6144),
        worker_adapter: state.planner_worker_adapter.clone(),
        link_bandwidth_gbps: state.planner_link_bandwidth.parse().unwrap_or(0.06),
        link_latency_us: state.planner_link_latency.parse().unwrap_or(5000.0),
        link_p2p: state.planner_link_p2p,
        lora_rank,
        lora_alpha: state.planner_lora_alpha.parse().unwrap_or(16.0),
        lora_targets: state.planner_lora_targets.clone(),
        lora_mode: state.planner_lora_mode.clone(),
        stage_split_layer: if state.planner_split_mode == "layer" {
            state.planner_split_layer.parse().ok()
        } else {
            None
        },
        tensor_split: if state.planner_split_mode == "row" {
            crate::state::parse_tensor_split(&state.planner_tensor_split)
        } else {
            None
        },
        output,
    }
}

pub fn apply_plan_to_training_studio(state: &mut UiState) {
    let Some(plan) = state.planner_plan.clone() else {
        return;
    };
    if plan.split_mode != SplitMode::Layer {
        state.planner_error = Some(
            "Cannot apply a Row/Tensor-parallel plan to distributed training (zigma-cli --train --from-plan requires Layer split mode)."
                .into(),
        );
        return;
    }
    if !plan.memory_plan.fits_in_vram {
        state.planner_error = Some(
            "Cannot apply an OOM execution plan to Training Studio; adjust geometry/batch/LoRA until fit = yes."
                .into(),
        );
        return;
    }
    state.planner_error = None;
    state.training.execution_plan = state.planner_plan_path.clone();
    state.training.split_mode = match plan.split_mode {
        SplitMode::Layer => "layer".into(),
        SplitMode::Row => "row".into(),
    };
    if let Some(split_layer) = plan.planned_layer_split() {
        state.training.stage_split_layer = split_layer.to_string();
    }
    if let Some(fractions) = plan.planned_tensor_split() {
        state.training.tensor_split = fractions
            .iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(",");
    }
    state.training.model_size = "custom".into();
    if let Some(ref spec) = plan.model_spec {
        state.training.layers = spec.num_layers.to_string();
        state.training.heads = spec.num_attention_heads.to_string();
        state.training.d_model = spec.hidden_dim.to_string();
        state.training.d_ff = spec.intermediate_dim.to_string();
        if let Some(vocab_size) = spec.vocab_size {
            state.training.vocab_size = vocab_size.to_string();
        } else {
            state.training.vocab_size = state.planner_vocab_size.clone();
        }
    } else {
        state.training.layers = state.planner_layers.clone();
        state.training.heads = state.planner_heads.clone();
        state.training.d_model = state.planner_hidden.clone();
        state.training.d_ff = state.planner_ff.clone();
        state.training.vocab_size = state.planner_vocab_size.clone();
    }
    state.training.batch_size = plan
        .batch_size
        .map(|b| b.to_string())
        .unwrap_or_else(|| state.planner_batch.clone());
    state.training.seq_len = plan
        .seq_len
        .map(|s| s.to_string())
        .unwrap_or_else(|| state.planner_seq.clone());
    if plan.memory_plan.devices.len() > 1 {
        state.training.distributed = true;
        if state.training.worker.trim().is_empty() {
            state.training.worker = state.worker_endpoint.clone();
        }
    }
    state.planner_applied_status = Some(format!(
        "Applied plan ({}, {} devices) to Training Studio.",
        plan.split_mode,
        plan.memory_plan.devices.len()
    ));
    state.to_persisted().save();
    state.view = View::Training;
}
