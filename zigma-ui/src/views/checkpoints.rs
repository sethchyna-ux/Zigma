use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{CheckpointInfo, UiState, View};
use crate::theme::palette;
use crate::ui_kit::{self, CardTone};
use eframe::egui::{self, Color32, RichText};
use std::path::{Path, PathBuf};
use zigma_core::training::CheckpointManager;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CheckpointShape {
    d_model: usize,
    num_layers: usize,
    num_heads: usize,
    d_ff: usize,
    vocab_size: usize,
    max_seq_len: usize,
}

fn format_shape_compact(shape: CheckpointShape) -> String {
    format!(
        "d{}·{}L·{}H",
        shape.d_model, shape.num_layers, shape.num_heads
    )
}

fn format_shape_detail(shape: CheckpointShape) -> String {
    format!(
        "d_model={} · layers={} · heads={} · d_ff={} · vocab={} · ctx={}",
        shape.d_model,
        shape.num_layers,
        shape.num_heads,
        shape.d_ff,
        shape.vocab_size,
        shape.max_seq_len
    )
}

fn lookup_checkpoint_shape(ctx: &egui::Context, path: &Path) -> Option<CheckpointShape> {
    let cache_id = egui::Id::unique(("checkpoint_shape_meta", path));
    if let Some(cached) = ctx.data(|d| d.get_temp::<Option<CheckpointShape>>(cache_id)) {
        return cached;
    }
    // Only parse compact JSON headers (<= 2 MiB) so legacy inline-JSON checkpoints never stall the UI thread.
    let loaded = CheckpointManager::resolve_checkpoint_file(path)
        .ok()
        .filter(|target| std::fs::metadata(target).is_ok_and(|meta| meta.len() <= 2 * 1024 * 1024))
        .and_then(|target| CheckpointManager::load_metadata(&target).ok())
        .map(|meta| CheckpointShape {
            d_model: meta.config.d_model,
            num_layers: meta.config.num_layers,
            num_heads: meta.config.num_heads,
            d_ff: meta.config.d_ff,
            vocab_size: meta.config.vocab_size,
            max_seq_len: meta.config.max_seq_len,
        });
    ctx.data_mut(|d| d.insert_temp(cache_id, loaded));
    loaded
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    let verified_count = state.checkpoints.iter().filter(|c| c.verified_ok).count();
    ui_kit::surface_header(
        ui,
        "ATOMIC ZGS2 SNAPSHOTS & DETERMINISTIC RESUME",
        "Checkpoint Vault & Integrity Verifier",
        "Inspect SHA-256 tensor manifests, compare step deltas side-by-side, and launch exact or warm-start resumes.",
        CardTone::CyanNode,
        |ui| {
            if ui
                .button(RichText::new("⟳ Scan Directory").strong().color(palette::CYAN))
                .clicked()
            {
                let dir = PathBuf::from(state.checkpoints_dir.trim());
                state.record_recent_checkpoint_dir(&state.checkpoints_dir.clone());
                state.to_persisted().save();
                bridge.send(BridgeCommand::SetCheckpointWatchDir {
                    dir: dir.clone(),
                    auto_watch: state.auto_watch_checkpoints,
                });
                bridge.send(BridgeCommand::ScanCheckpoints(dir));
            }
            ui_kit::status_pill(
                ui,
                &format!("VERIFIED: {verified_count}/{}", state.checkpoints.len()),
                if verified_count > 0 {
                    CardTone::EmeraldSecure
                } else {
                    CardTone::Neutral
                },
            );
        },
    );

    ui_kit::section_card(
        ui,
        "Directory & Dataset Verification Gate",
        CardTone::Neutral,
        |ui| {
            egui::Grid::new("checkpoints_top_bar_grid")
            .num_columns(3)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                fill_available_width(ui);
                ui.label("Directory");
                let dir_resp = crate::views::grid_text_edit(
                    ui,
                    &mut state.checkpoints_dir,
                    320.0,
                    420.0,
                    "./checkpoints",
                );
                let dir_committed =
                    dir_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button("Choose…")
                        .on_hover_text("Select the directory containing ZGS2 training checkpoints")
                        .clicked()
                    {
                        crate::file_dialog::pick_folder(
                            ui.ctx(),
                            "checkpoints.dir",
                            Some("Choose checkpoint directory"),
                        );
                    }
                    if let Some(path) = crate::file_dialog::take("checkpoints.dir") {
                        let text = path.display().to_string();
                        state.checkpoints_dir = text.clone();
                        state.record_recent_checkpoint_dir(&text);
                        state.to_persisted().save();
                        bridge.send(BridgeCommand::SetCheckpointWatchDir {
                            dir: path,
                            auto_watch: state.auto_watch_checkpoints,
                        });
                    }
                    if !state.recent_checkpoint_dirs.is_empty() {
                        egui::ComboBox::from_id_salt("recent-checkpoint-dirs")
                            .selected_text("Recent dirs")
                            .show_ui(ui, |ui| {
                                for recent in state.recent_checkpoint_dirs.clone() {
                                    if ui
                                        .selectable_label(state.checkpoints_dir == recent, &recent)
                                        .clicked()
                                    {
                                        state.checkpoints_dir = recent.clone();
                                        bridge.send(BridgeCommand::SetCheckpointWatchDir {
                                            dir: PathBuf::from(&recent),
                                            auto_watch: state.auto_watch_checkpoints,
                                        });
                                    }
                                }
                            })
                            .response
                            .on_hover_text("Switch to a recently scanned checkpoint directory");
                    }
                    if ui
                        .button("⟳ Scan")
                        .on_hover_text("Scan the checkpoint directory for atomic ZGS2 checkpoints")
                        .clicked()
                        || dir_committed
                    {
                        let dir = PathBuf::from(state.checkpoints_dir.trim());
                        state.record_recent_checkpoint_dir(&state.checkpoints_dir.clone());
                        state.to_persisted().save();
                        bridge.send(BridgeCommand::SetCheckpointWatchDir {
                            dir: dir.clone(),
                            auto_watch: state.auto_watch_checkpoints,
                        });
                        bridge.send(BridgeCommand::ScanCheckpoints(dir));
                    }
                    if ui
                        .checkbox(&mut state.auto_watch_checkpoints, "Auto-watch directory")
                        .on_hover_text(
                            "Automatically refresh the checkpoint list as new steps are saved",
                        )
                        .changed()
                    {
                        bridge.send(BridgeCommand::SetCheckpointWatchDir {
                            dir: PathBuf::from(state.checkpoints_dir.trim()),
                            auto_watch: state.auto_watch_checkpoints,
                        });
                    }
                });
                ui.end_row();

                ui.label("Dataset");
                crate::views::grid_text_edit(
                    ui,
                    &mut state.training.data,
                    320.0,
                    420.0,
                    "path/to/dataset.txt for SHA-256 verification gate",
                )
                .on_hover_text(
                    "Dataset file used to verify exact SHA-256 identity before resuming a checkpoint",
                );
                ui.horizontal(|ui| {
                    if ui
                        .button("Choose…")
                        .on_hover_text("Browse for the dataset file matching this checkpoint")
                        .clicked()
                    {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "checkpoints.dataset_file",
                            Some("Choose dataset file"),
                            &[],
                        );
                    }
                    if let Some(file) = crate::file_dialog::take("checkpoints.dataset_file") {
                        let path_str = file.display().to_string();
                        if state.training.data != path_str {
                            state.training.data = path_str;
                            state.training.expected_data_sha256.clear();
                        }
                    }
                    if ui
                        .button("🔑 Fingerprint")
                        .on_hover_text(
                            "Compute SHA-256 digest of the dataset for exact resume verification",
                        )
                        .clicked()
                        && !state.training.data.trim().is_empty()
                    {
                        bridge.send(BridgeCommand::Fingerprint(PathBuf::from(
                            state.training.data.trim(),
                        )));
                    }
                });
                ui.end_row();
            });

            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "Dataset identity: {}",
                    if state.dataset_fingerprint.is_empty() {
                        "not calculated"
                    } else {
                        &state.dataset_fingerprint
                    }
                ))
                .monospace()
                .small()
                .color(palette::TEXT_SECONDARY),
            );
        },
    );
    ui.add_space(6.0);

    if state.checkpoints.is_empty() {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.add_space(28.0);
                ui.label(
                    RichText::new(format!(
                        "No atomic checkpoints discovered in '{}'",
                        state.checkpoints_dir
                    ))
                    .strong()
                    .size(15.0),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Click '⟳ Scan' to inspect an existing folder or start a training job in Training Studio.\n\
                         With 'Auto-watch directory' enabled, new ZGS2 checkpoints will appear here automatically.",
                    )
                    .weak(),
                );
                ui.add_space(28.0);
            });
        });
        return;
    }

    let best_validation = state
        .checkpoints
        .iter()
        .filter_map(|checkpoint| checkpoint.validation_loss)
        .filter(|loss| loss.is_finite())
        .min_by(f32::total_cmp);
    let latest_idx = state.checkpoints.len().saturating_sub(1);

    let avail_h = ui.available_height();
    let table_max_h = if state.selected_checkpoint.is_some() {
        (avail_h * 0.36).clamp(140.0, 280.0)
    } else {
        (avail_h * 0.65).clamp(180.0, 420.0)
    };

    egui::ScrollArea::both()
        .id_salt("checkpoints-table-scroll")
        .auto_shrink([false, true])
        .max_height(table_max_h)
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::Grid::new("checkpoints_table_grid")
                .num_columns(9)
                .striped(true)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    ui.strong("Checkpoint");
                    ui.strong("Step");
                    ui.strong("Shape");
                    ui.strong("Loss / Val");
                    ui.strong("Integrity");
                    ui.strong("Dataset SHA-256");
                    ui.strong("Plan Hash");
                    ui.strong("ZGS2 Shards");
                    ui.strong("1-Click Actions");
                    ui.end_row();

                    for index in 0..state.checkpoints.len() {
                        let checkpoint = state.checkpoints[index].clone();
                        let selected = state.selected_checkpoint == Some(index);
                        let is_diff_b = state.compare_checkpoint == Some(index);
                        let is_latest = index == latest_idx;
                        let best_marker = best_validation
                            .zip(checkpoint.validation_loss)
                            .is_some_and(|(best, loss)| loss == best);
                        let dir_name = checkpoint
                            .path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| checkpoint.path.display().to_string());

                        if ui
                            .selectable_label(
                                selected,
                                format!(
                                    "{}{dir_name} ({:.1} MiB)",
                                    if best_marker { "[BEST] " } else { "" },
                                    checkpoint.bytes as f64 / 1024.0 / 1024.0
                                ),
                            )
                            .clicked()
                        {
                            state.selected_checkpoint = Some(index);
                            state.inference_checkpoint = checkpoint.path.display().to_string();
                            state.checkpoint_verification = verify_dataset(state, &checkpoint);
                        }

                        ui.label(checkpoint.step.to_string());
                        if let Some(shape) = lookup_checkpoint_shape(ui.ctx(), &checkpoint.path) {
                            ui.label(
                                RichText::new(format_shape_compact(shape))
                                    .monospace()
                                    .small(),
                            )
                            .on_hover_text(format_shape_detail(shape));
                        } else {
                            ui.label(
                                RichText::new(format!(
                                    "{:.1}M",
                                    checkpoint.parameters as f64 / 1_000_000.0
                                ))
                                .monospace()
                                .small()
                                .weak(),
                            );
                        }
                        ui.label(format!(
                            "{:.4} / {}",
                            checkpoint.loss,
                            checkpoint
                                .validation_loss
                                .map(|loss| format!("{loss:.4}"))
                                .unwrap_or_else(|| "n/a".into())
                        ));
                        let integrity_label = if checkpoint.verified_ok {
                            RichText::new("✓ SHA-256")
                                .color(Color32::from_rgb(90, 210, 130))
                                .small()
                        } else {
                            RichText::new("✗ UNVERIFIED/CORRUPT")
                                .color(Color32::from_rgb(245, 95, 95))
                                .small()
                        };
                        let integrity_resp = ui.label(integrity_label);
                        if let Some(ref detail) = checkpoint.verification_detail {
                            integrity_resp.on_hover_text(detail);
                        }
                        ui.label(
                            RichText::new(short_hash(checkpoint.dataset_identity.as_deref()))
                                .monospace()
                                .small(),
                        );
                        ui.label(
                            RichText::new(short_hash(checkpoint.execution_plan_hash.as_deref()))
                                .monospace()
                                .small(),
                        );
                        ui.label(if checkpoint.has_worker {
                            short_hash(checkpoint.worker_snapshot_hash.as_deref())
                        } else {
                            "local".into()
                        });

                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(is_diff_b, "Diff B")
                                .on_hover_text("Compare against selected checkpoint A")
                                .clicked()
                            {
                                state.compare_checkpoint =
                                    if is_diff_b { None } else { Some(index) };
                            }
                            if ui
                                .small_button("↻ Resume")
                                .on_hover_text(
                                    "Load this checkpoint into Training Studio for exact resume",
                                )
                                .clicked()
                            {
                                handoff_resume_in_studio(state, &checkpoint);
                            }
                            if ui
                                .small_button("🧪 Infer")
                                .on_hover_text(
                                    "Open this checkpoint in Inference / WGSL Playground",
                                )
                                .clicked()
                            {
                                state.inference_checkpoint = checkpoint.path.display().to_string();
                                state.view = View::Inference;
                            }
                            if ui
                                .small_button("🔐 Audit")
                                .on_hover_text(
                                    "Inspect SHA-256 manifest & integrity in Security Center",
                                )
                                .clicked()
                            {
                                bridge.send(BridgeCommand::InspectCheckpoint(
                                    checkpoint.path.clone(),
                                ));
                                state.view = View::Security;
                            }
                            if ui
                                .add_enabled(!is_latest, egui::Button::new("🗑 Delete").small())
                                .on_disabled_hover_text(
                                    "Latest checkpoint is protected from deletion",
                                )
                                .clicked()
                            {
                                bridge.send(BridgeCommand::DeleteCheckpoint {
                                    dir: PathBuf::from(state.checkpoints_dir.trim()),
                                    checkpoint: checkpoint.path.clone(),
                                });
                            }
                        });
                        ui.end_row();
                    }
                });
        });

    if let Some(index) = state
        .selected_checkpoint
        .and_then(|index| state.checkpoints.get(index))
        .cloned()
    {
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("checkpoints-detail-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                fill_available_width(ui);
                let selected_shape = lookup_checkpoint_shape(ui.ctx(), &index.path);
                ui.heading(format!("Checkpoint step {}", index.step));
                ui.label(format!("Path: {}", index.path.display()));
                ui.label(format!(
                    "Format version: {} | timestamp: {}",
                    index.version, index.timestamp
                ));
                ui.label(format!(
                    "Parameters: {} | cursor: {} | optimizer tensors: {}",
                    index.parameters, index.dataset_cursor, index.optimizer_tensors
                ));
                if let Some(shape) = selected_shape {
                    ui.label(format!("Model shape: {}", format_shape_detail(shape)));
                }
                ui.label(format!(
                    "Training loss: {:.5} | validation loss: {}",
                    index.loss,
                    index
                        .validation_loss
                        .map(|loss| format!("{loss:.5}"))
                        .unwrap_or_else(|| "not recorded".into())
                ));
                ui.label(format!(
                    "Distributed worker state: {} | ZGS2 manifest: {}",
                    if index.has_worker {
                        "present"
                    } else {
                        "not present"
                    },
                    index
                        .worker_snapshot_hash
                        .as_deref()
                        .unwrap_or("not recorded (legacy checkpoint)")
                ));
                ui.label(format!(
                    "Execution plan: {}",
                    index
                        .execution_plan_hash
                        .as_deref()
                        .unwrap_or("not recorded (unplanned run)")
                ));
                if index.verified_ok {
                    ui.colored_label(
                        Color32::from_rgb(90, 210, 130),
                        format!(
                            "Tensor integrity: {}",
                            index
                                .verification_detail
                                .as_deref()
                                .unwrap_or("SHA-256 verified")
                        ),
                    );
                } else {
                    ui.colored_label(
                        Color32::from_rgb(245, 95, 95),
                        format!(
                            "Tensor integrity FAILED: {}",
                            index
                                .verification_detail
                                .as_deref()
                                .unwrap_or("not verified")
                        ),
                    );
                }
                ui.label(&state.checkpoint_verification);

                ui.horizontal_wrapped(|ui| {
                    let dataset_matches =
                        state.checkpoint_verification == "Dataset identity verified";
                    let distributed_checkpoint = index.has_worker;
                    let distributed_form = state.training.distributed;
                    let topology_matches = distributed_checkpoint == distributed_form;
                    let exact_enabled = index.verified_ok && dataset_matches && topology_matches;
                    if ui
                        .add_enabled(exact_enabled, egui::Button::new("Use exact resume"))
                        .clicked()
                    {
                        let p_str = index.path.display().to_string();
                        if !state.populate_from_checkpoint_path(&p_str, true) {
                            state.training.resume = p_str;
                            state.training.warm_start.clear();
                        }
                    }
                    if ui.button("Use warm start").clicked() {
                        let p_str = index.path.display().to_string();
                        if !state.populate_from_checkpoint_path(&p_str, false) {
                            state.training.warm_start = p_str;
                            state.training.resume.clear();
                        }
                    }
                    if !index.verified_ok {
                        ui.colored_label(
                            Color32::from_rgb(245, 95, 95),
                            "Checkpoint integrity check failed; exact resume disabled",
                        );
                    } else if !topology_matches {
                        ui.colored_label(
                            Color32::YELLOW,
                            "Topology mismatch: exact resume disabled; use warm start",
                        );
                    } else if !dataset_matches {
                        ui.colored_label(
                            Color32::YELLOW,
                            "Fingerprint the matching dataset before exact resume",
                        );
                    }
                });

                if let Some(cmp_b) = state
                    .compare_checkpoint
                    .and_then(|idx| state.checkpoints.get(idx))
                    .cloned()
                {
                    ui.separator();
                    ui.heading(format!(
                        "Side-by-side Checkpoint Diff: step {} (A) vs step {} (B)",
                        index.step, cmp_b.step
                    ));
                    let step_delta = cmp_b.step as isize - index.step as isize;
                    let loss_delta = cmp_b.loss - index.loss;
                    let val_delta = match (index.validation_loss, cmp_b.validation_loss) {
                        (Some(a), Some(b)) => format!("{:+.5}", b - a),
                        _ => "n/a".into(),
                    };
                    let cursor_delta = cmp_b.dataset_cursor as i128 - index.dataset_cursor as i128;
                    let plan_aligned = index.execution_plan_hash == cmp_b.execution_plan_hash;
                    let worker_aligned = index.has_worker == cmp_b.has_worker
                        && index.worker_snapshot_hash.is_some()
                            == cmp_b.worker_snapshot_hash.is_some();
                    let cmp_b_shape = lookup_checkpoint_shape(ui.ctx(), &cmp_b.path);
                    let shape_aligned = match (selected_shape, cmp_b_shape) {
                        (Some(a), Some(b)) if a == b => "MATCH",
                        (Some(_), Some(_)) => "CHANGED",
                        _ => "n/a",
                    };

                    egui::ScrollArea::horizontal()
                        .id_salt("checkpoint-diff-hscroll")
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            egui::Grid::new("checkpoint-diff-grid")
                                .striped(true)
                                .num_columns(4)
                                .spacing([14.0, 6.0])
                                .show(ui, |ui| {
                                    ui.strong("Metric");
                                    ui.strong(format!("A (step {})", index.step));
                                    ui.strong(format!("B (step {})", cmp_b.step));
                                    ui.strong("Delta / Alignment");
                                    ui.end_row();

                                    ui.label("Step");
                                    ui.label(index.step.to_string());
                                    ui.label(cmp_b.step.to_string());
                                    ui.label(format!("{step_delta:+}"));
                                    ui.end_row();

                                    ui.label("Model shape");
                                    ui.label(
                                        selected_shape
                                            .map(format_shape_compact)
                                            .unwrap_or_else(|| "n/a".into()),
                                    );
                                    ui.label(
                                        cmp_b_shape
                                            .map(format_shape_compact)
                                            .unwrap_or_else(|| "n/a".into()),
                                    );
                                    ui.label(shape_aligned);
                                    ui.end_row();

                                    ui.label("Train loss");
                                    ui.label(format!("{:.5}", index.loss));
                                    ui.label(format!("{:.5}", cmp_b.loss));
                                    ui.label(format!("{loss_delta:+.5}"));
                                    ui.end_row();

                                    ui.label("Validation loss");
                                    ui.label(
                                        index
                                            .validation_loss
                                            .map(|v| format!("{v:.5}"))
                                            .unwrap_or_else(|| "n/a".into()),
                                    );
                                    ui.label(
                                        cmp_b
                                            .validation_loss
                                            .map(|v| format!("{v:.5}"))
                                            .unwrap_or_else(|| "n/a".into()),
                                    );
                                    ui.label(val_delta);
                                    ui.end_row();

                                    ui.label("Dataset cursor");
                                    ui.label(index.dataset_cursor.to_string());
                                    ui.label(cmp_b.dataset_cursor.to_string());
                                    ui.label(format!("{cursor_delta:+}"));
                                    ui.end_row();

                                    ui.label("Execution plan hash");
                                    ui.label(short_hash(index.execution_plan_hash.as_deref()));
                                    ui.label(short_hash(cmp_b.execution_plan_hash.as_deref()));
                                    ui.label(if plan_aligned { "MATCH" } else { "CHANGED" });
                                    ui.end_row();

                                    ui.label("ZGS2 worker shard");
                                    ui.label(if index.has_worker { "present" } else { "local" });
                                    ui.label(if cmp_b.has_worker { "present" } else { "local" });
                                    ui.label(if worker_aligned {
                                        "ALIGNED"
                                    } else {
                                        "MISMATCH"
                                    });
                                    ui.end_row();
                                });
                        });
                }
            });
    }
}

fn short_hash(value: Option<&str>) -> String {
    value
        .map(|h| {
            let trimmed = h.strip_prefix("sha256:").unwrap_or(h);
            trimmed.chars().take(12).collect::<String>()
        })
        .unwrap_or_else(|| "none".into())
}

fn handoff_resume_in_studio(state: &mut UiState, checkpoint: &CheckpointInfo) {
    let p_str = checkpoint.path.display().to_string();
    if !state.populate_from_checkpoint_path(&p_str, true) {
        state.training.distributed = checkpoint.has_worker;
        if checkpoint.has_worker && state.training.worker.trim().is_empty() {
            state.training.worker = state.worker_endpoint.clone();
        }
        state.training.resume = p_str;
        state.training.warm_start.clear();
    }
    state.view = View::Training;
}

fn verify_dataset(state: &UiState, checkpoint: &CheckpointInfo) -> String {
    match (
        &checkpoint.dataset_identity,
        state.dataset_fingerprint.is_empty(),
    ) {
        (None, _) => "No dataset identity recorded in this checkpoint".into(),
        (Some(expected), false) if expected == &state.dataset_fingerprint => {
            "Dataset identity verified".into()
        }
        (Some(expected), false) => format!(
            "Dataset mismatch: checkpoint {expected}, current {}",
            state.dataset_fingerprint
        ),
        (Some(_), true) => "Fingerprint the selected dataset before resuming".into(),
    }
}
