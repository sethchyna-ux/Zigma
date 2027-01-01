use crate::bridge::image_scratch::{ScratchDitGenLaunch, ScratchDitTrainLaunch};
use crate::bridge::{Bridge, BridgeCommand};
use crate::file_dialog;
use crate::state::UiState;
use crate::ui_kit::{section_card, status_pill, surface_header, CardTone};
use eframe::egui::{self, RichText, TextEdit};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

struct ScratchLivePollResult {
    summary: String,
    has_live_cli: bool,
    preview: Option<(PathBuf, Vec<u8>)>,
}

fn scratch_poll_in_flight() -> &'static AtomicBool {
    static FLAG: AtomicBool = AtomicBool::new(false);
    &FLAG
}

fn scratch_poll_slot() -> &'static Mutex<Option<ScratchLivePollResult>> {
    static SLOT: OnceLock<Mutex<Option<ScratchLivePollResult>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Reads only the final 4 KiB of a `.metrics.jsonl` file so large training logs are never
/// loaded wholly into RAM just to parse the last JSON line.
fn read_tail_last_line(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    const MAX_TAIL: u64 = 4096;
    if len > MAX_TAIL {
        let _ = file.seek(SeekFrom::End(-(MAX_TAIL as i64)));
    }
    let mut buf = Vec::with_capacity(len.min(MAX_TAIL) as usize);
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    text.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(str::to_string)
}

fn consume_file_dialogs(state: &mut UiState) {
    let sd = &mut state.image_studio.scratch_dit;
    if let Some(p) = file_dialog::take("scratch_dit.data_dir") {
        sd.data_dir = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.val_dir") {
        sd.val_dir = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.tokenizer_path") {
        sd.tokenizer_path = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.checkpoint_dir") {
        sd.checkpoint_dir = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.warm_start") {
        sd.warm_start = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.vae_path") {
        sd.vae_path = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.gen_checkpoint_dir") {
        sd.gen_checkpoint_dir = p.display().to_string();
    }
    if let Some(p) = file_dialog::take("scratch_dit.gen_out_path") {
        sd.gen_out_path = p.display().to_string();
    }
}

fn find_latest_preview_png(roots: &[&str]) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for root in roots {
        let root_path = Path::new(root);
        let Ok(rd) = std::fs::read_dir(root_path) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let preview = p.join("preview.png");
                if preview.is_file() {
                    if let Ok(m) = preview.metadata().and_then(|md| md.modified()) {
                        if best.as_ref().is_none_or(|(t, _)| m > *t) {
                            best = Some((m, preview));
                        }
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

fn poll_live_cli_scratch(state: &mut UiState, ctx: &egui::Context) {
    let sd = &mut state.image_studio.scratch_dit;

    // Drain any completed background poll without blocking the UI thread.
    if let Ok(mut guard) = scratch_poll_slot().try_lock() {
        if let Some(res) = guard.take() {
            sd.live_cli_summary = res.summary;
            if let Some((path, bytes)) = res.preview {
                sd.preview_png_bytes = Some(bytes);
                sd.live_preview_path = Some(path);
            }
            if res.has_live_cli {
                ctx.request_repaint_after(std::time::Duration::from_millis(2_500));
            }
        }
    }

    let now = zigma_core::db::now_ms();
    if now - sd.live_last_poll_ms < 2_500 {
        if sd.live_cli_summary.contains("LIVE CLI:") {
            ctx.request_repaint_after(std::time::Duration::from_millis(2_500));
        }
        return;
    }
    if scratch_poll_in_flight()
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    sd.live_last_poll_ms = now;

    let checkpoint_dir = sd.checkpoint_dir.clone();
    let prev_preview_path = sd.live_preview_path.clone();
    let ctx_clone = ctx.clone();

    let spawned = std::thread::Builder::new()
        .name("zigma-scratch-poll".into())
        .spawn(move || {
            let mut lines = Vec::new();
            let mut has_live_cli = false;
            if let Ok(out) = std::process::Command::new("pgrep")
                .args(["-fl", "zigma-cli.*--train-image-scratch"])
                .output()
            {
                let txt = String::from_utf8_lossy(&out.stdout);
                for line in txt.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    has_live_cli = true;
                    lines.push(format!("LIVE CLI: {line}"));
                }
            }

            let runs_dir = Path::new(".zigma/runs");
            if let Ok(rd) = std::fs::read_dir(runs_dir) {
                let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
                for entry in rd.flatten() {
                    let p = entry.path();
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name.contains("scratch") && name.ends_with(".metrics.jsonl") {
                        if let Ok(m) = entry.metadata().and_then(|md| md.modified()) {
                            if newest.as_ref().is_none_or(|(t, _)| m > *t) {
                                newest = Some((m, p));
                            }
                        }
                    }
                }
                if let Some((_, path)) = newest {
                    if let Some(last) = read_tail_last_line(&path) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&last) {
                            let step = v.get("step").and_then(|x| x.as_u64()).unwrap_or(0);
                            let max_steps =
                                v.get("max_steps").and_then(|x| x.as_u64()).unwrap_or(0);
                            let loss = v.get("train_loss").and_then(|x| x.as_f64()).unwrap_or(0.0);
                            let ms = v
                                .get("step_time_ms")
                                .and_then(|x| x.as_f64())
                                .unwrap_or(0.0);
                            lines.push(format!(
                                "Telemetry: step {step}/{max_steps} | loss {loss:.4} | {ms:.0} ms/step"
                            ));
                        }
                    }
                }
            }

            let mut ckpt_roots = vec![
                checkpoint_dir,
                "checkpoints/zigma_image_scratch_v1".to_string(),
            ];
            if let Ok(rd) = std::fs::read_dir("checkpoints") {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                            if name.contains("scratch") {
                                ckpt_roots.push(p.display().to_string());
                            }
                        }
                    }
                }
            }
            let ckpt_refs: Vec<&str> = ckpt_roots.iter().map(|s| s.as_str()).collect();
            let mut preview = None;
            if let Some(prev) = find_latest_preview_png(&ckpt_refs) {
                if prev_preview_path.as_ref() != Some(&prev) {
                    if let Ok(bytes) = std::fs::read(&prev) {
                        preview = Some((prev.clone(), bytes));
                    }
                }
                lines.push(format!("Latest preview: {}", prev.display()));
            }

            if let Ok(mut guard) = scratch_poll_slot().lock() {
                *guard = Some(ScratchLivePollResult {
                    summary: lines.join("\n"),
                    has_live_cli,
                    preview,
                });
            }
            scratch_poll_in_flight().store(false, Ordering::SeqCst);
            ctx_clone.request_repaint();
        });
    if spawned.is_err() {
        scratch_poll_in_flight().store(false, Ordering::SeqCst);
    }
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    consume_file_dialogs(state);
    poll_live_cli_scratch(state, ui.ctx());

    let sd = &mut state.image_studio.scratch_dit;
    let has_live_cli = sd.live_cli_summary.contains("LIVE CLI:");

    surface_header(
        ui,
        "FROM-SCRATCH RECTIFIED FLOW TRANSFORMER (ZERO SDXL / ZERO LORA)",
        "Zigma Flow-Matching DiT Studio",
        "Train a native text-to-image Diffusion Transformer from scratch on image+caption pairs and sample directly.",
        CardTone::CyanNode,
        |ui| {
            let (lbl, tone) = if sd.is_training || has_live_cli {
                ("TRAINING SCRATCH DiT", CardTone::AmberWarn)
            } else if sd.is_generating {
                ("SAMPLING IMAGE", CardTone::CyanNode)
            } else {
                ("IDLE", CardTone::EmeraldSecure)
            };
            status_pill(ui, lbl, tone);
        },
    );

    ui.add_space(6.0);
    ui.columns(2, |cols| {
        cols[0].vertical(|ui| {
            section_card(
                ui,
                "1. Train Flow-Matching DiT from Scratch",
                CardTone::Neutral,
                |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Preset:").small().strong());
                        if ui
                            .small_button("Scaled Latent DiT (128px · 8ch VAE · 12L/384d)")
                            .clicked()
                        {
                            sd.image_size = "128".into();
                            sd.patch_size = "2".into();
                            sd.dim = "384".into();
                            sd.layers = "12".into();
                            sd.heads = "6".into();
                            sd.text_layers = "4".into();
                            sd.latent_channels = "8".into();
                            sd.vae_downsample = "4".into();
                            sd.vae_steps = "800".into();
                            sd.split_layer = "6".into();
                            sd.dist_mode = "pipeline".into();
                        }
                        if ui
                            .small_button("Pixel DiT (64px · No VAE · 8L/256d)")
                            .clicked()
                        {
                            sd.image_size = "64".into();
                            sd.patch_size = "2".into();
                            sd.dim = "256".into();
                            sd.layers = "8".into();
                            sd.heads = "4".into();
                            sd.text_layers = "2".into();
                            sd.latent_channels = "0".into();
                            sd.vae_downsample = "1".into();
                            sd.split_layer = "4".into();
                        }
                    });
                    ui.add_space(4.0);
                    egui::Grid::new("scratch_dit_train_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Train Data Dir");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.data_dir).desired_width(220.0));
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_folder(
                                        ui.ctx(),
                                        "scratch_dit.data_dir",
                                        Some("Select Training Image+Caption Directory"),
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Val Data Dir");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.val_dir).desired_width(220.0));
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_folder(
                                        ui.ctx(),
                                        "scratch_dit.val_dir",
                                        Some("Select Validation Image+Caption Directory"),
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Tokenizer JSON");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.tokenizer_path)
                                        .desired_width(220.0),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_file(
                                        ui.ctx(),
                                        "scratch_dit.tokenizer_path",
                                        Some("Select Zigma Tokenizer JSON"),
                                        &[("JSON", &["json"])],
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Checkpoint Dir");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.checkpoint_dir)
                                        .desired_width(220.0),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_folder(
                                        ui.ctx(),
                                        "scratch_dit.checkpoint_dir",
                                        Some("Select Output Checkpoint Directory"),
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Warm Start Dir");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.warm_start)
                                        .desired_width(220.0)
                                        .hint_text("Optional existing step_XXXXXXXX"),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_folder(
                                        ui.ctx(),
                                        "scratch_dit.warm_start",
                                        Some("Select Warm-Start Checkpoint Directory"),
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Image / Patch");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.image_size).desired_width(60.0),
                                );
                                ui.label("px  |  patch");
                                ui.add(
                                    TextEdit::singleline(&mut sd.patch_size).desired_width(50.0),
                                );
                            });
                            ui.end_row();

                            ui.label("Dim / Layers / Heads");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.dim).desired_width(60.0));
                                ui.label("/");
                                ui.add(TextEdit::singleline(&mut sd.layers).desired_width(45.0));
                                ui.label("/");
                                ui.add(TextEdit::singleline(&mut sd.heads).desired_width(45.0));
                                ui.label("txt");
                                ui.add(
                                    TextEdit::singleline(&mut sd.text_layers).desired_width(35.0),
                                );
                            });
                            ui.end_row();

                            ui.label("Latent VAE (Ch / Down / Steps)");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.latent_channels)
                                        .desired_width(42.0),
                                );
                                ui.label("ch  |  ÷");
                                ui.add(
                                    TextEdit::singleline(&mut sd.vae_downsample)
                                        .desired_width(36.0),
                                );
                                ui.label("steps");
                                ui.add(TextEdit::singleline(&mut sd.vae_steps).desired_width(55.0));
                            });
                            ui.end_row();

                            ui.label("Pretrained VAE");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.vae_path)
                                        .desired_width(220.0)
                                        .hint_text(
                                            "Optional vae.safetensors (blank trains new VAE)",
                                        ),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_file(
                                        ui.ctx(),
                                        "scratch_dit.vae_path",
                                        Some("Select Pretrained ZigmaConvVAE Safetensors"),
                                        &[("Safetensors", &["safetensors"])],
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Steps / Batch / LR");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.steps).desired_width(65.0));
                                ui.label("bs");
                                ui.add(
                                    TextEdit::singleline(&mut sd.batch_size).desired_width(40.0),
                                );
                                ui.label("lr");
                                ui.add(
                                    TextEdit::singleline(&mut sd.learning_rate).desired_width(65.0),
                                );
                            });
                            ui.end_row();

                            ui.label("Clip / Dropout");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.grad_clip).desired_width(55.0));
                                ui.label("drop");
                                ui.add(
                                    TextEdit::singleline(&mut sd.caption_dropout)
                                        .desired_width(55.0),
                                );
                                ui.checkbox(&mut sd.prefer_metal, "Metal GPU");
                            });
                            ui.end_row();

                            ui.label("Eval / Save Every");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.eval_interval).desired_width(60.0),
                                );
                                ui.label("/");
                                ui.add(
                                    TextEdit::singleline(&mut sd.checkpoint_interval)
                                        .desired_width(60.0),
                                );
                            });
                            ui.end_row();

                            ui.label("Cluster Mode");
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt("scratch_dit_dist_mode")
                                    .selected_text(match sd.dist_mode.as_str() {
                                        "pipeline" => "Pipeline-Parallel",
                                        "data_parallel" => "Data-Parallel",
                                        _ => "Local",
                                    })
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut sd.dist_mode,
                                            "local".into(),
                                            "Local",
                                        );
                                        ui.selectable_value(
                                            &mut sd.dist_mode,
                                            "pipeline".into(),
                                            "Pipeline-Parallel",
                                        );
                                        ui.selectable_value(
                                            &mut sd.dist_mode,
                                            "data_parallel".into(),
                                            "Data-Parallel",
                                        );
                                    });
                                if sd.dist_mode == "pipeline" {
                                    ui.label("split");
                                    ui.add(
                                        TextEdit::singleline(&mut sd.split_layer)
                                            .desired_width(36.0),
                                    );
                                }
                            });
                            ui.end_row();

                            if sd.dist_mode != "local" {
                                ui.label("Worker Endpoint");
                                ui.add(
                                    TextEdit::singleline(&mut sd.worker_endpoint)
                                        .desired_width(220.0),
                                );
                                ui.end_row();
                            }
                        });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                !sd.is_training && !sd.is_generating,
                                egui::Button::new(RichText::new("▶ Train from Scratch").strong()),
                            )
                            .clicked()
                        {
                            sd.is_training = true;
                            sd.status_line =
                                "Starting from-scratch Flow-Matching DiT training…".into();
                            let val_dir = (!sd.val_dir.trim().is_empty())
                                .then(|| PathBuf::from(sd.val_dir.trim()));
                            let tok = (!sd.tokenizer_path.trim().is_empty())
                                .then(|| PathBuf::from(sd.tokenizer_path.trim()));
                            let ws = (!sd.warm_start.trim().is_empty())
                                .then(|| PathBuf::from(sd.warm_start.trim()));
                            let vp = (!sd.vae_path.trim().is_empty())
                                .then(|| PathBuf::from(sd.vae_path.trim()));
                            bridge.send(BridgeCommand::StartScratchDitTrain(Box::new(
                                ScratchDitTrainLaunch {
                                    data_dir: PathBuf::from(sd.data_dir.trim()),
                                    val_dir,
                                    tokenizer_path: tok,
                                    checkpoint_dir: PathBuf::from(sd.checkpoint_dir.trim()),
                                    warm_start: ws,
                                    image_size: sd.image_size.trim().parse().unwrap_or(128),
                                    patch_size: sd.patch_size.trim().parse().unwrap_or(2),
                                    dim: sd.dim.trim().parse().unwrap_or(384),
                                    layers: sd.layers.trim().parse().unwrap_or(12),
                                    heads: sd.heads.trim().parse().unwrap_or(6),
                                    text_layers: sd.text_layers.trim().parse().unwrap_or(4),
                                    latent_channels: sd
                                        .latent_channels
                                        .trim()
                                        .parse()
                                        .unwrap_or(8),
                                    vae_downsample: sd.vae_downsample.trim().parse().unwrap_or(4),
                                    vae_steps: sd.vae_steps.trim().parse().unwrap_or(800),
                                    vae_path: vp,
                                    steps: sd.steps.trim().parse().unwrap_or(5000),
                                    batch_size: sd.batch_size.trim().parse().unwrap_or(4),
                                    learning_rate: sd.learning_rate.trim().parse().unwrap_or(2e-4),
                                    grad_clip: sd.grad_clip.trim().parse().unwrap_or(1.0),
                                    caption_dropout: sd
                                        .caption_dropout
                                        .trim()
                                        .parse()
                                        .unwrap_or(0.10),
                                    eval_interval: sd.eval_interval.trim().parse().unwrap_or(100),
                                    checkpoint_interval: sd
                                        .checkpoint_interval
                                        .trim()
                                        .parse()
                                        .unwrap_or(250),
                                    prefer_metal: sd.prefer_metal,
                                    dist_mode: sd.dist_mode.clone(),
                                    worker_endpoint: sd.worker_endpoint.clone(),
                                    split_layer: sd.split_layer.trim().parse().unwrap_or(4),
                                },
                            )));
                        }
                        if ui
                            .add_enabled(sd.is_training, egui::Button::new("⏹ Stop"))
                            .clicked()
                        {
                            bridge.send(BridgeCommand::StopScratchDitTrain);
                            sd.status_line = "Stopping training after current step…".into();
                        }
                    });
                },
            );
        });

        cols[1].vertical(|ui| {
            section_card(
                ui,
                "2. Generate & Live CLI Sync (No SDXL)",
                CardTone::Neutral,
                |ui| {
                    if !sd.live_cli_summary.is_empty() {
                        egui::Frame::group(ui.style())
                            .inner_margin(6.0)
                            .show(ui, |ui| {
                                ui.label(RichText::new(&sd.live_cli_summary).small().monospace());
                            });
                        ui.add_space(6.0);
                    }

                    egui::Grid::new("scratch_dit_gen_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Checkpoint");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.gen_checkpoint_dir)
                                        .desired_width(220.0),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::pick_folder(
                                        ui.ctx(),
                                        "scratch_dit.gen_checkpoint_dir",
                                        Some("Select Scratch DiT Checkpoint (step_XXXXXXXX)"),
                                    );
                                }
                            });
                            ui.end_row();

                            ui.label("Prompt");
                            ui.add(
                                TextEdit::multiline(&mut sd.gen_prompt)
                                    .desired_rows(2)
                                    .desired_width(280.0),
                            );
                            ui.end_row();

                            ui.label("Steps / CFG / Seed");
                            ui.horizontal(|ui| {
                                ui.add(TextEdit::singleline(&mut sd.gen_steps).desired_width(45.0));
                                ui.label("cfg");
                                ui.add(
                                    TextEdit::singleline(&mut sd.gen_cfg_scale).desired_width(45.0),
                                );
                                ui.label("seed");
                                ui.add(TextEdit::singleline(&mut sd.gen_seed).desired_width(55.0));
                            });
                            ui.end_row();

                            ui.label("Output PNG");
                            ui.horizontal(|ui| {
                                ui.add(
                                    TextEdit::singleline(&mut sd.gen_out_path).desired_width(220.0),
                                );
                                if ui.small_button("Browse…").clicked() {
                                    file_dialog::save_file(
                                        ui.ctx(),
                                        "scratch_dit.gen_out_path",
                                        Some("Save Generated PNG"),
                                        &[("PNG Image", &["png"])],
                                    );
                                }
                            });
                            ui.end_row();
                        });

                    ui.add_space(6.0);
                    if ui
                        .add_enabled(
                            !sd.is_training && !sd.is_generating,
                            egui::Button::new(RichText::new("🎨 Generate Scratch Image").strong()),
                        )
                        .clicked()
                    {
                        sd.is_generating = true;
                        sd.status_line = "Sampling Flow-Matching DiT…".into();
                        let tok = (!sd.tokenizer_path.trim().is_empty())
                            .then(|| PathBuf::from(sd.tokenizer_path.trim()));
                        bridge.send(BridgeCommand::GenerateScratchDitImage(Box::new(
                            ScratchDitGenLaunch {
                                checkpoint_dir: PathBuf::from(sd.gen_checkpoint_dir.trim()),
                                tokenizer_path: tok,
                                prompt: sd.gen_prompt.clone(),
                                steps: sd.gen_steps.trim().parse().unwrap_or(30),
                                cfg_scale: sd.gen_cfg_scale.trim().parse().unwrap_or(3.5),
                                seed: sd.gen_seed.trim().parse().unwrap_or(42),
                                out_path: PathBuf::from(sd.gen_out_path.trim()),
                                prefer_metal: sd.prefer_metal,
                            },
                        )));
                    }

                    ui.add_space(6.0);
                    ui.label(RichText::new(&sd.status_line).small());

                    thread_local! {
                        static PREVIEW_TEX: std::cell::RefCell<
                            Option<((usize, u64), egui::TextureHandle)>,
                        > = const { std::cell::RefCell::new(None) };
                    }
                    if let Some(ref bytes) = sd.preview_png_bytes {
                        let cache_key = crate::app::bytes_fingerprint(bytes);
                        let tex_opt = PREVIEW_TEX.with(|cell| {
                            let mut slot = cell.borrow_mut();
                            if slot.as_ref().map(|(k, _)| *k) != Some(cache_key) {
                                *slot = image::load_from_memory(bytes).ok().map(|img| {
                                    let rgba = img.to_rgba8();
                                    let (w, h) = rgba.dimensions();
                                    let color_img = egui::ColorImage::from_rgba_unmultiplied(
                                        [w as usize, h as usize],
                                        &rgba.into_raw(),
                                    );
                                    let handle = ui.ctx().load_texture(
                                        "scratch_dit_preview",
                                        color_img,
                                        egui::TextureOptions::NEAREST,
                                    );
                                    (cache_key, handle)
                                });
                            }
                            slot.as_ref().map(|(_, h)| h.clone())
                        });
                        if let Some(tex) = tex_opt {
                            ui.add_space(6.0);
                            ui.add(
                                egui::Image::new(&tex).fit_to_exact_size(egui::vec2(256.0, 256.0)),
                            );
                        }
                    } else {
                        // Evict cached GPU texture when preview bytes are cleared.
                        PREVIEW_TEX.with(|cell| {
                            *cell.borrow_mut() = None;
                        });
                    }
                },
            );
        });
    });
}
