use super::{drag_num, fill_available_width};
use crate::bridge::{ArenaLaunch, Bridge, BridgeCommand, GenerationLaunch};
use crate::state::{TokenSampleTelemetry, UiState};
use eframe::egui::{self, RichText, TextEdit};
use std::path::PathBuf;

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    attached_image_texture: Option<&egui::TextureHandle>,
) {
    fill_available_width(ui);
    if let Some(path) = crate::file_dialog::take("inference_image_path") {
        let display = path.display().to_string();
        state.inference_image_preview_bytes = std::fs::read(&path).ok();
        state.inference_image_path = display;
    }
    if let Some(path) = crate::file_dialog::take("inference_vision_checkpoint") {
        state.inference_vision_checkpoint = path.display().to_string();
    }

    egui::ScrollArea::vertical()
        .id_salt("inference-main-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let content_w = ui.available_width().max(300.0);
            ui.set_width(content_w);
            ui.set_max_width(content_w);

    crate::ui_kit::surface_header(
        ui,
        "TEXT / VISION GENERATION & KERNEL ARENA",
        "Inference Playground & Custom WGSL Lab",
        "Run single-model generation, side-by-side A/B checkpoint arena, and CubeCL/WGSL kernel benchmarks.",
        crate::ui_kit::CardTone::CyanNode,
        |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !state.inference_running,
                        egui::Button::new("🧹 Free Model Cache"),
                    )
                    .on_hover_text(
                        "Evict cached GGUF, Qwen2, and checkpoint inference weights from RAM/VRAM",
                    )
                    .clicked()
                {
                    bridge.send(BridgeCommand::ClearInferenceCache);
                }
                crate::ui_kit::status_pill(
                    ui,
                    if state.inference_running {
                        "STREAMING TOKENS"
                    } else {
                        "ENGINE IDLE"
                    },
                    if state.inference_running {
                        crate::ui_kit::CardTone::EmeraldSecure
                    } else {
                        crate::ui_kit::CardTone::Neutral
                    },
                );
            });
        },
    );

    // --- ROW 1: Checkpoint Picker, Tokenizer JSON & Backend Toggle ---
    ui.horizontal_wrapped(|ui| {
        ui.label("Checkpoint A");
        ui.add(
            TextEdit::singleline(&mut state.inference_checkpoint)
                .desired_width(240.0)
                .hint_text("checkpoints/step_00100/checkpoint.json"),
        );
        if ui
            .button("Choose…")
            .on_hover_text("Pick a ZGS2 checkpoint.json, tensors.zbin, .safetensors, or .gguf LLM model for inference")
            .clicked()
        {
            crate::file_dialog::pick_file(
                ui.ctx(),
                "inference.checkpoint",
                Some("Choose inference checkpoint, .safetensors, or .gguf LLM"),
                &[],
            );
        }
        if let Some(path) = crate::file_dialog::take("inference.checkpoint") {
            let resolved = if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("zbin"))
            {
                path.with_file_name("checkpoint.json")
            } else {
                path.clone()
            };
            state.inference_checkpoint = resolved.display().to_string();
            // Auto-detect tokenizer.json in checkpoint directory or parents
            if state.inference_tokenizer_path.trim().is_empty() {
                if let Some(dir) = resolved.parent() {
                    for cand in [
                        dir.join("cora_qwen_tokenizer.json"),
                        dir.join("tokenizer.json"),
                        dir.parent()
                            .map(|p| p.join("tokenizer.json"))
                            .unwrap_or_default(),
                    ] {
                        if cand.is_file() {
                            state.inference_tokenizer_path = cand.display().to_string();
                            break;
                        }
                    }
                }
            }
        }
        if ui
            .button("🟣 Load Cora Qwen 3B")
            .on_hover_text("Load models/cora_qwen.safetensors (Qwen2.5-3B + Cora Unified LoRA on Apple Metal FP16)")
            .clicked()
        {
            state.inference_checkpoint = "models/cora_qwen.safetensors".into();
            state.inference_tokenizer_path = "models/cora_qwen_tokenizer.json".into();
        }
        if ui
            .button("⚡ Load Cora 13M DPO")
            .on_hover_text("Load models/cora_dpo_13m_modern.safetensors (NanoLLM Cora 13M DPO)")
            .clicked()
        {
            state.inference_checkpoint = "models/cora_dpo_13m_modern.safetensors".into();
            state.inference_tokenizer_path.clear();
        }

        ui.add_space(8.0);
        ui.label("Tokenizer JSON");
        ui.add(
            TextEdit::singleline(&mut state.inference_tokenizer_path)
                .desired_width(180.0)
                .hint_text("optional tokenizer.json / auto"),
        );
        if ui
            .button("Browse…")
            .on_hover_text("Pick a tokenizer.json or vocab file (optional; auto-detected if omitted)")
            .clicked()
        {
            crate::file_dialog::pick_file(
                ui.ctx(),
                "inference.tokenizer",
                Some("Choose tokenizer.json"),
                &[],
            );
        }
        if let Some(path) = crate::file_dialog::take("inference.tokenizer") {
            state.inference_tokenizer_path = path.display().to_string();
        }
        crate::views::tokenizers::draw_labeled_tokenizer_picker(
            ui,
            state,
            "inference_labeled_tokenizer_picker",
            crate::views::tokenizers::TokenizerPickerTarget::Inference,
        );

        ui.separator();
        ui.label(RichText::new("Kernel Backend:").strong());
        egui::ComboBox::from_id_salt("inference-kernel-backend")
            .selected_text(match state.inference_kernel_backend.as_str() {
                "cpu" => "🖥 CPU Reference (KV-Cache)",
                "remote" => "📱 Remote Worker Node (Pixel 10 Pro / gRPC)",
                _ => "⚡ Zigma Custom WGSL (Unified GPU)",
            })
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(
                        &mut state.inference_kernel_backend,
                        "custom".into(),
                        "⚡ Zigma Custom WGSL (Unified GPU)",
                    )
                    .clicked()
                {
                    state.inference_custom = true;
                }
                if ui
                    .selectable_value(
                        &mut state.inference_kernel_backend,
                        "cpu".into(),
                        "🖥 CPU Reference (KV-Cache)",
                    )
                    .clicked()
                {
                    state.inference_custom = false;
                }
                if ui
                    .selectable_value(
                        &mut state.inference_kernel_backend,
                        "remote".into(),
                        "📱 Remote Worker Node (Pixel 10 Pro / gRPC)",
                    )
                    .clicked()
                {
                    state.inference_custom = false;
                }
            })
            .response
            .on_hover_text("Run unified custom Naga-validated WGSL IR kernels on GPU, CPU reference KV-cache, or offload to a remote gRPC worker (e.g. Pixel 10 Pro over USB)");

        if state.inference_kernel_backend == "remote" {
            ui.label("Endpoint:");
            ui.add(
                TextEdit::singleline(&mut state.inference_worker_endpoint)
                    .desired_width(190.0)
                    .hint_text("http://127.0.0.1:50052"),
            );
            let mut picked_ep: Option<String> = None;
            egui::ComboBox::from_id_salt("inference-remote-node-picker")
                .selected_text("Nodes…")
                .width(120.0)
                .show_ui(ui, |ui| {
                    for node in &state.cluster_nodes {
                        let label = format!("{} ({})", node.label, node.endpoint);
                        if ui
                            .selectable_label(
                                state.inference_worker_endpoint.trim() == node.endpoint.trim(),
                                label,
                            )
                            .clicked()
                        {
                            picked_ep = Some(node.endpoint.clone());
                        }
                    }
                });
            if let Some(ep) = picked_ep {
                state.inference_worker_endpoint = ep;
            }
        }

        let cb = ui.checkbox(
            &mut state.inference_compare_kernels,
            "Verify with CPU reference GEMM",
        );
        cb.on_hover_text(
            "Runs both GPU WGSL kernels and single-threaded CPU reference GEMM to compare numerical accuracy.\n\
            WARNING: High CPU verification overhead (~500+ ms/tok). Keep UNCHECKED for native GPU speed.",
        );
        if state.inference_compare_kernels {
            ui.colored_label(
                egui::Color32::from_rgb(240, 160, 60),
                "⚠ CPU verification (slow)",
            );
        }
    });

    ui.add_space(4.0);

    // --- ROW 2: Compact Wrapping Sampling Hyperparameters (2 balanced rows so controls never clip) ---
    ui.horizontal_wrapped(|ui| {
        ui.label("New tokens");
        drag_num(ui, &mut state.inference_tokens, 1..=4096, 1.0, None, None);

        ui.separator();
        ui.label("Seed");
        drag_num(ui, &mut state.inference_seed, 0..=u64::MAX, 1.0, None, None);

        ui.separator();
        ui.label("GEMM tile");
        egui::ComboBox::from_id_salt("inference-kernel-tile")
            .selected_text(format!(
                "{}x{}",
                state.inference_kernel_tile, state.inference_kernel_tile
            ))
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.inference_kernel_tile,
                    "16".into(),
                    "16 x 16 (Default)",
                );
                ui.selectable_value(&mut state.inference_kernel_tile, "32".into(), "32 x 32");
            });

        ui.separator();
        ui.label("Temperature");
        drag_num(
            ui,
            &mut state.inference_temperature,
            0.0..=2.5,
            0.02,
            Some(2),
            None,
        );
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Top-k");
        drag_num(ui, &mut state.inference_top_k, 0..=1000, 1.0, None, None);

        ui.separator();
        ui.label("Rep penalty");
        drag_num(
            ui,
            &mut state.inference_repeat_penalty,
            1.0..=2.0,
            0.02,
            Some(2),
            None,
        );

        ui.separator();
        ui.label("Top-p");
        drag_num(
            ui,
            &mut state.inference_top_p,
            0.01..=1.0,
            0.01,
            Some(2),
            None,
        );

        ui.separator();
        ui.checkbox(&mut state.inference_stop_on_double_newline, "Stop on")
            .on_hover_text(
                "Halt streaming generation immediately once the stop sequence is emitted",
            );
        ui.add(
            TextEdit::singleline(&mut state.inference_stop_sequence)
                .desired_width(68.0)
                .hint_text(r"\n\n"),
        )
        .on_hover_text(
            r"Custom stop sequence (supports \n, \r, \t escapes; default \n\n for captions)",
        );
    });

    ui.add_space(6.0);

    let tokens = state.inference_tokens.parse().unwrap_or(50);
    let temperature = state
        .inference_temperature
        .parse()
        .ok()
        .filter(|value: &f32| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.8);
    let top_k = state.inference_top_k.parse().unwrap_or(40);
    let top_p = state
        .inference_top_p
        .parse()
        .ok()
        .filter(|value: &f32| value.is_finite() && *value > 0.0 && *value <= 1.0)
        .unwrap_or(0.95);
    let repeat_penalty = state
        .inference_repeat_penalty
        .parse()
        .ok()
        .filter(|value: &f32| value.is_finite())
        .unwrap_or(1.12)
        .clamp(1.0, 2.0);
    let seed = state.inference_seed.parse().unwrap_or(42);

    // --- MULTIMODAL VQA / IMAGE ATTACHMENT ---
    egui::Frame::group(ui.style())
        .inner_margin(8.0)
        .show(ui, |ui| {
            let vision_w = ui.available_width().max(280.0);
            ui.set_width(vision_w);
            ui.set_max_width(vision_w);
            if vision_w >= 960.0 {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Vision Attachment (VLM / VQA)").strong());
                    if ui.button("🖼 Attach Image…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "inference_image_path",
                            Some("Select Image for Multimodal VLM Inference"),
                            &[("Images", &["png", "jpg", "jpeg", "webp"])],
                        );
                    }
                    ui.add(
                        TextEdit::singleline(&mut state.inference_image_path)
                            .desired_width(210.0)
                            .hint_text("optional image.png/jpg for VLM"),
                    );
                    if !state.inference_image_path.trim().is_empty()
                        && ui.button("× Clear").clicked()
                    {
                        state.inference_image_path.clear();
                        state.inference_image_preview_bytes = None;
                    }
                    ui.separator();
                    ui.label("Vision Ckpt Dir");
                    ui.add(
                        TextEdit::singleline(&mut state.inference_vision_checkpoint)
                            .desired_width(185.0)
                            .hint_text("defaults to checkpoint parent dir"),
                    );
                    if ui.button("📂").clicked() {
                        crate::file_dialog::pick_folder(
                            ui.ctx(),
                            "inference_vision_checkpoint",
                            Some("Select Vision Checkpoint Directory"),
                        );
                    }
                });
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Vision Attachment (VLM / VQA)").strong());
                    if ui.button("🖼 Attach Image…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "inference_image_path",
                            Some("Select Image for Multimodal VLM Inference"),
                            &[("Images", &["png", "jpg", "jpeg", "webp"])],
                        );
                    }
                    ui.add(
                        TextEdit::singleline(&mut state.inference_image_path)
                            .desired_width((vision_w - 360.0).clamp(160.0, 260.0))
                            .hint_text("optional image.png/jpg for VLM"),
                    );
                    if !state.inference_image_path.trim().is_empty()
                        && ui.button("× Clear").clicked()
                    {
                        state.inference_image_path.clear();
                        state.inference_image_preview_bytes = None;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Vision Ckpt Dir");
                    ui.add(
                        TextEdit::singleline(&mut state.inference_vision_checkpoint)
                            .desired_width((vision_w - 170.0).clamp(150.0, 280.0))
                            .hint_text("defaults to checkpoint parent dir"),
                    );
                    if ui.button("📂").clicked() {
                        crate::file_dialog::pick_folder(
                            ui.ctx(),
                            "inference_vision_checkpoint",
                            Some("Select Vision Checkpoint Directory"),
                        );
                    }
                });
            }
            if let Some(tex) = attached_image_texture {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let size = tex.size_vec2();
                    let scale = (96.0 / size.x.max(1.0))
                        .min(96.0 / size.y.max(1.0))
                        .min(1.0);
                    ui.image((tex.id(), size * scale));
                    ui.label(
                        RichText::new(format!(
                            "Attached: {} ({:.0}×{:.0})",
                            state.inference_image_path.trim(),
                            size.x,
                            size.y
                        ))
                        .small()
                        .color(egui::Color32::from_gray(200)),
                    );
                });
            }
        });
    ui.add_space(4.0);

    // --- ROW 3: Full-Width Prompt Input & Generate Button ---
    ui.label(RichText::new("Prompt").strong());
    ui.add(
        TextEdit::multiline(&mut state.inference_prompt)
            .desired_width(f32::INFINITY)
            .desired_rows(3)
            .hint_text("Enter prompt for streaming token generation…"),
    );

    ui.add_space(4.0);
    let (ttft_ms, tpot_ms, tok_s) = parse_generation_metrics(&state.inference_output);
    let max_diff_txt = state
        .arena_report
        .as_ref()
        .map(|rep| format!("{:.3e}", rep.logit_max_abs_diff))
        .unwrap_or_else(|| "n/a".into());
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(!state.inference_running, egui::Button::new("▶ Generate"))
            .clicked()
        {
            if state.inference_checkpoint.trim().is_empty() {
                state.last_error = Some("select a checkpoint first".into());
            } else {
                state.inference_output.clear();
                state.inference_token_heatmap.clear();
                state.inference_running = true;
                let image_path = (!state.inference_image_path.trim().is_empty())
                    .then(|| PathBuf::from(state.inference_image_path.trim()));
                let vision_checkpoint = (!state.inference_vision_checkpoint.trim().is_empty())
                    .then(|| PathBuf::from(state.inference_vision_checkpoint.trim()));
                if let Some(ref img_p) = image_path {
                    if state.inference_image_preview_bytes.is_none() {
                        state.inference_image_preview_bytes = std::fs::read(img_p).ok();
                    }
                }
                let stop_sequence = if state.inference_stop_on_double_newline {
                    let raw = if state.inference_stop_sequence.is_empty() {
                        r"\n\n"
                    } else {
                        state.inference_stop_sequence.as_str()
                    };
                    Some(
                        raw.replace(r"\n", "\n")
                            .replace(r"\r", "\r")
                            .replace(r"\t", "\t"),
                    )
                } else {
                    None
                };
                bridge.send(BridgeCommand::Generate(GenerationLaunch {
                    checkpoint: PathBuf::from(state.inference_checkpoint.trim()),
                    tokenizer_path: if !state.inference_tokenizer_path.trim().is_empty() {
                        Some(PathBuf::from(state.inference_tokenizer_path.trim()))
                    } else if !state.training.tokenizer_path.trim().is_empty() {
                        Some(PathBuf::from(state.training.tokenizer_path.trim()))
                    } else {
                        None
                    },
                    image_path,
                    vision_checkpoint,
                    prompt: state.inference_prompt.clone(),
                    tokens,
                    custom: state.inference_kernel_backend != "cpu",
                    compare_kernels: state.inference_compare_kernels,
                    kernel_tile: state.inference_kernel_tile.parse().unwrap_or(16),
                    temperature,
                    top_k,
                    top_p,
                    repeat_penalty,
                    seed,
                    stop_sequence,
                    worker_endpoint: (state.inference_kernel_backend == "remote")
                        .then(|| state.inference_worker_endpoint.trim().to_string())
                        .filter(|s| !s.is_empty()),
                }));
            }
        }
        if ui.button("Clear output").clicked() {
            state.inference_output.clear();
            state.inference_token_heatmap.clear();
        }
        if state.inference_running {
            ui.spinner();
            ui.label("Running inference…");
        }
        ui.separator();
        ui.label(
            RichText::new(format!(
                "TTFT: {ttft_ms:.1} ms · TPOT: {tpot_ms:.2} ms/tok · Throughput: {tok_s:.1} tok/s · Arena logit max-diff: {max_diff_txt}"
            ))
            .small()
            .weak(),
        );
    });

    ui.add_space(4.0);

    // --- ROW 4: Collapsible A/B Arena & Kernel Parity Harness ---
    egui::CollapsingHeader::new("A/B Checkpoint & WGSL Kernel Arena")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Arena mode");
                egui::ComboBox::from_id_salt("arena-mode")
                    .selected_text(if state.arena_mode == "checkpoint_a_vs_b" {
                        "Checkpoint A vs Checkpoint B"
                    } else {
                        "WGSL GEMM Tile 16x16 vs 32x32"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.arena_mode,
                            "tile_16_vs_32".into(),
                            "WGSL GEMM Tile 16x16 vs 32x32",
                        );
                        ui.selectable_value(
                            &mut state.arena_mode,
                            "checkpoint_a_vs_b".into(),
                            "Checkpoint A vs Checkpoint B",
                        );
                    });
            });
            if state.arena_mode == "checkpoint_a_vs_b" {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Checkpoint B");
                    ui.add(
                        TextEdit::singleline(&mut state.arena_checkpoint_b)
                            .desired_width(280.0)
                            .hint_text("optional second checkpoint for side-by-side arena"),
                    );
                    if ui.button("Choose B…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "inference.arena_b",
                            Some("Choose Checkpoint B"),
                            &[],
                        );
                    }
                    if let Some(path) = crate::file_dialog::take("inference.arena_b") {
                        state.arena_checkpoint_b = path.display().to_string();
                    }
                });
            }
            if ui
                .add_enabled(
                    !state.inference_running,
                    egui::Button::new("⚔ Run A/B Arena"),
                )
                .clicked()
            {
                if state.inference_checkpoint.trim().is_empty() {
                    state.last_error = Some("select Checkpoint A first".into());
                } else {
                    state.inference_running = true;
                    bridge.send(BridgeCommand::RunArenaComparison(ArenaLaunch {
                        mode: state.arena_mode.clone(),
                        checkpoint_a: PathBuf::from(state.inference_checkpoint.trim()),
                        checkpoint_b: (!state.arena_checkpoint_b.trim().is_empty())
                            .then(|| PathBuf::from(state.arena_checkpoint_b.trim())),
                        tokenizer_path: if !state.inference_tokenizer_path.trim().is_empty() {
                            Some(PathBuf::from(state.inference_tokenizer_path.trim()))
                        } else if !state.training.tokenizer_path.trim().is_empty() {
                            Some(PathBuf::from(state.training.tokenizer_path.trim()))
                        } else {
                            None
                        },
                        prompt: state.inference_prompt.clone(),
                        tokens,
                        temperature,
                        top_k,
                        top_p,
                        repeat_penalty,
                        seed,
                    }));
                }
            }
            if let Some(ref arena) = state.arena_report {
                egui::Grid::new("arena-metrics-grid")
                    .striped(true)
                    .num_columns(3)
                    .show(ui, |ui| {
                        ui.strong("Metric");
                        ui.strong(&arena.label_a);
                        ui.strong(&arena.label_b);
                        ui.end_row();

                        ui.label("TTFT (ms)");
                        ui.label(format!("{:.2} ms", arena.ttft_ms_a));
                        ui.label(format!("{:.2} ms", arena.ttft_ms_b));
                        ui.end_row();

                        ui.label("TPOT (ms/tok)");
                        ui.label(format!("{:.2} ms", arena.tpot_ms_a));
                        ui.label(format!("{:.2} ms", arena.tpot_ms_b));
                        ui.end_row();

                        ui.label("Throughput (tok/s)");
                        ui.label(format!("{:.1} tok/s", arena.tok_per_sec_a));
                        ui.label(format!("{:.1} tok/s", arena.tok_per_sec_b));
                        ui.end_row();
                    });
                ui.label(format!(
                    "Prefill logit max-abs-diff: {:.3e} | Exact token match: {:.1}%",
                    arena.logit_max_abs_diff, arena.exact_token_match_pct
                ));
                ui.columns(2, |columns| {
                    columns[0].strong(&arena.label_a);
                    columns[0].add(egui::Label::new(RichText::new(&arena.output_a).monospace()).wrap());
                    if !arena.tokens_a.is_empty() {
                        render_token_heatmap(&mut columns[0], &arena.tokens_a);
                    }
                    columns[1].strong(&arena.label_b);
                    columns[1].add(egui::Label::new(RichText::new(&arena.output_b).monospace()).wrap());
                    if !arena.tokens_b.is_empty() {
                        render_token_heatmap(&mut columns[1], &arena.tokens_b);
                    }
                });
            }
        });

    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.strong("Kernel parity & correctness harness:");
        ui.label("CubeCL/WGSL FMA, tiled GEMM, causal attention & reduction checks.");
        if ui
            .add_enabled(
                !state.probe_in_flight,
                egui::Button::new(if state.probe_in_flight {
                    "⏳ Running WGSL parity probe…"
                } else {
                    "⚡ Run WGSL parity probe"
                }),
            )
            .clicked()
        {
            state.probe_in_flight = true;
            bridge.send(BridgeCommand::RunKernelProbe);
        }
        if state.probe_in_flight {
            ui.spinner();
            ui.label(RichText::new("Probing WGSL kernels…").small().weak());
        }
        ui.checkbox(
            &mut state.inference_show_shader_viewer,
            "👁 View Generated WGSL Shaders",
        );
    });

    if state.inference_show_shader_viewer {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let shader_code = cached_shader_source(&state.inference_selected_shader);

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Shader Kernel:").strong());
                egui::ComboBox::from_id_salt("inference-shader-select")
                    .selected_text(match state.inference_selected_shader.as_str() {
                        "gemv_transposed" => "gemv_transposed_64 (Coalesced M=1 Decode)",
                        "gemv_decode_64" => "gemv_decode_64 (Row-Major M=1 Decode)",
                        "gemm_tiled_16" => "gemm_tiled_16x16 (Transposed Shared Tile)",
                        "gemm_tiled_32" => "gemm_tiled_32x32 (Transposed Shared Tile)",
                        "rmsnorm" => "rmsnorm_64 (Parallel Tree Reduction)",
                        "flash_attention_multihead" => "flash_attention_multihead (Online Softmax)",
                        "rope_kv_append" => "rope_kv_append (Fused RoPE + GPU KV)",
                        "swiglu" => "swiglu_inplace (SiLU * Up)",
                        "embed_lookup" => "embed_lookup (Token Gather)",
                        "reduction" => "reduction_tree (Parallel Tree Sum)",
                        _ => "fma_scalar (Elementwise FMA)",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemv_transposed".into(),
                            "gemv_transposed_64 (Coalesced M=1 Decode)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemv_decode_64".into(),
                            "gemv_decode_64 (Row-Major M=1 Decode)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemm_tiled_16".into(),
                            "gemm_tiled_16x16 (Transposed Shared Tile)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemm_tiled_32".into(),
                            "gemm_tiled_32x32 (Transposed Shared Tile)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "rmsnorm".into(),
                            "rmsnorm_64 (Parallel Tree Reduction)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "flash_attention_multihead".into(),
                            "flash_attention_multihead (Online Softmax)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "rope_kv_append".into(),
                            "rope_kv_append (Fused RoPE + GPU KV)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "swiglu".into(),
                            "swiglu_inplace (SiLU * Up)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "embed_lookup".into(),
                            "embed_lookup (Token Gather)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "reduction".into(),
                            "reduction_tree (Parallel Tree Sum)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "fma".into(),
                            "fma_scalar (Elementwise FMA)",
                        );
                    });

                if ui.small_button("📋 Copy WGSL").clicked() {
                    ui.ctx().copy_text(shader_code.clone());
                }
            });

            egui::ScrollArea::both()
                .id_salt("wgsl-shader-viewer-scroll")
                .auto_shrink([false, false])
                .max_height(200.0)
                .show(ui, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    ui.monospace(&shader_code);
                });
        });
    }
    if state.inference_kernel_report != "No kernel parity run yet" {
        egui::ScrollArea::vertical()
            .id_salt("kernel-report-scroll")
            .auto_shrink([false, false])
            .max_height(130.0)
            .show(ui, |ui| {
                let rep_w = ui.available_width().max(260.0);
                ui.set_width(rep_w);
                ui.set_max_width(rep_w);
                ui.add(
                    egui::Label::new(RichText::new(&state.inference_kernel_report).monospace())
                        .wrap(),
                );
            });
    } else {
        ui.small(&state.inference_kernel_report);
    }

    if !state.inference_token_heatmap.is_empty() {
        ui.separator();
        ui.heading("Token probability & entropy heatmap (hover token for top-5 candidates)");
        render_token_heatmap(ui, &state.inference_token_heatmap);
    }

    ui.separator();

    // --- ROW 5: Framed Streaming Output Terminal ---
    ui.horizontal(|ui| {
        ui.label(RichText::new("Generation output").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("📋 Copy").clicked() {
                ui.ctx().copy_text(state.inference_output.clone());
            }
        });
    });

    egui::Frame::canvas(ui.style()).show(ui, |ui| {
        let out_w = ui.available_width().max(260.0);
        egui::ScrollArea::vertical()
            .id_salt("generation-output-scroll")
            .auto_shrink([false, false])
            .max_height((ui.available_height() - 28.0).clamp(180.0, 360.0))
            .show(ui, |ui| {
                ui.set_width(out_w);
                ui.set_max_width(out_w);
                if state.inference_output.trim().is_empty() {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "Streaming tokens will appear here once generation starts…",
                            )
                            .italics()
                            .weak(),
                        )
                        .wrap(),
                    );
                } else {
                    ui.add(
                        egui::Label::new(RichText::new(&state.inference_output).monospace()).wrap(),
                    );
                }
            });
    });
        });
}

fn parse_generation_metrics(output: &str) -> (f64, f64, f64) {
    let Some(line) = output
        .lines()
        .rev()
        .find(|l| l.contains("[TTFT ") || l.contains("| TTFT "))
    else {
        return (0.0, 0.0, 0.0);
    };
    let extract = |marker: &str| -> f64 {
        line.split(marker)
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|num| {
                num.trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.')
                    .parse::<f64>()
                    .ok()
            })
            .unwrap_or(0.0)
    };
    (extract("[TTFT "), extract("| TPOT "), extract("ms/tok | "))
}

fn render_token_heatmap(ui: &mut egui::Ui, tokens: &[TokenSampleTelemetry]) {
    let max_w = ui.available_width().max(240.0);
    ui.set_max_width(max_w);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        for tok in tokens {
            let bg = confidence_color(tok.probability);
            let display_text = tok
                .text
                .replace(['\n', '\r'], "↵")
                .replace('\t', "⇥")
                .replace(' ', "·");
            let display_text = if display_text.is_empty() {
                format!("<{}>", tok.token_id)
            } else {
                display_text
            };
            let label = RichText::new(display_text)
                .monospace()
                .background_color(bg)
                .color(egui::Color32::BLACK);
            let resp = ui.label(label);
            resp.on_hover_ui(|ui| {
                ui.strong(format!("Token #{} ({:?})", tok.token_id, tok.text));
                ui.label(format!("Sampled prob: {:.2}%", tok.probability * 100.0));
                ui.label(format!("Entropy: {:.3} nats", tok.entropy));
                ui.separator();
                ui.small("Top candidates:");
                for (cand, prob) in &tok.top_candidates {
                    ui.monospace(format!("{:?} -> {:.2}%", cand, prob * 100.0));
                }
            });
        }
    });
}

fn confidence_color(prob: f32) -> egui::Color32 {
    if prob >= 0.7 {
        egui::Color32::from_rgb(130, 225, 150)
    } else if prob >= 0.3 {
        egui::Color32::from_rgb(245, 205, 110)
    } else {
        egui::Color32::from_rgb(245, 130, 120)
    }
}

fn cached_shader_source(selection: &str) -> String {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use zigma_core::compute::cubecl::{portable_kernels, wgsl, KernelKey};

    static SHADER_CACHE: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    let cache = SHADER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(src) = guard.get(selection) {
            return src.clone();
        }
    }

    let key = match selection {
        "gemv_transposed" => KernelKey::GemvTransposed,
        "gemv_decode_64" => KernelKey::GemvRowMajor,
        "gemm_tiled_16" => KernelKey::GemmTiledTransposed(16),
        "gemm_tiled_32" => KernelKey::GemmTiledTransposed(32),
        "rmsnorm" => KernelKey::RmsNorm,
        "flash_attention_multihead" => KernelKey::FlashAttentionMultiHead(64),
        "rope_kv_append" => KernelKey::RopeKvAppend,
        "swiglu" => KernelKey::SwiGlu,
        "embed_lookup" => KernelKey::EmbedLookup,
        "reduction" => KernelKey::Reduction,
        _ => KernelKey::Fma,
    };
    let rendered = wgsl::compile(&portable_kernels::build_ir_for_key(key))
        .map(|compiled| compiled.source().to_string())
        .unwrap_or_else(|e| format!("Compilation error: {e}"));

    if let Ok(mut guard) = cache.lock() {
        guard.insert(selection.to_string(), rendered.clone());
    }
    rendered
}
