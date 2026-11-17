use super::drag_num;
use crate::bridge::{ArenaLaunch, Bridge, BridgeCommand, GenerationLaunch};
use crate::state::{TokenSampleTelemetry, UiState};
use eframe::egui::{self, RichText, TextEdit};
use std::path::PathBuf;

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    ui.heading("Inference playground & WGSL kernel lab");
    ui.add_space(4.0);

    // --- ROW 1: Checkpoint Picker, Tokenizer JSON & Backend Toggle ---
    ui.horizontal_wrapped(|ui| {
        ui.label("Checkpoint A");
        ui.add(
            TextEdit::singleline(&mut state.inference_checkpoint)
                .desired_width(280.0)
                .hint_text("checkpoints/step_00100/checkpoint.json"),
        );
        if ui.button("Choose…").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Choose inference checkpoint")
                .pick_file()
            {
                let path_str = path.display().to_string();
                state.inference_checkpoint = path_str;
                // Auto-detect tokenizer.json in checkpoint directory or parents
                if state.inference_tokenizer_path.trim().is_empty() {
                    if let Some(dir) = path.parent() {
                        let c1 = dir.join("tokenizer.json");
                        let c2 = dir.parent().map(|p| p.join("tokenizer.json"));
                        let c3 = dir
                            .parent()
                            .and_then(|p| p.parent())
                            .map(|p| p.join("tokenizer.json"));
                        if c1.is_file() {
                            state.inference_tokenizer_path = c1.display().to_string();
                        } else if let Some(c) = c2.filter(|p| p.is_file()) {
                            state.inference_tokenizer_path = c.display().to_string();
                        } else if let Some(c) = c3.filter(|p| p.is_file()) {
                            state.inference_tokenizer_path = c.display().to_string();
                        }
                    }
                }
            }
        }

        ui.add_space(8.0);
        ui.label("Tokenizer JSON");
        ui.add(
            TextEdit::singleline(&mut state.inference_tokenizer_path)
                .desired_width(200.0)
                .hint_text("optional tokenizer.json / auto"),
        );
        if ui.button("Browse…").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Choose tokenizer.json")
                .pick_file()
            {
                state.inference_tokenizer_path = path.display().to_string();
            }
        }

        ui.separator();
        ui.label(RichText::new("Kernel Backend:").strong());
        egui::ComboBox::from_id_salt("inference-kernel-backend")
            .selected_text(match state.inference_kernel_backend.as_str() {
                "standard" => "⚙ Burn WGPU Standard",
                _ => "⚡ Custom WGSL (Tiled + M=1 GEMV)",
            })
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(
                        &mut state.inference_kernel_backend,
                        "custom".into(),
                        "⚡ Custom WGSL (Tiled + M=1 GEMV Decode)",
                    )
                    .clicked()
                {
                    state.inference_custom = true;
                }
                if ui
                    .selectable_value(
                        &mut state.inference_kernel_backend,
                        "standard".into(),
                        "⚙ Burn WGPU Standard",
                    )
                    .clicked()
                {
                    state.inference_custom = false;
                }
            });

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

    // --- ROW 2: Compact Horizontal Sampling Hyperparameters ---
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
                ui.selectable_value(&mut state.inference_kernel_tile, "16".into(), "16 x 16 (Default)");
                ui.selectable_value(&mut state.inference_kernel_tile, "32".into(), "32 x 32");
            });

        ui.separator();
        ui.label("Attention tile");
        egui::ComboBox::from_id_salt("inference-attention-tile")
            .selected_text(format!(
                "{}x{}",
                state.inference_attention_tile, state.inference_attention_tile
            ))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.inference_attention_tile, "16".into(), "16 x 16");
                ui.selectable_value(&mut state.inference_attention_tile, "32".into(), "32 x 32");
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

        ui.separator();
        ui.label("Top-k");
        drag_num(ui, &mut state.inference_top_k, 0..=1000, 1.0, None, None);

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
    let seed = state.inference_seed.parse().unwrap_or(42);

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
                bridge.send(BridgeCommand::Generate(GenerationLaunch {
                    checkpoint: PathBuf::from(state.inference_checkpoint.trim()),
                    tokenizer_path: if !state.inference_tokenizer_path.trim().is_empty() {
                        Some(PathBuf::from(state.inference_tokenizer_path.trim()))
                    } else if !state.training.tokenizer_path.trim().is_empty() {
                        Some(PathBuf::from(state.training.tokenizer_path.trim()))
                    } else {
                        None
                    },
                    prompt: state.inference_prompt.clone(),
                    tokens,
                    custom: state.inference_kernel_backend == "custom" || state.inference_custom,
                    compare_kernels: state.inference_compare_kernels,
                    kernel_tile: state.inference_kernel_tile.parse().unwrap_or(16),
                    attention_tile: state
                        .inference_attention_tile
                        .parse()
                        .ok()
                        .filter(|tile| matches!(tile, 16 | 32))
                        .unwrap_or(16),
                    temperature,
                    top_k,
                    top_p,
                    seed,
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
                        "WGSL Tile 16x16 vs 32x32 / Custom Kernel"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.arena_mode,
                            "tile_16_vs_32".into(),
                            "WGSL Tile 16x16 vs 32x32 / Custom Kernel",
                        );
                        ui.selectable_value(
                            &mut state.arena_mode,
                            "checkpoint_a_vs_b".into(),
                            "Checkpoint A vs Checkpoint B",
                        );
                    });
            });
            if state.arena_mode == "checkpoint_a_vs_b" {
                ui.horizontal(|ui| {
                    ui.label("Checkpoint B");
                    ui.add(
                        TextEdit::singleline(&mut state.arena_checkpoint_b)
                            .desired_width(360.0)
                            .hint_text("optional second checkpoint for side-by-side arena"),
                    );
                    if ui.button("Choose B…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_title("Choose Checkpoint B")
                            .pick_file()
                        {
                            state.arena_checkpoint_b = path.display().to_string();
                        }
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
                    columns[0].monospace(&arena.output_a);
                    if !arena.tokens_a.is_empty() {
                        render_token_heatmap(&mut columns[0], &arena.tokens_a);
                    }
                    columns[1].strong(&arena.label_b);
                    columns[1].monospace(&arena.output_b);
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
        if ui.button("⚡ Run WGSL parity probe").clicked() {
            state.probe_in_flight = true;
            bridge.send(BridgeCommand::RunKernelProbe);
        }
        ui.checkbox(
            &mut state.inference_show_shader_viewer,
            "👁 View Generated WGSL Shaders",
        );
    });

    if state.inference_show_shader_viewer {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let shader_code = match state.inference_selected_shader.as_str() {
                "gemv_decode_64" => {
                    let ir = zigma_core::compute::cubecl::portable_kernels::gemv_ir();
                    zigma_core::compute::cubecl::wgsl::compile(&ir)
                        .map(|c| c.source().to_string())
                        .unwrap_or_else(|e| format!("Compilation error: {e}"))
                }
                "gemm_tiled_16" => {
                    let (src, _) = zigma_core::compute::cubecl::portable_kernels::build_tiled_gemm_wgsl(16);
                    src
                }
                "gemm_tiled_32" => {
                    let (src, _) = zigma_core::compute::cubecl::portable_kernels::build_tiled_gemm_wgsl(32);
                    src
                }
                "reduction" => {
                    let ir = zigma_core::compute::cubecl::portable_kernels::reduction_ir();
                    zigma_core::compute::cubecl::wgsl::compile(&ir)
                        .map(|c| c.source().to_string())
                        .unwrap_or_else(|e| format!("Compilation error: {e}"))
                }
                _ => {
                    let ir = zigma_core::compute::cubecl::portable_kernels::fma_ir();
                    zigma_core::compute::cubecl::wgsl::compile(&ir)
                        .map(|c| c.source().to_string())
                        .unwrap_or_else(|e| format!("Compilation error: {e}"))
                }
            };

            ui.horizontal(|ui| {
                ui.label(RichText::new("Shader Kernel:").strong());
                egui::ComboBox::from_id_salt("inference-shader-select")
                    .selected_text(match state.inference_selected_shader.as_str() {
                        "gemv_decode_64" => "gemv_decode_64 (M=1 Autoregressive Decode)",
                        "gemm_tiled_16" => "gemm_tiled_16x16 (Shared Memory Tiled)",
                        "gemm_tiled_32" => "gemm_tiled_32x32 (Shared Memory Tiled)",
                        "reduction" => "reduction_tree (Parallel Tree Sum)",
                        _ => "fma_scalar (Elementwise FMA)",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemv_decode_64".into(),
                            "gemv_decode_64 (M=1 Autoregressive Decode)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemm_tiled_16".into(),
                            "gemm_tiled_16x16 (Shared Memory Tiled)",
                        );
                        ui.selectable_value(
                            &mut state.inference_selected_shader,
                            "gemm_tiled_32".into(),
                            "gemm_tiled_32x32 (Shared Memory Tiled)",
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

            egui::ScrollArea::vertical()
                .id_salt("wgsl-shader-viewer-scroll")
                .max_height(200.0)
                .show(ui, |ui| {
                    ui.monospace(&shader_code);
                });
        });
    }
    if state.inference_kernel_report != "No kernel parity run yet" {
        egui::ScrollArea::vertical()
            .id_salt("kernel-report-scroll")
            .max_height(120.0)
            .show(ui, |ui| {
                ui.monospace(&state.inference_kernel_report);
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
        egui::ScrollArea::vertical()
            .id_salt("generation-output-scroll")
            .auto_shrink([false, false])
            .max_height((ui.available_height() - 28.0).max(160.0))
            .show(ui, |ui| {
                if state.inference_output.trim().is_empty() {
                    ui.label(
                        RichText::new("Streaming tokens will appear here once generation starts…")
                            .italics()
                            .weak(),
                    );
                } else {
                    ui.label(RichText::new(&state.inference_output).monospace());
                }
            });
    });
}

fn parse_generation_metrics(output: &str) -> (f64, f64, f64) {
    let Some(line) = output.lines().rev().find(|l| l.contains("[TTFT ")) else {
        return (0.0, 0.0, 0.0);
    };
    let extract = |marker: &str| -> f64 {
        line.split(marker)
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|num| num.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    (extract("[TTFT "), extract("| TPOT "), extract("ms/tok | "))
}

fn render_token_heatmap(ui: &mut egui::Ui, tokens: &[TokenSampleTelemetry]) {
    ui.horizontal_wrapped(|ui| {
        for tok in tokens {
            let bg = confidence_color(tok.probability);
            let display_text = tok
                .text
                .replace(['\n', '\r'], "↵")
                .replace('\t', "⇥")
                .replace(' ', "␣");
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
