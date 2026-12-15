use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::state::{UiState, View};
use eframe::egui::{self, Color32, RichText, TextEdit};
use std::path::PathBuf;
use zigma_core::training::dataset::{DatasetFormat, DatasetMetadata};
use zigma_core::training::TokenizerKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatasetTab {
    Overview,
    Tokenize,
    Split,
    ExtractJsonl,
    Validate,
}

fn ensure_default_paths(state: &mut UiState, d: &DatasetMetadata, force: bool) {
    let parent = d.path.parent().unwrap_or(&d.path);
    let stem = d
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset");

    let clean_stem = stem
        .trim_end_matches("_train")
        .trim_end_matches("_clean")
        .trim_end_matches("_val");
    let base_stem = if clean_stem.is_empty() {
        stem
    } else {
        clean_stem
    };

    if force || state.dataset_bin_output_path.trim().is_empty() {
        let bin_name = if stem == "train_clean" || stem == "train" {
            "train.bin".to_string()
        } else if stem == "val_clean" || stem == "val" || stem == "validation" {
            "val.bin".to_string()
        } else {
            format!("{base_stem}.bin")
        };
        state.dataset_bin_output_path = parent.join(bin_name).display().to_string();
    }
    if force || state.dataset_split_train_path.trim().is_empty() {
        state.dataset_split_train_path = parent
            .join(format!("{base_stem}_train.txt"))
            .display()
            .to_string();
    }
    if force || state.dataset_split_val_path.trim().is_empty() {
        state.dataset_split_val_path = parent
            .join(format!("{base_stem}_val.txt"))
            .display()
            .to_string();
    }
    if force || state.dataset_jsonl_output_path.trim().is_empty() {
        state.dataset_jsonl_output_path = parent
            .join(format!("{base_stem}_clean.txt"))
            .display()
            .to_string();
    }
    if state.dataset_tokenizer_path.trim().is_empty() {
        let candidate = parent.join("tokenizer.json");
        if candidate.is_file() {
            state.dataset_tokenizer_path = candidate.display().to_string();
        }
    }
}

fn preview_dataset_slug(label: &str) -> String {
    let mut slug = String::new();
    let mut separator = false;
    for character in label.trim().chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
            separator = false;
        } else if matches!(character, '-' | '_' | ' ' | '.') && !slug.is_empty() && !separator {
            slug.push('-');
            separator = true;
        }
    }
    slug.trim_end_matches('-').to_string()
}

fn draw_import_panel(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("One-click dataset import")
                    .strong()
                    .color(Color32::from_rgb(100, 200, 240)),
            );
            ui.label("Copy → verify SHA-256 → tokenize → label manifest");
        });
        ui.add_space(3.0);
        egui::Grid::new("dataset_one_click_import_grid")
            .num_columns(2)
            .spacing([12.0, 5.0])
            .show(ui, |ui| {
                ui.label("New data file:");
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut state.dataset_import_source)
                            .desired_width(360.0)
                            .hint_text("Text, Markdown, or JSONL file"),
                    );
                    if ui.button("Choose…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "datasets.import_source",
                            Some("Choose a dataset to import"),
                            &[],
                        );
                    }
                    if let Some(path) = crate::file_dialog::take("datasets.import_source") {
                        state.dataset_import_source = path.display().to_string();
                        if state.dataset_import_label.trim().is_empty() {
                            state.dataset_import_label = path
                                .file_stem()
                                .and_then(|value| value.to_str())
                                .unwrap_or("new-dataset")
                                .to_string();
                        }
                    }
                });
                ui.end_row();

                ui.label("Dataset label:");
                ui.add(
                    TextEdit::singleline(&mut state.dataset_import_label)
                        .desired_width(360.0)
                        .hint_text("Clear name used for every generated file"),
                );
                ui.end_row();

                ui.label("Tokenizer:");
                egui::ComboBox::from_id_salt("dataset_import_tokenizer")
                    .selected_text(&state.dataset_import_tokenizer)
                    .show_ui(ui, |ui| {
                        for strategy in TokenizerKind::CLI_VALUES {
                            ui.selectable_value(
                                &mut state.dataset_import_tokenizer,
                                (*strategy).to_string(),
                                *strategy,
                            );
                        }
                    });
                ui.end_row();

                ui.label("Tokenizer artifact:");
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut state.dataset_import_tokenizer_path)
                            .desired_width(360.0)
                            .hint_text("tokenizer.json or vocab.json when required"),
                    );
                    if ui.button("Choose…").clicked() {
                        crate::file_dialog::pick_file(
                            ui.ctx(),
                            "datasets.import_tokenizer",
                            Some("Choose tokenizer artifact"),
                            &[],
                        );
                    }
                    if let Some(path) = crate::file_dialog::take("datasets.import_tokenizer") {
                        state.dataset_import_tokenizer_path = path.display().to_string();
                    }
                });
                ui.end_row();
            });

        let slug = preview_dataset_slug(&state.dataset_import_label);
        let requires_artifact = matches!(
            state.dataset_import_tokenizer.as_str(),
            "char" | "hf" | "hf-bpe" | "wordpiece" | "unigram" | "wordlevel" | "corpus-bpe"
        );
        let artifact_missing = requires_artifact
            && state.dataset_import_tokenizer_path.trim().is_empty();
        if !slug.is_empty() {
            let target = PathBuf::from(state.datasets_dir.trim()).join(&slug);
            ui.label(
                RichText::new(format!(
                    "Creates {slug}.source.<ext>, {slug}.tokens.bin, its metadata, and {slug}.dataset.json in {}",
                    target.display()
                ))
                .monospace()
                .size(11.0),
            );
        }
        if artifact_missing {
            ui.colored_label(
                Color32::from_rgb(230, 160, 60),
                "This tokenizer strategy requires an artifact file.",
            );
        }

        let can_import = !state.dataset_busy
            && !state.dataset_import_source.trim().is_empty()
            && !state.datasets_dir.trim().is_empty()
            && !slug.is_empty()
            && !artifact_missing;
        if ui
            .add_enabled(
                can_import,
                egui::Button::new("Import + verify SHA + tokenize"),
            )
            .clicked()
        {
            let strategy = state.dataset_import_tokenizer.clone();
            let accepts_artifact = !matches!(strategy.as_str(), "byte" | "gpt2-bpe");
            let tokenizer_path = if accepts_artifact
                && !state.dataset_import_tokenizer_path.trim().is_empty()
            {
                Some(PathBuf::from(
                    state.dataset_import_tokenizer_path.trim(),
                ))
            } else {
                None
            };
            state.dataset_busy = true;
            state.dataset_progress = (0, 0);
            state.dataset_status_msg = Some(format!(
                "Importing '{}' as '{}'...",
                state.dataset_import_source.trim(),
                state.dataset_import_label.trim()
            ));
            bridge.send(BridgeCommand::ImportDataset {
                source: PathBuf::from(state.dataset_import_source.trim()),
                catalog_dir: PathBuf::from(state.datasets_dir.trim()),
                label: state.dataset_import_label.trim().to_string(),
                tokenizer_strategy: strategy,
                tokenizer_path,
            });
        }
    });
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    crate::ui_kit::surface_header(
        ui,
        "CORPUS INGESTION & BINARY SHARD PIPELINE",
        "Datasets & Pre-Tokenization Studio",
        "Scan raw corpora, compile .tokens.bin shards, split train/val sets, and verify SHA-256 digests.",
        crate::ui_kit::CardTone::CyanNode,
        |ui| {
            crate::ui_kit::status_pill(
                ui,
                &format!("CORPORA: {}", state.datasets.len()),
                crate::ui_kit::CardTone::CyanNode,
            );
        },
    );

    egui::ScrollArea::vertical()
        .id_salt("datasets_main_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            fill_available_width(ui);

    // --- TOP BAR: Directory, Scan, and Filter ---
    ui.horizontal_wrapped(|ui| {
        ui.label("Datasets dir");
        let dir_changed = ui
            .add(
                TextEdit::singleline(&mut state.datasets_dir)
                    .desired_width(220.0)
                    .hint_text("./data"),
            )
            .changed();

        if ui
            .button("📂 Choose…")
            .on_hover_text(
                "Pick the root folder to scan for .bin, .txt, .jsonl, and tokenizer files",
            )
            .clicked()
        {
            crate::file_dialog::pick_folder(
                ui.ctx(),
                "datasets.root_dir",
                Some("Choose dataset directory"),
            );
        }
        if ui
            .button("🏠 ./data")
            .on_hover_text("Reset to the repo's ./data folder")
            .clicked()
        {
            state.datasets_dir = "./data".to_string();
            state.to_persisted().save();
            bridge.send(BridgeCommand::ScanDatasets(PathBuf::from("./data")));
        }
        if let Some(path) = crate::file_dialog::take("datasets.root_dir") {
            state.datasets_dir = path.display().to_string();
            state.to_persisted().save();
            bridge.send(BridgeCommand::ScanDatasets(path));
        }
        if ui
            .button("⟳ Scan")
            .on_hover_text("Rescan the datasets directory and refresh token/size estimates")
            .clicked()
            || dir_changed
        {
            let dir = PathBuf::from(state.datasets_dir.trim());
            state.to_persisted().save();
            bridge.send(BridgeCommand::ScanDatasets(dir));
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Filter:");
            ui.add(
                TextEdit::singleline(&mut state.dataset_filter)
                    .desired_width(145.0)
                    .hint_text("Search name or format…"),
            );
            if !state.dataset_filter.is_empty()
                && ui
                    .button("Clear")
                    .on_hover_text("Clear dataset filter")
                    .clicked()
            {
                state.dataset_filter.clear();
            }
        });
    });

    ui.add_space(4.0);
    draw_import_panel(ui, state, bridge);
    ui.add_space(4.0);

    // --- SUMMARY STATS & STATUS PILLS ---
    let total_datasets = state.datasets.len();
    let total_bytes: u64 = state.datasets.iter().map(|d| d.size_bytes).sum();
    let total_tokens: u64 = state.datasets.iter().map(|d| d.token_count_estimate).sum();

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("Discovered: {} files", total_datasets))
                .strong()
                .color(Color32::from_rgb(100, 180, 240)),
        );
        ui.separator();
        ui.label(format!("Total storage: {}", format_size(total_bytes)));
        ui.separator();
        ui.label(format!("Est. tokens: {}", format_number(total_tokens)));

        if state.dataset_busy {
            ui.separator();
            ui.spinner();
            let (curr, tot) = state.dataset_progress;
            if tot > 0 {
                let frac = (curr as f32 / tot as f32).clamp(0.0, 1.0);
                ui.add(egui::ProgressBar::new(frac).show_percentage());
            }
        }
    });

    if let Some(ref msg) = state.dataset_status_msg {
        ui.add_space(2.0);
        let is_error = msg.starts_with("Error:") || msg.starts_with("error:");
        let (prefix, color) = if is_error {
            ("⚠", Color32::from_rgb(245, 95, 95))
        } else {
            ("ℹ", Color32::from_rgb(46, 204, 113))
        };
        ui.label(
            RichText::new(format!("{prefix} {msg}"))
                .color(color)
                .size(12.0),
        );
    }

    ui.separator();

    let filter_lower = state.dataset_filter.trim().to_lowercase();
    let filtered: Vec<(usize, DatasetMetadata)> = state
        .datasets
        .iter()
        .cloned()
        .enumerate()
        .filter(|(_, d)| {
            if filter_lower.is_empty() {
                true
            } else {
                d.file_name.to_lowercase().contains(&filter_lower)
                    || d.format.badge_name().to_lowercase().contains(&filter_lower)
            }
        })
        .collect();

    // --- TOP TABLE SCROLL AREA ---
    egui::ScrollArea::both()
        .id_salt("datasets_table_scroll_area")
        .auto_shrink([false, true])
        .max_height(220.0)
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::Grid::new("datasets_table_header")
                .striped(true)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.strong("Status");
                    ui.strong("File Name");
                    ui.strong("Format");
                    ui.strong("Size");
                    ui.strong("Tokens / Lines");
                    ui.strong("SHA-256 Digest");
                    ui.strong("Quick Actions");
                    ui.end_row();

                    if filtered.is_empty() {
                        ui.label("-");
                        ui.label(if state.datasets.is_empty() {
                            "No datasets found in directory. Click '⟳ Scan' or choose folder."
                        } else {
                            "No datasets match filter."
                        });
                        for _ in 0..5 {
                            ui.label("");
                        }
                        ui.end_row();
                    } else {
                        for (orig_idx, d) in filtered {
                            let is_selected = state.selected_dataset_idx == Some(orig_idx);

                            let (status_color, status_text) = if d.is_valid {
                                (Color32::from_rgb(46, 204, 113), "●")
                            } else {
                                (Color32::from_rgb(230, 80, 80), "▲")
                            };
                            ui.colored_label(status_color, status_text);

                            let name_label = if is_selected {
                                RichText::new(&d.file_name)
                                    .strong()
                                    .color(Color32::from_rgb(255, 215, 0))
                            } else {
                                RichText::new(&d.file_name)
                            };
                            if ui.link(name_label).clicked() {
                                state.selected_dataset_idx = Some(orig_idx);
                                state.dataset_preview_text = d.preview_snippet.clone();
                                ensure_default_paths(state, &d, true);
                            }

                            let (badge_color, badge_text) = match d.format {
                                DatasetFormat::PretokenizedBin => {
                                    (Color32::from_rgb(80, 200, 240), d.format.badge_name())
                                }
                                DatasetFormat::RawText => {
                                    (Color32::from_rgb(100, 220, 120), d.format.badge_name())
                                }
                                DatasetFormat::JsonLines => {
                                    (Color32::from_rgb(240, 180, 80), d.format.badge_name())
                                }
                                DatasetFormat::JsonCorpus => {
                                    (Color32::from_rgb(220, 140, 200), d.format.badge_name())
                                }
                                DatasetFormat::DatasetManifest => {
                                    (Color32::from_rgb(110, 190, 210), d.format.badge_name())
                                }
                                DatasetFormat::TokenizerSpec => {
                                    (Color32::from_rgb(240, 130, 60), d.format.badge_name())
                                }
                                DatasetFormat::WeightsSafetensors => {
                                    (Color32::from_rgb(180, 140, 240), d.format.badge_name())
                                }
                                DatasetFormat::Unknown(_) => (Color32::GRAY, d.format.badge_name()),
                            };
                            ui.colored_label(badge_color, badge_text);

                            ui.label(format_size(d.size_bytes));

                            let detail = if let Some(lines) = d.line_count {
                                format!(
                                    "~{} tok ({} lines)",
                                    format_number(d.token_count_estimate),
                                    format_number(lines as u64)
                                )
                            } else {
                                format!("~{} tok", format_number(d.token_count_estimate))
                            };
                            ui.label(detail);

                            if let Some(ref hash) = d.sha256 {
                                let char_len = hash.chars().count();
                                let short = if char_len > 16 {
                                    let prefix: String = hash.chars().take(8).collect();
                                    let suffix: String = hash.chars().skip(char_len - 6).collect();
                                    format!("{prefix}…{suffix}")
                                } else {
                                    hash.clone()
                                };
                                ui.horizontal(|ui| {
                                    ui.monospace(short);
                                    if ui
                                        .small_button("📋")
                                        .on_hover_text("Copy SHA-256 hash")
                                        .clicked()
                                    {
                                        ui.ctx().copy_text(hash.clone());
                                    }
                                });
                            } else {
                                ui.label("(not computed)");
                            }

                            ui.horizontal(|ui| {
                                let path_str = d.path.display().to_string();
                                if ui
                                    .small_button("▶ Train")
                                    .on_hover_text("Use as Training Data in Training Studio")
                                    .clicked()
                                {
                                    if state.training.data != path_str {
                                        state.training.data = path_str.clone();
                                        state.training.expected_data_sha256.clear();
                                    }
                                    if let Some(ref hash) = d.sha256 {
                                        state.dataset_fingerprint = hash.clone();
                                    }
                                    state.dataset_status_msg =
                                        Some(format!("Set '{}' as Training Data.", d.file_name));
                                }
                                if ui
                                    .small_button("▶ Val")
                                    .on_hover_text("Use as Validation Data in Training Studio")
                                    .clicked()
                                {
                                    state.training.val_data = path_str;
                                    state.dataset_status_msg =
                                        Some(format!("Set '{}' as Validation Data.", d.file_name));
                                }
                                if ui
                                    .small_button("🔍")
                                    .on_hover_text("Inspect & process")
                                    .clicked()
                                {
                                    state.selected_dataset_idx = Some(orig_idx);
                                    state.dataset_preview_text = d.preview_snippet.clone();
                                    ensure_default_paths(state, &d, true);
                                }
                            });

                            ui.end_row();
                        }
                    }
                });
        });

    ui.add_space(6.0);
    ui.separator();

    // --- BOTTOM SECTION: SELECTED DATASET OPERATIONS STUDIO ---
    if let Some(idx) = state.selected_dataset_idx {
        if let Some(dataset) = state.datasets.get(idx).cloned() {
            ensure_default_paths(state, &dataset, false);

            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.heading(format!("Dataset Studio: {}", dataset.file_name));
                ui.add_space(12.0);
                if ui.button("Go to Training Studio ↗").clicked() {
                    state.view = View::Training;
                }
            });
            ui.add_space(4.0);

            let mut current_tab = match state.dataset_active_tab {
                1 => DatasetTab::Tokenize,
                2 => DatasetTab::Split,
                3 => DatasetTab::ExtractJsonl,
                4 => DatasetTab::Validate,
                _ => DatasetTab::Overview,
            };

            // Standalone horizontal tab bar row (closed before rendering content!)
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(current_tab == DatasetTab::Overview, "📄 Overview & Preview")
                    .on_hover_text("Inspect file metadata, SHA-256 fingerprint, and text preview")
                    .clicked()
                {
                    current_tab = DatasetTab::Overview;
                }
                if ui
                    .selectable_label(current_tab == DatasetTab::Tokenize, "⚡ Tokenize to .bin")
                    .on_hover_text("Pre-tokenize text corpus into fast little-endian u16 .bin streams or build BPE-8192")
                    .clicked()
                {
                    current_tab = DatasetTab::Tokenize;
                }
                if ui
                    .selectable_label(current_tab == DatasetTab::Split, "✂ Split Train/Val")
                    .on_hover_text("Split a corpus into deterministic train and validation partitions")
                    .clicked()
                {
                    current_tab = DatasetTab::Split;
                }
                if ui
                    .selectable_label(
                        current_tab == DatasetTab::ExtractJsonl,
                        "📜 JSON / JSONL Extractor",
                    )
                    .on_hover_text("Extract prompt/response or text fields from JSON Lines into clean corpus text")
                    .clicked()
                {
                    current_tab = DatasetTab::ExtractJsonl;
                }
                if ui
                    .selectable_label(current_tab == DatasetTab::Validate, "✓ Binary Validator")
                    .on_hover_text("Verify u16 byte alignment and check all token IDs against vocab size")
                    .clicked()
                {
                    current_tab = DatasetTab::Validate;
                }
            });

            state.dataset_active_tab = match current_tab {
                DatasetTab::Overview => 0,
                DatasetTab::Tokenize => 1,
                DatasetTab::Split => 2,
                DatasetTab::ExtractJsonl => 3,
                DatasetTab::Validate => 4,
            };

            ui.separator();

            fill_available_width(ui);
            match current_tab {
                DatasetTab::Overview => draw_overview_tab(ui, state, bridge, &dataset),
                DatasetTab::Tokenize => draw_tokenize_tab(ui, state, bridge, &dataset),
                DatasetTab::Split => draw_split_tab(ui, state, bridge, &dataset),
                DatasetTab::ExtractJsonl => draw_extract_tab(ui, state, bridge, &dataset),
                DatasetTab::Validate => draw_validate_tab(ui, state, bridge, &dataset),
            }
            ui.add_space(12.0);
        }
    } else {
        ui.add_space(8.0);
        ui.label(
            RichText::new(
                "Select a dataset from the table above to inspect tokens, tokenize into binary .bin, or split train/val sets.",
            )
            .color(Color32::GRAY),
        );
    }
        });
}

fn draw_overview_tab(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    dataset: &DatasetMetadata,
) {
    ui.add_space(4.0);
    egui::Grid::new("dataset_overview_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Path:");
            ui.monospace(dataset.path.display().to_string());
            ui.end_row();

            ui.label("Size:");
            ui.label(format!(
                "{} bytes ({})",
                format_number(dataset.size_bytes),
                format_size(dataset.size_bytes)
            ));
            ui.end_row();

            ui.label("Estimated Tokens:");
            ui.label(format_number(dataset.token_count_estimate));
            ui.end_row();

            ui.label("SHA-256 Fingerprint:");
            if let Some(ref hash) = dataset.sha256 {
                ui.horizontal(|ui| {
                    ui.monospace(hash);
                    if ui.button("Use as Verification Fingerprint").clicked() {
                        state.dataset_fingerprint = hash.clone();
                        state.dataset_status_msg =
                            Some("Updated state.dataset_fingerprint for exact resume gate.".into());
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.label("Not computed yet");
                    if ui.button("Compute SHA-256").clicked() {
                        bridge.send(BridgeCommand::Fingerprint(dataset.path.clone()));
                    }
                });
            }
            ui.end_row();
        });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let path_str = dataset.path.display().to_string();
        if ui.button("Set as Active Training Data").clicked() {
            if state.training.data != path_str {
                state.training.data = path_str.clone();
                state.training.expected_data_sha256.clear();
            }
            if let Some(ref hash) = dataset.sha256 {
                state.dataset_fingerprint = hash.clone();
            }
            state.dataset_status_msg = Some(format!(
                "Set '{}' as Active Training Data.",
                dataset.file_name
            ));
        }
        if ui.button("Set as Active Validation Data").clicked() {
            state.training.val_data = path_str;
            state.dataset_status_msg = Some(format!(
                "Set '{}' as Active Validation Data.",
                dataset.file_name
            ));
        }
    });

    ui.add_space(6.0);
    ui.label(RichText::new("Dataset Snippet / Preview:").strong());
    ui.add(
        TextEdit::multiline(&mut state.dataset_preview_text)
            .desired_rows(6)
            .desired_width(ui.available_width())
            .font(egui::TextStyle::Monospace),
    );
}

fn draw_tokenize_tab(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    dataset: &DatasetMetadata,
) {
    ui.add_space(4.0);
    ui.label(
        RichText::new("Pre-tokenize Corpus into High-Speed Binary (.bin u16)")
            .strong()
            .color(Color32::from_rgb(100, 200, 240)),
    );
    ui.label("Pre-tokenized little-endian u16 binary files stream directly to the GPU without CPU tokenizer stalls, boosting tok/s up to 10-50x.");

    ui.add_space(4.0);
    egui::Grid::new("dataset_tokenize_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Input Corpus:");
            ui.monospace(dataset.path.display().to_string());
            ui.end_row();

            ui.label("Output .bin Path:");
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.dataset_bin_output_path).desired_width(340.0),
                );
                if ui.button("Browse…").clicked() {
                    crate::file_dialog::save_file(
                        ui.ctx(),
                        "datasets.bin_output",
                        Some("Save pre-tokenized binary dataset"),
                        &[],
                    );
                }
                if let Some(path) = crate::file_dialog::take("datasets.bin_output") {
                    state.dataset_bin_output_path = path.display().to_string();
                }
            });
            ui.end_row();

            ui.label("Tokenizer Path (optional):");
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.dataset_tokenizer_path)
                        .desired_width(340.0)
                        .hint_text(
                            "Optional for 50257 (GPT-2) or 256 (byte); required for custom vocab",
                        ),
                );
                if ui.button("Choose…").clicked() {
                    crate::file_dialog::pick_file(
                        ui.ctx(),
                        "datasets.tokenizer_path",
                        Some("Choose tokenizer.json or vocab.json"),
                        &[],
                    );
                }
                if let Some(path) = crate::file_dialog::take("datasets.tokenizer_path") {
                    state.dataset_tokenizer_path = path.display().to_string();
                }
            });
            ui.end_row();

            ui.label("Target Vocab Size:");
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.dataset_target_vocab_size).desired_width(110.0),
                );
                if ui.small_button("8192 (BPE-8k)").clicked() {
                    state.dataset_target_vocab_size = "8192".into();
                }
                if ui.small_button("50257 (GPT-2)").clicked() {
                    state.dataset_target_vocab_size = "50257".into();
                }
            });
            ui.end_row();

            ui.label("Tokenizer Node:");
            ui.horizontal(|ui| {
                let selected_label = if state.dataset_tokenizer_worker.trim().is_empty() {
                    "Local Mac CPU".to_string()
                } else {
                    state
                        .cluster_nodes
                        .iter()
                        .find(|n| n.endpoint.trim() == state.dataset_tokenizer_worker.trim())
                        .map(|n| format!("📡 {} ({})", n.label, n.endpoint))
                        .unwrap_or_else(|| format!("📡 {}", state.dataset_tokenizer_worker.trim()))
                };
                egui::ComboBox::from_id_salt("dataset_tokenizer_node_combo")
                    .selected_text(selected_label)
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.dataset_tokenizer_worker,
                            String::new(),
                            "Local Mac CPU",
                        );
                        let nodes: Vec<(String, String)> = state
                            .cluster_nodes
                            .iter()
                            .filter(|n| !n.endpoint.trim().is_empty())
                            .map(|n| (n.label.clone(), n.endpoint.trim().to_string()))
                            .collect();
                        for (name, ep) in nodes {
                            let label = format!("📡 {name} ({ep})");
                            ui.selectable_value(&mut state.dataset_tokenizer_worker, ep, label);
                        }
                    });
                ui.add(
                    TextEdit::singleline(&mut state.dataset_tokenizer_worker)
                        .desired_width(190.0)
                        .hint_text("Empty = Local CPU"),
                );
            });
            ui.end_row();
        });

    ui.add_space(6.0);
    let is_empty = dataset.size_bytes == 0;
    let is_bin = dataset.format == DatasetFormat::PretokenizedBin
        || dataset
            .path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
    let out_bin_path = PathBuf::from(state.dataset_bin_output_path.trim());
    let is_self_conflict =
        !state.dataset_bin_output_path.trim().is_empty() && out_bin_path == dataset.path;
    let requested_tokenizer_vocab = state
        .dataset_target_vocab_size
        .trim()
        .parse::<usize>()
        .unwrap_or(0);
    let default_tokenizer_path = dataset
        .path
        .parent()
        .unwrap_or(&dataset.path)
        .join("tokenizer.json");
    let tokenizer_output_path = if state.dataset_tokenizer_path.trim().is_empty() {
        default_tokenizer_path
    } else {
        PathBuf::from(state.dataset_tokenizer_path.trim())
    };

    if is_empty {
        ui.colored_label(
            Color32::from_rgb(230, 80, 80),
            "⚠️ Selected file is empty (0 bytes). Cannot tokenize an empty file.",
        );
    } else if is_bin {
        ui.colored_label(
            Color32::from_rgb(220, 160, 40),
            "ℹ️ Selected file is already a pre-tokenized binary stream. Tokenization converts text/jsonl into binary.",
        );
    } else if is_self_conflict {
        ui.colored_label(
            Color32::from_rgb(230, 80, 80),
            "⚠️ Output binary path cannot overwrite the input corpus.",
        );
    }
    if requested_tokenizer_vocab > 0
        && !(512..=zigma_core::training::MAX_BINARY_VOCAB).contains(&requested_tokenizer_vocab)
    {
        ui.colored_label(
            Color32::from_rgb(230, 160, 60),
            "Custom BPE vocabulary must be between 512 and 65,536 tokens.",
        );
    }

    ui.horizontal_wrapped(|ui| {
        let can_tokenize = !state.dataset_busy
            && !is_empty
            && !is_bin
            && !is_self_conflict
            && !state.dataset_bin_output_path.trim().is_empty();
        if ui
            .add_enabled(
                can_tokenize,
                egui::Button::new("⚡ Start Pre-Tokenization"),
            )
            .clicked()
        {
            let input = dataset.path.clone();
            let output = PathBuf::from(state.dataset_bin_output_path.trim());
            let tokenizer_path = if state.dataset_tokenizer_path.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(state.dataset_tokenizer_path.trim()))
            };
            let vocab_size = state
                .dataset_target_vocab_size
                .trim()
                .parse::<usize>()
                .unwrap_or(8192);

            let worker_endpoint = {
                let trimmed = state.dataset_tokenizer_worker.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            };

            state.dataset_busy = true;
            state.dataset_progress = (0, 0);
            state.dataset_status_msg = Some(match worker_endpoint.as_deref() {
                Some(ep) => format!(
                    "Remote tokenizing '{}' on {} -> '{}'...",
                    dataset.file_name,
                    ep,
                    output.display()
                ),
                None => format!(
                    "Tokenizing '{}' to '{}' (vocab {})...",
                    dataset.file_name,
                    output.display(),
                    vocab_size
                ),
            });

            bridge.send(BridgeCommand::TokenizeDataset {
                input,
                output,
                tokenizer_path,
                vocab_size,
                worker_endpoint,
            });
        }

        let can_train_tokenizer = !state.dataset_busy
            && !is_empty
            && !is_bin
            && (512..=zigma_core::training::MAX_BINARY_VOCAB).contains(&requested_tokenizer_vocab)
            && tokenizer_output_path != dataset.path;
        if ui
            .add_enabled(
                can_train_tokenizer,
                egui::Button::new("🧠 Train Custom BPE JSON"),
            )
            .on_hover_text(
                "Fit a byte-level BPE on this training corpus only, save tokenizer.json, and verify it can be reloaded",
            )
            .clicked()
        {
            let input = dataset.path.clone();
            let output = tokenizer_output_path.clone();
            state.dataset_tokenizer_path = output.display().to_string();
            state.dataset_busy = true;
            state.dataset_progress = (0, 0);
            state.dataset_status_msg = Some(format!(
                "Training custom BPE tokenizer ({requested_tokenizer_vocab} tokens) from '{}'...",
                dataset.file_name
            ));
            bridge.send(BridgeCommand::TrainTokenizer {
                input,
                output,
                vocab_size: requested_tokenizer_vocab,
            });
        }

        if ui
            .add_enabled(
                !state.dataset_busy && !is_empty,
                egui::Button::new("🚀 Build BPE-8192 (tokenizer + train/validation bins)"),
            )
            .on_hover_text(
                "Trains an 8,192-vocab BPE tokenizer on the canonical split when available, then writes the tokenizer and train/validation binaries",
            )
            .clicked()
        {
            let base_dir = dataset
                .path
                .parent()
                .unwrap_or(&dataset.path)
                .to_path_buf();
            let bpe_dir = if base_dir.join("train.txt").is_file()
                && base_dir.join("validation.txt").is_file()
            {
                base_dir.clone()
            } else if base_dir.join("bpe8k-canonical/train.txt").is_file() {
                base_dir.join("bpe8k-canonical")
            } else if base_dir.join("train_clean.txt").is_file() {
                base_dir.clone()
            } else if base_dir.join("bpe8k/train_clean.txt").is_file() {
                base_dir.join("bpe8k")
            } else if dataset.format == DatasetFormat::RawText {
                base_dir.clone()
            } else {
                PathBuf::from("data/bpe8k")
            };

            let train_txt = if bpe_dir.join("train.txt").is_file() {
                bpe_dir.join("train.txt")
            } else if bpe_dir.join("train_clean.txt").is_file() {
                bpe_dir.join("train_clean.txt")
            } else {
                dataset.path.clone()
            };
            let val_txt = if bpe_dir.join("validation.txt").is_file() {
                bpe_dir.join("validation.txt")
            } else {
                bpe_dir.join("val_clean.txt")
            };
            let tok_json = bpe_dir.join("tokenizer.json");
            let train_bin = bpe_dir.join("train.bin");
            let val_bin = if bpe_dir.join("validation.txt").is_file() {
                bpe_dir.join("validation.bin")
            } else {
                bpe_dir.join("val.bin")
            };

            state.dataset_target_vocab_size = "8192".into();
            state.dataset_tokenizer_path = tok_json.display().to_string();
            state.dataset_bin_output_path = train_bin.display().to_string();
            state.dataset_busy = true;
            state.dataset_status_msg = Some(format!(
                "Training 8,192 BPE tokenizer & building bins in {}...",
                bpe_dir.display()
            ));

            bridge.send(BridgeCommand::BuildBpe8kDataset {
                train_input: train_txt,
                train_output: train_bin,
                val_input: Some(val_txt),
                val_output: Some(val_bin),
                tokenizer_path: tok_json,
                vocab_size: 8192,
            });
        }
    });
}

fn draw_split_tab(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    dataset: &DatasetMetadata,
) {
    ui.add_space(4.0);
    ui.label(RichText::new("Deterministic Train / Validation Corpus Splitter").strong());
    ui.label("Splits the corpus into deterministic train and validation partitions.");

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label("Split Method:");
        ui.selectable_value(
            &mut state.dataset_split_mode,
            "paragraphs".into(),
            "Paragraph Deduplication & Manifest (prepare_splits)",
        );
        ui.selectable_value(
            &mut state.dataset_split_mode,
            "lines".into(),
            "Line-by-line Partition",
        );
    });

    ui.add_space(4.0);
    if state.dataset_split_mode == "paragraphs" {
        egui::Grid::new("dataset_split_para_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Input File:");
                ui.monospace(dataset.path.display().to_string());
                ui.end_row();

                ui.label("Destination Directory:");
                ui.horizontal(|ui| {
                    if state.dataset_split_dest_dir.trim().is_empty() {
                        if let Some(parent) = dataset.path.parent() {
                            state.dataset_split_dest_dir =
                                parent.join("splits").display().to_string();
                        }
                    }
                    ui.add(
                        TextEdit::singleline(&mut state.dataset_split_dest_dir)
                            .desired_width(300.0),
                    );
                    if ui.button("Browse…").clicked() {
                        crate::file_dialog::pick_folder(
                            ui.ctx(),
                            "datasets.split_dest_dir",
                            Some("Choose splits destination directory"),
                        );
                    }
                    if let Some(folder) = crate::file_dialog::take("datasets.split_dest_dir") {
                        state.dataset_split_dest_dir = folder.display().to_string();
                    }
                });
                ui.end_row();

                ui.label("Train Ratio:");
                let mut ratio = state
                    .dataset_split_ratio
                    .trim()
                    .parse::<f32>()
                    .unwrap_or(0.95);
                if ui
                    .add(egui::Slider::new(&mut ratio, 0.50..=0.99).text("Train %"))
                    .changed()
                {
                    state.dataset_split_ratio = format!("{ratio:.2}");
                }
                ui.end_row();
            });

        ui.add_space(6.0);
        let is_empty = dataset.size_bytes == 0;
        let destination = PathBuf::from(state.dataset_split_dest_dir.trim());
        let is_dest_same_file =
            !state.dataset_split_dest_dir.trim().is_empty() && destination == dataset.path;

        if is_empty {
            ui.colored_label(
                Color32::from_rgb(230, 80, 80),
                "⚠️ Selected corpus is empty (0 bytes). Cannot split an empty file.",
            );
        } else if is_dest_same_file {
            ui.colored_label(
                Color32::from_rgb(230, 80, 80),
                "⚠️ Destination directory cannot be identical to the input file path.",
            );
        }

        let can_split = !state.dataset_busy
            && !is_empty
            && !state.dataset_split_dest_dir.trim().is_empty()
            && !is_dest_same_file;
        if ui
            .add_enabled(
                can_split,
                egui::Button::new("✂ Execute Paragraph Split & Manifest"),
            )
            .clicked()
        {
            let input = dataset.path.clone();
            let destination = PathBuf::from(state.dataset_split_dest_dir.trim());
            let ratio = state
                .dataset_split_ratio
                .trim()
                .parse::<f64>()
                .unwrap_or(0.95);

            state.dataset_busy = true;
            state.dataset_status_msg = Some(format!(
                "Paragraph deduplication & splitting '{}' to '{}' ({:.0}% train)...",
                dataset.file_name,
                destination.display(),
                ratio * 100.0
            ));

            bridge.send(BridgeCommand::SplitParagraphs {
                input,
                destination,
                val_fraction: 1.0 - ratio,
            });
        }
    } else {
        egui::Grid::new("dataset_split_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Input File:");
                ui.monospace(dataset.path.display().to_string());
                ui.end_row();

                ui.label("Train Split Output:");
                ui.add(
                    TextEdit::singleline(&mut state.dataset_split_train_path).desired_width(320.0),
                );
                ui.end_row();

                ui.label("Validation Split Output:");
                ui.add(
                    TextEdit::singleline(&mut state.dataset_split_val_path).desired_width(320.0),
                );
                ui.end_row();

                ui.label("Train Ratio:");
                let mut ratio = state
                    .dataset_split_ratio
                    .trim()
                    .parse::<f32>()
                    .unwrap_or(0.95);
                if ui
                    .add(egui::Slider::new(&mut ratio, 0.50..=0.99).text("Train %"))
                    .changed()
                {
                    state.dataset_split_ratio = format!("{ratio:.2}");
                }
                ui.end_row();
            });

        ui.add_space(6.0);
        let is_empty = dataset.size_bytes == 0;
        let train_output = PathBuf::from(state.dataset_split_train_path.trim());
        let val_output = PathBuf::from(state.dataset_split_val_path.trim());
        let has_conflict = (!state.dataset_split_train_path.trim().is_empty()
            && (train_output == dataset.path || train_output == val_output))
            || (!state.dataset_split_val_path.trim().is_empty() && val_output == dataset.path);

        if is_empty {
            ui.colored_label(
                Color32::from_rgb(230, 80, 80),
                "⚠️ Selected corpus is empty (0 bytes). Cannot split an empty file.",
            );
        } else if has_conflict {
            ui.colored_label(
                Color32::from_rgb(230, 80, 80),
                "⚠️ Split outputs cannot overwrite the input corpus or each other.",
            );
        }

        let can_split = !state.dataset_busy
            && !is_empty
            && !has_conflict
            && !state.dataset_split_train_path.trim().is_empty()
            && !state.dataset_split_val_path.trim().is_empty();

        if ui
            .add_enabled(can_split, egui::Button::new("✂ Execute Split"))
            .clicked()
        {
            let input = dataset.path.clone();
            let train_output = PathBuf::from(state.dataset_split_train_path.trim());
            let val_output = PathBuf::from(state.dataset_split_val_path.trim());
            let ratio = state
                .dataset_split_ratio
                .trim()
                .parse::<f64>()
                .unwrap_or(0.95);

            state.dataset_busy = true;
            state.dataset_status_msg = Some(format!(
                "Splitting '{}' ({:.0}% train)...",
                dataset.file_name,
                ratio * 100.0
            ));

            bridge.send(BridgeCommand::SplitDataset {
                input,
                train_output,
                val_output,
                val_fraction: 1.0 - ratio,
            });
        }
    }
}

fn draw_extract_tab(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    dataset: &DatasetMetadata,
) {
    ui.add_space(4.0);
    ui.label(RichText::new("JSON / JSONL Instruction & Prompt Extractor").strong());
    ui.label("Extracts text from JSON arrays (.json), wrapped JSON objects, or JSON Lines (.jsonl / .ndjson) into clean normalized corpus text.");

    ui.add_space(4.0);
    egui::Grid::new("dataset_extract_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("JSON / JSONL Source:");
            ui.monospace(dataset.path.display().to_string());
            ui.end_row();

            ui.label("Clean Text Output:");
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut state.dataset_jsonl_output_path).desired_width(320.0),
                );
                if ui.button("Browse…").clicked() {
                    crate::file_dialog::save_file(
                        ui.ctx(),
                        "datasets.jsonl_output",
                        Some("Save extracted clean text"),
                        &[],
                    );
                }
                if let Some(path) = crate::file_dialog::take("datasets.jsonl_output") {
                    state.dataset_jsonl_output_path = path.display().to_string();
                }
            });
            ui.end_row();
        });

    ui.add_space(6.0);
    let is_json_source = matches!(
        dataset.format,
        DatasetFormat::JsonLines | DatasetFormat::JsonCorpus
    ) || dataset.path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("jsonl")
            || e.eq_ignore_ascii_case("json")
            || e.eq_ignore_ascii_case("ndjson")
    });
    let is_empty = dataset.size_bytes == 0;
    let out_path = PathBuf::from(state.dataset_jsonl_output_path.trim());
    let is_self_conflict =
        !state.dataset_jsonl_output_path.trim().is_empty() && out_path == dataset.path;

    if !is_json_source {
        ui.colored_label(
            Color32::from_rgb(220, 160, 40),
            "⚠️ Selected file is not a JSON or JSONL dataset (.json, .jsonl, .ndjson).",
        );
    } else if is_empty {
        ui.colored_label(
            Color32::from_rgb(230, 80, 80),
            "⚠️ Selected file is empty (0 bytes). Extraction cannot run.",
        );
    } else if is_self_conflict {
        ui.colored_label(
            Color32::from_rgb(230, 80, 80),
            "⚠️ Output clean text path cannot overwrite the input JSON/JSONL file.",
        );
    }

    let can_extract = !state.dataset_busy
        && is_json_source
        && !is_empty
        && !is_self_conflict
        && !state.dataset_jsonl_output_path.trim().is_empty();
    if ui
        .add_enabled(can_extract, egui::Button::new("📜 Extract to Clean Text"))
        .clicked()
    {
        let input = dataset.path.clone();
        let output = PathBuf::from(state.dataset_jsonl_output_path.trim());

        state.dataset_busy = true;
        state.dataset_progress = (0, 0);
        state.dataset_status_msg = Some(format!(
            "Extracting clean text from '{}'...",
            dataset.file_name
        ));

        bridge.send(BridgeCommand::ExtractJsonl { input, output });
    }
}

fn draw_validate_tab(
    ui: &mut egui::Ui,
    state: &mut UiState,
    bridge: &Bridge,
    dataset: &DatasetMetadata,
) {
    ui.add_space(4.0);
    ui.label(RichText::new("Pre-Flight Binary Dataset Integrity Validator").strong());
    ui.label("Verifies byte alignment (multiple of 2 for u16) and verifies that all token IDs are strictly within the model vocab range.");

    ui.add_space(4.0);
    let is_empty = dataset.size_bytes == 0;
    if is_empty {
        ui.colored_label(
            Color32::from_rgb(230, 80, 80),
            "⚠️ Selected file is empty (0 bytes). Verification requires a non-empty binary file.",
        );
    }

    let vocab_size = state
        .dataset_target_vocab_size
        .trim()
        .parse::<usize>()
        .unwrap_or(8192);
    let can_validate = !state.dataset_busy && !is_empty;
    if ui
        .add_enabled(can_validate, egui::Button::new("✓ Run Binary Verification"))
        .clicked()
    {
        state.dataset_status_msg = Some(format!(
            "Validating '{}' with vocab size {}...",
            dataset.file_name, vocab_size
        ));
        bridge.send(BridgeCommand::ValidateDataset {
            path: dataset.path.clone(),
            vocab_size,
        });
    }
}

fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}

fn format_number(val: u64) -> String {
    let s = val.to_string();
    let mut out = String::new();
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    for (i, &c) in chars.iter().enumerate() {
        out.push(c);
        let rem = len - 1 - i;
        if rem > 0 && rem.is_multiple_of(3) {
            out.push(',');
        }
    }
    out
}
