//! Dedicated Tokenizer Creator, Labeler & Registry Studio.

use super::fill_available_width;
use crate::bridge::{Bridge, BridgeCommand};
use crate::file_dialog;
use crate::state::UiState;
use crate::tokenizer_registry::{
    apply_entry_to_all, apply_entry_to_inference, apply_entry_to_training,
    inspect_tokenizer_artifact, normalize_display_path, slugify_label, TokenizerEntry,
    BUILTIN_TOKENIZER_MODES, TOKENIZER_DOMAINS,
};
use eframe::egui::{self, Color32, RichText, TextEdit};
use std::path::{Path, PathBuf};
use zigma_core::training::{
    ModularTokenizer, Tokenizer, TokenizerConfig, TokenizerKind, MAX_BINARY_VOCAB,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerPickerTarget {
    Training,
    Inference,
}

/// Compact one-click labeled tokenizer dropdown used inside Training & Inference views.
pub fn draw_labeled_tokenizer_picker(
    ui: &mut egui::Ui,
    state: &mut UiState,
    id_salt: &str,
    target: TokenizerPickerTarget,
) {
    let entries = state.tokenizer_studio.registry.entries.clone();
    let current_path = match target {
        TokenizerPickerTarget::Training => state.training.tokenizer_path.trim().to_string(),
        TokenizerPickerTarget::Inference => state.inference_tokenizer_path.trim().to_string(),
    };
    let current_norm = normalize_display_path(Path::new(&current_path));
    let active_label = entries
        .iter()
        .find(|e| normalize_display_path(Path::new(&e.path)) == current_norm)
        .map(|e| format!("🏷 {}", e.label))
        .unwrap_or_else(|| "🏷 Pick Labeled…".into());

    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(active_label)
        // The menu text includes `[vocab=… · domain]`; 175 px clipped the vocab
        // badge, so use a width that fits the full picker label.
        .width(ui.available_width().clamp(175.0, 320.0))
        .show_ui(ui, |ui| {
            if entries.is_empty() {
                ui.label(
                    RichText::new("No labeled tokenizers yet")
                        .small()
                        .color(Color32::GRAY),
                );
            }
            for entry in &entries {
                let selected = normalize_display_path(Path::new(&entry.path)) == current_norm;
                let mut label = entry.picker_display();
                if !entry.exists_on_disk() {
                    label.push_str(" (missing)");
                }
                if ui.selectable_label(selected, label).clicked() {
                    match target {
                        TokenizerPickerTarget::Training => apply_entry_to_training(state, entry),
                        TokenizerPickerTarget::Inference => apply_entry_to_inference(state, entry),
                    }
                }
            }
            ui.separator();
            if ui.small_button("⚙ Open Tokenizer Studio…").clicked() {
                state.view = crate::state::View::Tokenizers;
            }
        });
}

fn scan_text_corpora() -> Vec<String> {
    let mut found = Vec::new();
    let roots = [
        PathBuf::from("data"),
        PathBuf::from("data/starter_assistant"),
    ];
    for root in roots {
        if let Ok(entries) = std::fs::read_dir(root) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file() {
                    let ext = p
                        .extension()
                        .and_then(|x| x.to_str())
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    if matches!(ext.as_str(), "txt" | "jsonl" | "md") {
                        found.push(normalize_display_path(&p));
                    }
                }
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

pub fn draw(ui: &mut egui::Ui, state: &mut UiState, bridge: &Bridge) {
    fill_available_width(ui);
    // Handle pending file-dialog selections.
    if let Some(path) = file_dialog::take("tokenizer_studio.corpus") {
        state.tokenizer_studio.creator_corpus_path = normalize_display_path(&path);
        if state.tokenizer_studio.creator_label.trim().is_empty() {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                state.tokenizer_studio.creator_label = stem.replace('_', " ");
            }
        }
    }
    if let Some(path) = file_dialog::take("tokenizer_studio.output") {
        state.tokenizer_studio.creator_output_path = normalize_display_path(&path);
    }
    if let Some(path) = file_dialog::take("tokenizer_studio.register_existing") {
        let mut entry = inspect_tokenizer_artifact(&path);
        entry.pinned = true;
        let label = entry.label.clone();
        let entry_path = entry.path.clone();
        state.tokenizer_studio.registry.upsert(entry);
        let _ = state.tokenizer_studio.registry.save_default();
        state.tokenizer_studio.selected_path = Some(entry_path);
        state.tokenizer_studio.status_line = format!("Registered tokenizer '{label}'");
    }

    // Auto-register a newly created tokenizer once background training finishes.
    if !state.dataset_busy {
        if let Some((out_path, label, domain, notes)) =
            state.tokenizer_studio.pending_created_entry.clone()
        {
            if Path::new(&out_path).is_file() {
                let mut entry = inspect_tokenizer_artifact(Path::new(&out_path));
                if !label.trim().is_empty() {
                    entry.label = label.trim().to_string();
                }
                entry.domain = domain;
                entry.notes = notes;
                entry.pinned = true;
                let applied = entry.clone();
                state.tokenizer_studio.registry.upsert(entry);
                let _ = state.tokenizer_studio.registry.save_default();
                apply_entry_to_all(state, &applied);
                state.tokenizer_studio.selected_path = Some(applied.path.clone());
                state.tokenizer_studio.status_line = format!(
                    "Created, labeled, and armed '{}' (vocab={:?}) across Training & Inference",
                    applied.label, applied.vocab_size
                );
                state.tokenizer_studio.pending_created_entry = None;
            }
        }
    }

    crate::ui_kit::surface_header(
        ui,
        "MODULAR BPE & VOCABULARY REGISTRY",
        "Tokenizer Creator & Live Inspector",
        "Train custom BPE vocabularies, label HuggingFace tokenizer.json artifacts, and arm across Training & Inference.",
        crate::ui_kit::CardTone::VioletProgram,
        |ui| {
            crate::ui_kit::status_pill(
                ui,
                &format!(
                    "REGISTERED: {}",
                    state.tokenizer_studio.registry.entries.len()
                ),
                crate::ui_kit::CardTone::VioletProgram,
            );
        },
    );

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!(
                "Tokenizer-free built-in modes: {}",
                BUILTIN_TOKENIZER_MODES.join(", ")
            ))
            .strong(),
        );
        ui.label("byte-patch trains directly on raw UTF-8 bytes via CLI: --tokenizer byte-patch");
        ui.label(
            "Optional objectives: --denoise patch-span | block-byte | noisy-byte | latent-patch.",
        );
    });

    // Header bar showing currently armed tokenizers across Studio.
    ui.horizontal_wrapped(|ui| {
        ui.strong("Armed:");
        ui.separator();
        let train_tok = if state.training.tokenizer_path.trim().is_empty() {
            format!(
                "built-in ({}, vocab={})",
                state.training.tokenizer, state.training.vocab_size
            )
        } else {
            format!(
                "{} (vocab={})",
                state.training.tokenizer_path, state.training.vocab_size
            )
        };
        let infer_tok = if state.inference_tokenizer_path.trim().is_empty() {
            "auto / checkpoint default".to_string()
        } else {
            state.inference_tokenizer_path.clone()
        };
        ui.label(
            RichText::new(format!("Training: {train_tok}"))
                .small()
                .color(Color32::from_rgb(130, 220, 175)),
        );
        ui.separator();
        ui.label(
            RichText::new(format!("Inference: {infer_tok}"))
                .small()
                .color(Color32::from_rgb(145, 195, 250)),
        );
    });
    if !state.tokenizer_studio.status_line.is_empty() {
        ui.label(
            RichText::new(&state.tokenizer_studio.status_line)
                .small()
                .color(Color32::from_rgb(235, 200, 115)),
        );
    }
    ui.separator();

    egui::Panel::left("tokenizer_creator_pane")
        .resizable(true)
        .default_size(500.0)
        .size_range(340.0..=860.0)
        .show(ui, |ui| {
            fill_available_width(ui);
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    egui::Frame::group(ui.style())
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new("1. Create & Label New BPE Tokenizer").strong());
                    ui.label(
                        RichText::new(
                            "Trains a verified byte-level BPE tokenizer.json, saves it to an organized path, and registers it with your label & domain tag.",
                        )
                        .small()
                        .color(Color32::GRAY),
                    );
                    ui.add_space(6.0);

                    egui::Grid::new("tokenizer_creator_grid")
                        .num_columns(3)
                        .spacing([8.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Label");
                            ui.add(
                                TextEdit::singleline(&mut state.tokenizer_studio.creator_label)
                                    .desired_width(210.0)
                                    .hint_text("e.g. Capybara Assistant 8k"),
                            );
                            ui.label("");
                            ui.end_row();

                            ui.label("Domain Tag");
                            egui::ComboBox::from_id_salt("tok_creator_domain")
                                .selected_text(&state.tokenizer_studio.creator_domain)
                                .width(130.0)
                                .show_ui(ui, |ui| {
                                    for dom in TOKENIZER_DOMAINS {
                                        ui.selectable_value(
                                            &mut state.tokenizer_studio.creator_domain,
                                            dom.to_string(),
                                            dom,
                                        );
                                    }
                                });
                            ui.label("");
                            ui.end_row();

                            ui.label("Notes");
                            ui.add(
                                TextEdit::singleline(&mut state.tokenizer_studio.creator_notes)
                                    .desired_width(210.0)
                                    .hint_text("optional dataset / model notes"),
                            );
                            ui.label("");
                            ui.end_row();

                            ui.label("Source Corpus");
                            ui.add(
                                TextEdit::singleline(
                                    &mut state.tokenizer_studio.creator_corpus_path,
                                )
                                .desired_width(210.0)
                                .hint_text("data/starter_assistant/capybara_train.txt"),
                            );
                            ui.horizontal(|ui| {
                                if ui.button("📂").clicked() {
                                    file_dialog::pick_file(
                                        ui.ctx(),
                                        "tokenizer_studio.corpus",
                                        Some("Select Training Corpus (.txt / .jsonl)"),
                                        &[("Text / JSONL", &["txt", "jsonl", "md"])],
                                    );
                                }
                                let corpora = scan_text_corpora();
                                if !corpora.is_empty() {
                                    egui::ComboBox::from_id_salt("tok_corpus_quick")
                                        .selected_text("Pick")
                                        .width(52.0)
                                        .show_ui(ui, |ui| {
                                            for c in corpora {
                                                if ui
                                                    .selectable_label(
                                                        state.tokenizer_studio.creator_corpus_path
                                                            == c,
                                                        &c,
                                                    )
                                                    .clicked()
                                                {
                                                    state.tokenizer_studio.creator_corpus_path = c;
                                                }
                                            }
                                        });
                                }
                            });
                            ui.end_row();

                            ui.label("Vocab Size");
                            ui.add(
                                TextEdit::singleline(
                                    &mut state.tokenizer_studio.creator_vocab_size,
                                )
                                .desired_width(130.0),
                            );
                            ui.label("");
                            ui.end_row();

                            let auto_slug = slugify_label(&state.tokenizer_studio.creator_label);
                            let auto_vocab = state
                                .tokenizer_studio
                                .creator_vocab_size
                                .trim()
                                .parse::<usize>()
                                .unwrap_or(8192);
                            let suggested_out =
                                format!(".zigma/tokenizers/{auto_slug}_{auto_vocab}.json");

                            ui.label("Output JSON");
                            ui.add(
                                TextEdit::singleline(
                                    &mut state.tokenizer_studio.creator_output_path,
                                )
                                .desired_width(210.0)
                                .hint_text(&suggested_out),
                            );
                            if ui.button("📂").clicked() {
                                file_dialog::pick_file(
                                    ui.ctx(),
                                    "tokenizer_studio.output",
                                    Some("Choose Output Tokenizer JSON"),
                                    &[("JSON", &["json"])],
                                );
                            }
                            ui.end_row();
                        });

                    // Keep the presets on their own full-width row so larger values such
                    // as 16384 / 32768 are never clipped by the narrow creator pane.
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Quick vocab presets:")
                                .small()
                                .color(Color32::GRAY),
                        );
                        for preset in ["2048", "4096", "8192", "16384", "32768"] {
                            if ui
                                .selectable_label(
                                    state.tokenizer_studio.creator_vocab_size == preset,
                                    preset,
                                )
                                .clicked()
                            {
                                state.tokenizer_studio.creator_vocab_size = preset.to_string();
                            }
                        }
                    });
                    ui.add_space(8.0);
                    let parsed_vocab = state
                        .tokenizer_studio
                        .creator_vocab_size
                        .trim()
                        .parse::<usize>()
                        .ok();
                    let vocab_ok = parsed_vocab
                        .is_some_and(|v| (512..=MAX_BINARY_VOCAB).contains(&v));
                    let corpus_ok = !state.tokenizer_studio.creator_corpus_path.trim().is_empty();
                    let can_create = !state.dataset_busy && vocab_ok && corpus_ok;

                    if ui
                        .add_enabled(
                            can_create,
                            egui::Button::new(
                                RichText::new("▶ Train, Label & Register Tokenizer").strong(),
                            ),
                        )
                        .clicked()
                    {
                        if let Some(vocab_size) = parsed_vocab {
                            let corpus =
                                PathBuf::from(state.tokenizer_studio.creator_corpus_path.trim());
                            let out_str = if state
                                .tokenizer_studio
                                .creator_output_path
                                .trim()
                                .is_empty()
                            {
                                let slug = slugify_label(&state.tokenizer_studio.creator_label);
                                format!(".zigma/tokenizers/{slug}_{vocab_size}.json")
                            } else {
                                state.tokenizer_studio.creator_output_path.trim().to_string()
                            };
                            let label = if state.tokenizer_studio.creator_label.trim().is_empty() {
                                format!("BPE {vocab_size}")
                            } else {
                                state.tokenizer_studio.creator_label.trim().to_string()
                            };
                            state.dataset_busy = true;
                            state.tokenizer_studio.pending_created_entry = Some((
                                out_str.clone(),
                                label.clone(),
                                state.tokenizer_studio.creator_domain.clone(),
                                state.tokenizer_studio.creator_notes.clone(),
                            ));
                            state.tokenizer_studio.status_line = format!(
                                "Training BPE-{vocab_size} '{label}' -> {out_str}…"
                            );
                            bridge.send(BridgeCommand::TrainTokenizer {
                                input: corpus,
                                output: PathBuf::from(out_str),
                                vocab_size,
                            });
                        }
                    }
                    if !vocab_ok {
                        ui.label(
                            RichText::new(format!(
                                "Vocab size must be between 512 and {MAX_BINARY_VOCAB}."
                            ))
                            .small()
                            .color(Color32::from_rgb(240, 140, 120)),
                        );
                    }
                    if state.dataset_busy {
                        ui.label(
                            RichText::new("Training tokenizer in background…")
                                .small()
                                .color(Color32::from_rgb(130, 200, 250)),
                        );
                    }
                });

            ui.add_space(8.0);
            draw_live_tester(ui, state);
                });
        });

    // RIGHT PANE: Labeled Tokenizer Library (fills all remaining width & height)
    egui::CentralPanel::default().show(ui, |ui| {
        fill_available_width(ui);
        egui::Frame::group(ui.style())
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "2. Labeled Tokenizer Library ({})",
                            state.tokenizer_studio.registry.entries.len()
                        ))
                        .strong(),
                    );
                    ui.separator();
                    if ui.button("🔄 Rescan Workspace").clicked() {
                        state.tokenizer_studio.registry.scan_workspace(&[
                            PathBuf::from(".zigma/tokenizers"),
                            PathBuf::from("models"),
                            PathBuf::from("data"),
                            PathBuf::from("checkpoints"),
                        ]);
                        let _ = state.tokenizer_studio.registry.save_default();
                        state.tokenizer_studio.status_line = format!(
                            "Scanned workspace: {} labeled tokenizer(s)",
                            state.tokenizer_studio.registry.entries.len()
                        );
                    }
                    if ui.button("➕ Register Existing JSON…").clicked() {
                        file_dialog::pick_file(
                            ui.ctx(),
                            "tokenizer_studio.register_existing",
                            Some("Register Existing tokenizer.json / vocab.json"),
                            &[("Tokenizer JSON", &["json"])],
                        );
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Filter:");
                    for dom in ["all", "general", "vision", "video", "code", "custom"] {
                        if ui
                            .selectable_label(state.tokenizer_studio.filter_domain == dom, dom)
                            .clicked()
                        {
                            state.tokenizer_studio.filter_domain = dom.to_string();
                        }
                    }
                    ui.add(
                        TextEdit::singleline(&mut state.tokenizer_studio.search_query)
                            .desired_width(150.0)
                            .hint_text("search label or path…"),
                    );
                });
                ui.separator();

                let filter_dom = state.tokenizer_studio.filter_domain.clone();
                let query = state
                    .tokenizer_studio
                    .search_query
                    .trim()
                    .to_ascii_lowercase();
                let mut dirty = false;
                let mut remove_path: Option<String> = None;
                let mut apply_train: Option<TokenizerEntry> = None;
                let mut apply_infer: Option<TokenizerEntry> = None;
                let mut apply_all: Option<TokenizerEntry> = None;
                let mut select_test: Option<String> = None;

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        fill_available_width(ui);
                        for entry in &mut state.tokenizer_studio.registry.entries {
                            if filter_dom != "all" && entry.domain != filter_dom {
                                continue;
                            }
                            if !query.is_empty()
                                && !entry.label.to_ascii_lowercase().contains(&query)
                                && !entry.path.to_ascii_lowercase().contains(&query)
                                && !entry.notes.to_ascii_lowercase().contains(&query)
                            {
                                continue;
                            }
                            let is_selected = state.tokenizer_studio.selected_path.as_deref()
                                == Some(entry.path.as_str());
                            let exists = entry.exists_on_disk();

                            egui::Frame::group(ui.style())
                                .fill(if is_selected {
                                    Color32::from_rgb(38, 46, 62)
                                } else {
                                    Color32::from_rgb(26, 29, 36)
                                })
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    fill_available_width(ui);
                                    ui.horizontal_wrapped(|ui| {
                                        let star = if entry.pinned { "★" } else { "☆" };
                                        if ui
                                            .small_button(star)
                                            .on_hover_text("Pin to top of dropdowns")
                                            .clicked()
                                        {
                                            entry.pinned = !entry.pinned;
                                            dirty = true;
                                        }
                                        if ui
                                            .add(
                                                TextEdit::singleline(&mut entry.label)
                                                    .desired_width(175.0),
                                            )
                                            .changed()
                                        {
                                            dirty = true;
                                        }
                                        egui::ComboBox::from_id_salt(format!(
                                            "tok_dom_{}",
                                            entry.path
                                        ))
                                        .selected_text(&entry.domain)
                                        .width(78.0)
                                        .show_ui(
                                            ui,
                                            |ui| {
                                                for dom in TOKENIZER_DOMAINS {
                                                    if ui
                                                        .selectable_value(
                                                            &mut entry.domain,
                                                            dom.to_string(),
                                                            dom,
                                                        )
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                            },
                                        );
                                        let vocab_badge = entry
                                            .vocab_size
                                            .map(|v| format!("vocab {v}"))
                                            .unwrap_or_else(|| "vocab ?".into());
                                        ui.label(
                                            RichText::new(vocab_badge)
                                                .small()
                                                .color(Color32::from_rgb(130, 220, 175)),
                                        );
                                        if let Some(ref sha) = entry.sha256_short {
                                            ui.label(
                                                RichText::new(format!("#{sha}"))
                                                    .small()
                                                    .monospace()
                                                    .color(Color32::GRAY),
                                            );
                                        }
                                        if !exists {
                                            ui.label(
                                                RichText::new("MISSING")
                                                    .small()
                                                    .color(Color32::from_rgb(245, 115, 115)),
                                            );
                                        }
                                    });

                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(&entry.path)
                                                .small()
                                                .monospace()
                                                .color(Color32::from_rgb(175, 185, 200)),
                                        );
                                    });

                                    ui.horizontal_wrapped(|ui| {
                                        if ui
                                            .add(
                                                TextEdit::singleline(&mut entry.notes)
                                                    .desired_width(210.0)
                                                    .hint_text("add notes…"),
                                            )
                                            .changed()
                                        {
                                            dirty = true;
                                        }
                                        if ui.small_button("→ Training").clicked() {
                                            apply_train = Some(entry.clone());
                                        }
                                        if ui.small_button("→ Inference").clicked() {
                                            apply_infer = Some(entry.clone());
                                        }
                                        if ui.small_button("→ All").clicked() {
                                            apply_all = Some(entry.clone());
                                        }
                                        if ui.small_button("🧪 Test").clicked() {
                                            select_test = Some(entry.path.clone());
                                        }
                                        if ui
                                            .small_button("🗑")
                                            .on_hover_text(
                                                "Remove from registry (keeps file on disk)",
                                            )
                                            .clicked()
                                        {
                                            remove_path = Some(entry.path.clone());
                                        }
                                    });
                                });
                            ui.add_space(4.0);
                        }
                    });

                if let Some(path) = remove_path {
                    state.tokenizer_studio.registry.remove_by_path(&path);
                    dirty = true;
                    state.tokenizer_studio.status_line =
                        format!("Removed {path} from registry (file kept on disk)");
                }
                if dirty {
                    state.tokenizer_studio.registry.sort_entries();
                    let _ = state.tokenizer_studio.registry.save_default();
                }
                if let Some(entry) = apply_train {
                    apply_entry_to_training(state, &entry);
                    state.tokenizer_studio.status_line = format!(
                        "Armed '{}' for Training (vocab={})",
                        entry.label, state.training.vocab_size
                    );
                }
                if let Some(entry) = apply_infer {
                    apply_entry_to_inference(state, &entry);
                    state.tokenizer_studio.status_line =
                        format!("Armed '{}' for Inference", entry.label);
                }
                if let Some(entry) = apply_all {
                    apply_entry_to_all(state, &entry);
                    state.tokenizer_studio.status_line = format!(
                        "Armed '{}' across Training, Inference & Datasets (vocab={})",
                        entry.label, state.training.vocab_size
                    );
                }
                if let Some(path) = select_test {
                    state.tokenizer_studio.selected_path = Some(path);
                }
            });
    });
}

fn draw_live_tester(ui: &mut egui::Ui, state: &mut UiState) {
    egui::Frame::group(ui.style())
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.label(RichText::new("3. Live Tokenizer Inspector").strong());
            let active_path = state
                .tokenizer_studio
                .selected_path
                .clone()
                .filter(|p| !p.trim().is_empty())
                .or_else(|| {
                    (!state.training.tokenizer_path.trim().is_empty())
                        .then(|| state.training.tokenizer_path.clone())
                });
            let Some(tok_path) = active_path else {
                ui.label(
                    RichText::new(
                        "Click '🧪 Test' on any tokenizer in the library to inspect encoding.",
                    )
                    .small()
                    .color(Color32::GRAY),
                );
                return;
            };
            ui.label(
                RichText::new(format!("Testing: {tok_path}"))
                    .small()
                    .monospace()
                    .color(Color32::from_rgb(145, 195, 250)),
            );
            ui.add(
                TextEdit::singleline(&mut state.tokenizer_studio.test_prompt)
                    .desired_width(ui.available_width() - 8.0)
                    .hint_text("Type sample text to tokenize…"),
            );
            match load_cached_modular_tokenizer(&tok_path) {
                Ok(tok) => {
                    let ids = tok.encode(&state.tokenizer_studio.test_prompt);
                    let decoded = tok.decode(&ids);
                    ui.label(
                        RichText::new(format!(
                            "Vocab: {} | Tokens: {} | Round-trip match: {}",
                            tok.vocab_size(),
                            ids.len(),
                            decoded == state.tokenizer_studio.test_prompt
                        ))
                        .small()
                        .color(Color32::from_rgb(130, 220, 175)),
                    );
                    let preview_ids: Vec<String> =
                        ids.iter().take(24).map(|id| id.to_string()).collect();
                    ui.label(
                        RichText::new(format!("IDs: [{}]", preview_ids.join(", ")))
                            .small()
                            .monospace(),
                    );
                }
                Err(err) => {
                    ui.label(
                        RichText::new(format!("Load error: {err}"))
                            .small()
                            .color(Color32::from_rgb(245, 120, 120)),
                    );
                }
            }
        });
}

type CachedTokKey = (String, u64, u64);

type CachedTokEntry = (CachedTokKey, std::sync::Arc<ModularTokenizer>);

fn load_cached_modular_tokenizer(
    tok_path: &str,
) -> Result<std::sync::Arc<ModularTokenizer>, String> {
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Option<CachedTokEntry>>> = OnceLock::new();
    let meta = std::fs::metadata(tok_path).ok();
    let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let key = (tok_path.to_string(), len, mtime);
    let cell = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cell.lock() {
        if let Some((cached_key, cached_tok)) = guard.as_ref() {
            if *cached_key == key {
                return Ok(Arc::clone(cached_tok));
            }
        }
    }
    let cfg = TokenizerConfig::new(TokenizerKind::Auto, Some(PathBuf::from(tok_path)));
    let loaded = Arc::new(ModularTokenizer::load(cfg).map_err(|e| e.to_string())?);
    if let Ok(mut guard) = cell.lock() {
        *guard = Some((key, Arc::clone(&loaded)));
    }
    Ok(loaded)
}
