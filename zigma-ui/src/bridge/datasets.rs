use super::UiEvent;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::mpsc;
use zigma_core::training::{
    resolve_converter_tokenizer, CorpusBpeTokenizer, DatasetManager, ModularTokenizer, Tokenizer,
    TokenizerConfig, TokenizerKind,
};

pub(super) fn handle_scan_datasets(dir: PathBuf, tx: &mpsc::Sender<UiEvent>) {
    let datasets = zigma_core::training::dataset::DatasetManager::scan_directory(&dir);
    let _ = tx.send(UiEvent::Datasets(datasets));
}

pub(super) fn handle_import_dataset(
    source: PathBuf,
    catalog_dir: PathBuf,
    label: String,
    tokenizer_strategy: String,
    tokenizer_path: Option<PathBuf>,
    tx: mpsc::Sender<UiEvent>,
) {
    let outcome = (|| -> Result<String, String> {
        let kind = TokenizerKind::from_str(&tokenizer_strategy)?;
        let tokenizer = ModularTokenizer::load(TokenizerConfig::new(kind, tokenizer_path.clone()))?;
        let tx_progress = tx.clone();
        let result = DatasetManager::import_and_tokenize(
            &source,
            &catalog_dir,
            &label,
            &tokenizer_strategy,
            &tokenizer,
            tokenizer_path.as_deref(),
            move |current, total| {
                let _ = tx_progress.send(UiEvent::DatasetOperationProgress {
                    task: "Importing and tokenizing".into(),
                    current,
                    total,
                });
            },
        )
        .map_err(|error| error.to_string())?;
        Ok(format!(
            "Imported '{}' with verified SHA-256 and {} tokens via {} -> {}",
            result.manifest.label,
            result.manifest.token_count,
            tokenizer.identity(),
            result.dataset_dir.display()
        ))
    })();

    match outcome {
        Ok(message) => {
            let _ = tx.send(UiEvent::DatasetOperationFinished(message));
            let datasets = DatasetManager::scan_directory(&catalog_dir);
            let _ = tx.send(UiEvent::Datasets(datasets));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Dataset import failed: {error}"
            )));
        }
    }
}

pub(super) fn handle_tokenize_dataset(
    input: PathBuf,
    output: PathBuf,
    tokenizer_path: Option<PathBuf>,
    vocab_size: usize,
    worker_endpoint: Option<String>,
    tx: mpsc::Sender<UiEvent>,
) {
    let outcome = (|| -> Result<String, String> {
        if let Some(endpoint) = worker_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let auth_token = crate::rpc_token::get();
            let tx_prog = tx.clone();
            let ep_label = endpoint.to_string();
            let (stats, device_label) =
                zigma_core::training::dataset::DatasetManager::tokenize_to_bin_remote(
                    &input,
                    &output,
                    endpoint,
                    auth_token.as_deref(),
                    tokenizer_path.as_deref(),
                    None,
                    Some(vocab_size),
                    move |curr, tot| {
                        let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                            task: format!("Remote tokenizing via {ep_label}"),
                            current: curr,
                            total: tot,
                        });
                    },
                )
                .map_err(|err| err.to_string())?;
            let skipped_note = if stats.skipped_lines > 0 {
                format!(", skipped {} lines", stats.skipped_lines)
            } else {
                String::new()
            };
            return Ok(format!(
                "Remote tokenized {} tokens on {} ({:.2}s, {:.0} tok/s{skipped_note}) -> {}",
                stats.total_tokens,
                device_label,
                stats.duration_ms as f64 / 1000.0,
                stats.tok_per_sec,
                output.display()
            ));
        }

        let tokenizer =
            resolve_converter_tokenizer(tokenizer_path.as_deref(), None, Some(vocab_size))?;
        if vocab_size < tokenizer.vocab_size() {
            return Err(format!(
                "Configured vocab_size ({vocab_size}) is smaller than tokenizer '{}' vocabulary ({})",
                tokenizer.identity(),
                tokenizer.vocab_size()
            ));
        }
        let tx_prog = tx.clone();
        let stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
            &input,
            &output,
            tokenizer.as_ref(),
            move |curr, tot| {
                let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                    task: "Tokenizing".into(),
                    current: curr,
                    total: tot,
                });
            },
        )
        .map_err(|err| err.to_string())?;
        let skipped_note = if stats.skipped_lines > 0 {
            format!(", skipped {} lines", stats.skipped_lines)
        } else {
            String::new()
        };
        Ok(format!(
            "Tokenized {} tokens via {} ({:.2}s, {:.0} tok/s{skipped_note}) -> {}",
            stats.total_tokens,
            tokenizer.identity(),
            stats.duration_ms as f64 / 1000.0,
            stats.tok_per_sec,
            output.display()
        ))
    })();
    match outcome {
        Ok(msg) => {
            let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
            if let Some(parent) = output.parent() {
                let datasets =
                    zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                let _ = tx.send(UiEvent::Datasets(datasets));
            }
        }
        Err(err) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Tokenize failed: {err}"
            )));
        }
    }
}

pub(super) fn handle_train_tokenizer(
    input: PathBuf,
    output: PathBuf,
    vocab_size: usize,
    tx: mpsc::Sender<UiEvent>,
) {
    let outcome = (|| -> Result<String, String> {
        if !input.is_file() {
            return Err(format!(
                "Tokenizer training corpus not found: {}",
                input.display()
            ));
        }
        if input == output {
            return Err("Tokenizer JSON output must be different from the training corpus".into());
        }
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "Failed to create tokenizer output directory {}: {error}",
                    parent.display()
                )
            })?;
        }

        let _ = tx.send(UiEvent::DatasetOperationProgress {
            task: format!("Training BPE-{vocab_size} tokenizer"),
            current: 0,
            total: 1,
        });
        let tokenizer = CorpusBpeTokenizer::train(&input, vocab_size)?;
        tokenizer.save(&output)?;

        // Reload the artifact before reporting success so the UI never presents
        // an unreadable or incomplete tokenizer.json as ready for training.
        let reloaded = CorpusBpeTokenizer::from_file(&output)?;
        if reloaded.vocab_size() != tokenizer.vocab_size() {
            return Err(format!(
                "Tokenizer round-trip changed vocabulary size (trained {}, saved {})",
                tokenizer.vocab_size(),
                reloaded.vocab_size()
            ));
        }
        let _ = tx.send(UiEvent::DatasetOperationProgress {
            task: "Tokenizer JSON verified".into(),
            current: 1,
            total: 1,
        });
        Ok(format!(
            "Trained and verified {} (vocab={}) from {}",
            output.display(),
            reloaded.vocab_size(),
            input.display()
        ))
    })();

    match outcome {
        Ok(message) => {
            let _ = tx.send(UiEvent::DatasetOperationFinished(message));
            if let Some(parent) = output.parent() {
                let _ = tx.send(UiEvent::Datasets(DatasetManager::scan_directory(parent)));
            }
        }
        Err(error) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Tokenizer training failed: {error}"
            )));
        }
    }
}

pub(super) fn handle_split_dataset(
    input: PathBuf,
    train_output: PathBuf,
    val_output: PathBuf,
    val_fraction: f64,
    tx: &mpsc::Sender<UiEvent>,
) {
    match zigma_core::training::dataset::DatasetManager::split_corpus(
        &input,
        &train_output,
        &val_output,
        1.0 - val_fraction,
    ) {
        Ok(stats) => {
            let msg = format!(
                "Split dataset: {} train records ({:.1} KB), {} val records ({:.1} KB)",
                stats.train_records,
                stats.train_bytes as f64 / 1024.0,
                stats.val_records,
                stats.val_bytes as f64 / 1024.0
            );
            let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
            if let Some(parent) = train_output.parent() {
                let datasets =
                    zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                let _ = tx.send(UiEvent::Datasets(datasets));
            }
        }
        Err(err) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Split failed: {err}"
            )));
        }
    }
}

pub(super) fn handle_split_paragraphs(
    input: PathBuf,
    destination: PathBuf,
    val_fraction: f64,
    tx: &mpsc::Sender<UiEvent>,
) {
    match zigma_core::training::dataset::DatasetManager::split_corpus_paragraphs(
        &input,
        &destination,
        val_fraction,
    ) {
        Ok(stats) => {
            let msg = format!(
                "Paragraph split complete: {} unique paragraphs ({} duplicates deduped). Train: {} paragraphs ({:.1} KB), Val: {} paragraphs ({:.1} KB) -> manifest.json",
                stats.unique_paragraphs,
                stats.duplicate_paragraphs,
                stats.train_paragraphs,
                stats.train_bytes as f64 / 1024.0,
                stats.val_paragraphs,
                stats.val_bytes as f64 / 1024.0
            );
            let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
            let datasets =
                zigma_core::training::dataset::DatasetManager::scan_directory(&destination);
            let _ = tx.send(UiEvent::Datasets(datasets));
        }
        Err(err) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Paragraph split failed: {err}"
            )));
        }
    }
}

pub(super) fn handle_extract_jsonl(input: PathBuf, output: PathBuf, tx: mpsc::Sender<UiEvent>) {
    std::thread::spawn(move || {
        let tx_prog = tx.clone();
        match zigma_core::training::dataset::DatasetManager::extract_jsonl_to_text_with_progress(
            &input,
            &output,
            move |curr, tot| {
                let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                    task: "Extracting JSON/JSONL".into(),
                    current: curr,
                    total: tot,
                });
            },
        ) {
            Ok(stats) => {
                let msg = format!(
                    "Extracted {} records ({:.1} KB clean text, {} skipped) -> {}",
                    stats.records_extracted,
                    stats.output_bytes as f64 / 1024.0,
                    stats.lines_skipped,
                    output.display()
                );
                let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                if let Some(parent) = output.parent() {
                    let datasets =
                        zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                    let _ = tx.send(UiEvent::Datasets(datasets));
                }
            }
            Err(err) => {
                let _ = tx.send(UiEvent::DatasetOperationError(format!(
                    "Extract failed: {err}"
                )));
            }
        }
    });
}

fn looks_like_plain_utf8_text(sample: &[u8]) -> bool {
    if sample.len() < 32 || sample.contains(&0u8) {
        return false;
    }
    let text = match std::str::from_utf8(sample) {
        Ok(s) => s,
        Err(err) if err.error_len().is_none() => {
            match std::str::from_utf8(&sample[..err.valid_up_to()]) {
                Ok(s) => s,
                Err(_) => return false,
            }
        }
        Err(_) => return false,
    };
    let mut total_chars = 0usize;
    let mut printable_chars = 0usize;
    let mut whitespace_chars = 0usize;
    for ch in text.chars() {
        total_chars += 1;
        if matches!(ch, ' ' | '\n' | '\r' | '\t') {
            whitespace_chars += 1;
            printable_chars += 1;
        } else if !ch.is_control() {
            printable_chars += 1;
        }
    }
    total_chars >= 16 && whitespace_chars > 0 && printable_chars * 100 >= total_chars * 98
}

fn validate_binary_dataset_preflight(path: &Path) -> Result<(), String> {
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string());

    let ext = path.extension().and_then(|e| e.to_str());
    if !ext.is_some_and(|e| e.eq_ignore_ascii_case("bin")) {
        let got = ext
            .map(|e| format!("'.{e}'"))
            .unwrap_or_else(|| "a file with no extension".into());
        return Err(format!(
            "Binary validation rejected '{display_name}': expected a pre-tokenized .bin file, got {got} (tokenize text/JSONL corpora first using 'Tokenize to .bin')."
        ));
    }

    let meta = std::fs::metadata(path)
        .map_err(|err| format!("Binary validation cannot read '{display_name}': {err}"))?;
    if !meta.is_file() {
        return Err(format!(
            "Binary validation rejected '{display_name}': path is not a regular file."
        ));
    }
    if meta.len() == 0 {
        return Err(format!(
            "Binary validation rejected '{display_name}': file is empty (0 bytes)."
        ));
    }

    let mut file = std::fs::File::open(path)
        .map_err(|err| format!("Binary validation cannot open '{display_name}': {err}"))?;
    let mut buf = [0u8; 4096];
    let n = file
        .read(&mut buf)
        .map_err(|err| format!("Binary validation read error for '{display_name}': {err}"))?;
    if looks_like_plain_utf8_text(&buf[..n]) {
        return Err(format!(
            "Binary validation rejected '{display_name}': file content appears to be plain UTF-8 text rather than a little-endian u16 binary token stream."
        ));
    }

    Ok(())
}

pub(super) fn handle_validate_dataset(
    path: PathBuf,
    vocab_size: usize,
    tx: &mpsc::Sender<UiEvent>,
) {
    if let Err(err) = validate_binary_dataset_preflight(&path) {
        let _ = tx.send(UiEvent::DatasetOperationError(err));
        return;
    }

    match zigma_core::training::dataset::DatasetManager::validate_binary(&path, vocab_size) {
        Ok(stats) => {
            if stats.is_valid {
                let msg = format!(
                    "Binary dataset verified: {} tokens, IDs [min={}, max={}], vocab bound {}",
                    stats.total_tokens, stats.min_token, stats.max_token, stats.vocab_size
                );
                let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
            } else {
                let err = stats
                    .error
                    .unwrap_or_else(|| "Unknown validation error".into());
                let _ = tx.send(UiEvent::DatasetOperationError(err));
            }
        }
        Err(err) => {
            let _ = tx.send(UiEvent::DatasetOperationError(format!(
                "Validation read error: {err}"
            )));
        }
    }
}

pub(super) fn handle_build_bpe_8k_dataset(
    train_input: PathBuf,
    train_output: PathBuf,
    val_input: Option<PathBuf>,
    val_output: Option<PathBuf>,
    tokenizer_path: PathBuf,
    vocab_size: usize,
    tx: mpsc::Sender<UiEvent>,
) {
    let outcome = (|| -> Result<String, String> {
        if !train_input.is_file() {
            return Err(format!(
                "Training corpus not found: {}",
                train_input.display()
            ));
        }
        if let Some(parent) = tokenizer_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create tokenizer directory {}: {e}",
                        parent.display()
                    )
                })?;
            }
        }
        let _ = tx.send(UiEvent::DatasetOperationProgress {
            task: format!("Training BPE-{vocab_size} tokenizer"),
            current: 0,
            total: 1,
        });
        let corpus_tok = CorpusBpeTokenizer::train(&train_input, vocab_size)?;
        corpus_tok.save(&tokenizer_path)?;
        let tokenizer =
            resolve_converter_tokenizer(Some(&tokenizer_path), Some("bpe"), Some(vocab_size))?;

        let tx_prog = tx.clone();
        let train_stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
            &train_input,
            &train_output,
            tokenizer.as_ref(),
            move |curr, tot| {
                let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                    task: "Tokenizing train.bin".into(),
                    current: curr,
                    total: tot,
                });
            },
        )
        .map_err(|e| format!("Tokenize train.bin failed: {e}"))?;

        let mut summary = format!(
            "Trained {} (vocab={}) -> {} & built train.bin ({} tokens{})",
            tokenizer.identity(),
            tokenizer.vocab_size(),
            tokenizer_path.display(),
            train_stats.total_tokens,
            if train_stats.skipped_lines > 0 {
                format!(", skipped {} lines", train_stats.skipped_lines)
            } else {
                String::new()
            }
        );
        if let (Some(v_in), Some(v_out)) = (val_input, val_output) {
            if v_in.is_file() {
                let val_name = v_out
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("validation.bin")
                    .to_string();
                let val_name_for_progress = val_name.clone();
                let val_name_for_error = val_name.clone();
                let tx_val = tx.clone();
                let val_stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
                    &v_in,
                    &v_out,
                    tokenizer.as_ref(),
                    move |curr, tot| {
                        let _ = tx_val.send(UiEvent::DatasetOperationProgress {
                            task: format!("Tokenizing {val_name_for_progress}"),
                            current: curr,
                            total: tot,
                        });
                    },
                )
                .map_err(|e| format!("Tokenize {val_name_for_error} failed: {e}"))?;
                summary.push_str(&format!(
                    " + {val_name} ({} tokens)",
                    val_stats.total_tokens
                ));
            }
        }
        Ok(summary)
    })();
    match outcome {
        Ok(summary) => {
            let _ = tx.send(UiEvent::DatasetOperationFinished(summary));
            if let Some(parent) = train_output.parent() {
                let datasets =
                    zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                let _ = tx.send(UiEvent::Datasets(datasets));
            }
        }
        Err(err) => {
            let _ = tx.send(UiEvent::DatasetOperationError(err));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_tokenizer_handler_writes_and_verifies_json() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "zigma-ui-tokenizer-test-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = dir.join("train.txt");
        let output = dir.join("tokenizer.json");
        std::fs::write(
            &corpus,
            "the quick brown fox jumps over the lazy dog. ".repeat(300),
        )
        .unwrap();

        let (tx, rx) = mpsc::channel();
        handle_train_tokenizer(corpus, output.clone(), 512, tx);

        let events: Vec<UiEvent> = rx.try_iter().collect();
        assert!(output.is_file());
        let tokenizer = CorpusBpeTokenizer::from_file(&output).unwrap();
        assert!(
            tokenizer.vocab_size() > 256 && tokenizer.vocab_size() <= 512,
            "trained vocab size {} is outside the requested range",
            tokenizer.vocab_size()
        );
        assert!(!tokenizer
            .encode_ids("the quick brown fox")
            .unwrap()
            .is_empty());
        assert!(events.iter().any(|event| matches!(
            event,
            UiEvent::DatasetOperationFinished(message)
                if message.contains("verified") && message.contains("tokenizer.json")
        )));
        assert!(!events
            .iter()
            .any(|event| matches!(event, UiEvent::DatasetOperationError(_))));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn validate_dataset_rejects_plain_text_and_non_bin_files() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "zigma-ui-bin-validate-test-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Even-length ASCII text (previously falsely passed u16 range check under vocab 50257)
        let txt_path = dir.join("multitrain-new.source.txt");
        std::fs::write(
            &txt_path,
            "The quick brown fox jumps over the lazy dog.\nSecond line of plain text.\n",
        )
        .unwrap();

        let (tx, rx) = mpsc::channel();
        handle_validate_dataset(txt_path, 50257, &tx);
        let events: Vec<UiEvent> = rx.try_iter().collect();
        assert!(
            events.iter().any(|e| matches!(
                e,
                UiEvent::DatasetOperationError(msg)
                    if msg.contains("expected a pre-tokenized .bin file") && msg.contains(".txt")
            )),
            "expected DatasetOperationError rejecting .txt file, got: {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, UiEvent::DatasetOperationFinished(_))),
            "plain .txt file must never be reported as verified binary dataset"
        );

        // Plain UTF-8 text disguised with a .bin extension must also be rejected
        let disguised_bin = dir.join("disguised.bin");
        std::fs::write(
            &disguised_bin,
            "{\"prompt\": \"hello world\", \"response\": \"this is plain jsonl text\"}\n",
        )
        .unwrap();
        let (tx2, rx2) = mpsc::channel();
        handle_validate_dataset(disguised_bin, 50257, &tx2);
        let events2: Vec<UiEvent> = rx2.try_iter().collect();
        assert!(
            events2.iter().any(|e| matches!(
                e,
                UiEvent::DatasetOperationError(msg) if msg.contains("plain UTF-8 text")
            )),
            "expected plain UTF-8 text disguised as .bin to be rejected, got: {events2:?}"
        );

        // Valid little-endian u16 binary token stream must still succeed
        let valid_bin = dir.join("tokens.bin");
        let tokens: [u16; 8] = [1, 42, 128, 512, 1024, 2048, 4096, 8191];
        let mut raw = Vec::with_capacity(tokens.len() * 2);
        for tok in tokens {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        std::fs::write(&valid_bin, &raw).unwrap();
        let (tx3, rx3) = mpsc::channel();
        handle_validate_dataset(valid_bin, 8192, &tx3);
        let events3: Vec<UiEvent> = rx3.try_iter().collect();
        assert!(
            events3.iter().any(|e| matches!(
                e,
                UiEvent::DatasetOperationFinished(msg) if msg.contains("Binary dataset verified")
            )),
            "expected valid .bin token stream to pass validation, got: {events3:?}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }
}
