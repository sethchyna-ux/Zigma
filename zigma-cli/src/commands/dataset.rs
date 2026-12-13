use crate::args::Args;
use crate::commands::cli_provided;
use crate::telemetry::format_cli_size;
use clap::ArgMatches;
use std::path::PathBuf;
use zigma_core::training::{
    resolve_converter_tokenizer, BinaryDatasetMeta, CorpusBpeTokenizer, Tokenizer,
};

pub(crate) fn run(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if let Some(ref opt_dir) = args.scan_datasets {
        let dir = opt_dir.clone().unwrap_or_else(|| PathBuf::from("./data"));
        println!("Scanning datasets in {}...", dir.display());
        let datasets = zigma_core::training::dataset::DatasetManager::scan_directory(&dir);
        if datasets.is_empty() {
            println!("No datasets found in {}.", dir.display());
        } else {
            println!(
                "{:<32} {:<20} {:>10} {:>14} {:<18}",
                "FILE NAME", "FORMAT", "SIZE", "EST. TOKENS", "SHA-256"
            );
            println!("{}", "-".repeat(98));
            for d in datasets {
                let size_str = format_cli_size(d.size_bytes);
                let hash_str = d
                    .sha256
                    .as_deref()
                    .map(|h| format!("{}...", h.chars().take(12).collect::<String>()))
                    .unwrap_or_else(|| "-".into());
                println!(
                    "{:<32} {:<20} {:>10} {:>14} {:<18}",
                    d.file_name,
                    d.format.badge_name(),
                    size_str,
                    d.token_count_estimate,
                    hash_str
                );
            }
        }
        return Ok(true);
    }

    if args.train_tokenizer {
        let corpus = args
            .data
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--train-tokenizer requires --data FILE"))?;
        let out = args.tokenizer_out.clone().unwrap_or_else(|| {
            corpus
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("tokenizer.json")
        });
        println!(
            "Training byte-level BPE tokenizer (vocab <= {}) on {}...",
            args.tokenizer_vocab,
            corpus.display()
        );
        let tok =
            CorpusBpeTokenizer::train(corpus, args.tokenizer_vocab).map_err(anyhow::Error::msg)?;
        tok.save(&out).map_err(anyhow::Error::msg)?;
        println!(
            "Saved tokenizer: {} (vocab_size = {})",
            out.display(),
            tok.vocab_size()
        );
        return Ok(true);
    }

    if args.tokenize_data {
        let corpus = args
            .data
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--tokenize-data requires --data FILE"))?;
        let tok_path = args
            .effective_tokenizer_path()
            .ok_or_else(|| anyhow::anyhow!("--tokenize-data requires --tokenizer-path FILE"))?;
        let tok = CorpusBpeTokenizer::from_file(tok_path).map_err(anyhow::Error::msg)?;
        let out = args
            .tokenize_output
            .clone()
            .unwrap_or_else(|| zigma_core::training::corpus_bpe::tokenized_path_for(corpus));
        println!("Tokenizing {} -> {}...", corpus.display(), out.display());
        let report = tok
            .tokenize_to_binary(corpus, &out)
            .map_err(anyhow::Error::msg)?;
        println!(
            "Saved {}: {} tokens ({:.2} bytes/token)",
            out.display(),
            report.tokens,
            report.bytes_per_token()
        );
        return Ok(true);
    }

    if let Some(ref input) = args.tokenize_dataset {
        let output = args.tokenize_output.clone().unwrap_or_else(|| {
            let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset");
            parent.join(format!("{stem}_train.bin"))
        });
        let explicit_strategy =
            cli_provided(matches, "tokenizer").then_some(args.tokenizer.as_str());
        use std::io::Write;
        if let Some(ref worker_url) = args.tokenizer_worker {
            let auth_token = std::env::var("ZIGMA_RPC_TOKEN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    std::env::var("HOME")
                        .ok()
                        .and_then(|h| {
                            std::fs::read_to_string(PathBuf::from(h).join(".zigma/rpc_token")).ok()
                        })
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                });
            println!(
                "Remote pre-tokenizing {} -> {} on worker {}...",
                input.display(),
                output.display(),
                worker_url
            );
            let (stats, device_label) =
                zigma_core::training::dataset::DatasetManager::tokenize_to_bin_remote(
                    input,
                    &output,
                    worker_url,
                    auth_token.as_deref(),
                    args.effective_tokenizer_path(),
                    explicit_strategy,
                    args.vocab_size,
                    |curr, tot| {
                        if tot > 0 {
                            print!(
                                "\rRemote progress: {:.1}% ({} MB)",
                                (curr as f64 / tot as f64) * 100.0,
                                curr / (1024 * 1024)
                            );
                            let _ = std::io::stdout().flush();
                        }
                    },
                )?;
            let skipped_note = if stats.skipped_lines > 0 {
                format!(
                    ", skipped {} empty/unextractable JSONL lines",
                    stats.skipped_lines
                )
            } else {
                String::new()
            };
            println!(
                "\nDone on {device_label}! Wrote {} tokens ({} bytes) in {:.2}s ({:.0} tok/s{skipped_note}).",
                stats.total_tokens,
                stats.output_bytes,
                stats.duration_ms as f64 / 1000.0,
                stats.tok_per_sec
            );
            return Ok(true);
        }

        let tokenizer = resolve_converter_tokenizer(
            args.effective_tokenizer_path(),
            explicit_strategy,
            args.vocab_size,
        )
        .map_err(anyhow::Error::msg)?;
        if let Some(explicit_vocab) = args.vocab_size {
            anyhow::ensure!(
                explicit_vocab >= tokenizer.vocab_size(),
                "--vocab-size ({explicit_vocab}) is smaller than tokenizer '{}' vocabulary ({})",
                tokenizer.identity(),
                tokenizer.vocab_size()
            );
        }
        println!(
            "Pre-tokenizing {} -> {} using {} (vocab_size={})...",
            input.display(),
            output.display(),
            tokenizer.identity(),
            tokenizer.vocab_size()
        );
        let stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
            input,
            &output,
            tokenizer.as_ref(),
            |curr, tot| {
                if tot > 0 {
                    print!(
                        "\rProgress: {:.1}% ({} MB)",
                        (curr as f64 / tot as f64) * 100.0,
                        curr / (1024 * 1024)
                    );
                    let _ = std::io::stdout().flush();
                }
            },
        )?;
        let skipped_note = if stats.skipped_lines > 0 {
            format!(
                ", skipped {} empty/unextractable JSONL lines",
                stats.skipped_lines
            )
        } else {
            String::new()
        };
        println!(
            "\nDone! Wrote {} tokens ({} bytes) in {:.2}s ({:.0} tok/s{skipped_note}).",
            stats.total_tokens,
            stats.output_bytes,
            stats.duration_ms as f64 / 1000.0,
            stats.tok_per_sec
        );
        return Ok(true);
    }

    if let Some(ref input) = args.split_dataset {
        let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("corpus");
        let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("txt");
        let train_out = parent.join(format!("{stem}_train.{ext}"));
        let val_out = parent.join(format!("{stem}_val.{ext}"));
        println!(
            "Splitting {} -> {} and {} (ratio {:.2})...",
            input.display(),
            train_out.display(),
            val_out.display(),
            args.split_ratio
        );
        let stats = zigma_core::training::dataset::DatasetManager::split_corpus(
            input,
            &train_out,
            &val_out,
            args.split_ratio,
        )?;
        println!(
            "Done! Train: {} records ({} bytes) | Val: {} records ({} bytes)",
            stats.train_records, stats.train_bytes, stats.val_records, stats.val_bytes
        );
        return Ok(true);
    }

    if let Some(ref input) = args.extract_jsonl {
        let output = args.extract_output.clone().unwrap_or_else(|| {
            let parent = input.parent().unwrap_or_else(|| std::path::Path::new("."));
            let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
            parent.join(format!("{stem}_clean.txt"))
        });
        println!(
            "Extracting text from JSONL {} -> {}...",
            input.display(),
            output.display()
        );
        let stats =
            zigma_core::training::dataset::DatasetManager::extract_jsonl_to_text(input, &output)?;
        println!(
            "Done! Extracted {} records ({} bytes clean text, {} skipped).",
            stats.records_extracted, stats.output_bytes, stats.lines_skipped
        );
        return Ok(true);
    }

    if let Some(ref input) = args.validate_dataset {
        let meta = BinaryDatasetMeta::load_for(input).map_err(anyhow::Error::msg)?;
        let vocab_size = match (args.vocab_size, meta.as_ref()) {
            (Some(explicit), Some(sidecar)) => {
                anyhow::ensure!(
                    explicit >= sidecar.vocab_size,
                    "--vocab-size ({explicit}) is smaller than {} metadata vocab_size ({})",
                    BinaryDatasetMeta::meta_path_for(input).display(),
                    sidecar.vocab_size
                );
                if explicit > sidecar.vocab_size {
                    eprintln!(
                        "Note: validating {} against --vocab-size {explicit} (sidecar {} records vocab_size={}, tokenizer='{}').",
                        input.display(),
                        BinaryDatasetMeta::meta_path_for(input).display(),
                        sidecar.vocab_size,
                        sidecar.tokenizer_id
                    );
                }
                explicit
            }
            (Some(explicit), None) => explicit,
            (None, Some(sidecar)) => {
                println!(
                    "Detected dataset metadata sidecar ({}): tokenizer='{}', vocab_size={}",
                    BinaryDatasetMeta::meta_path_for(input).display(),
                    sidecar.tokenizer_id,
                    sidecar.vocab_size
                );
                sidecar.vocab_size
            }
            (None, None) => {
                anyhow::bail!(
                    "Binary dataset {} has no metadata sidecar ({}); pass --vocab-size N explicitly",
                    input.display(),
                    BinaryDatasetMeta::meta_path_for(input).display()
                );
            }
        };
        println!(
            "Validating binary dataset {} against vocab size {}...",
            input.display(),
            vocab_size
        );
        let stats =
            zigma_core::training::dataset::DatasetManager::validate_binary(input, vocab_size)?;
        if stats.is_valid {
            println!(
                "VALID! {} tokens, min_token_id={}, max_token_id={}, vocab_size={}",
                stats.total_tokens, stats.min_token, stats.max_token, stats.vocab_size
            );
        } else {
            eprintln!(
                "INVALID! {}",
                stats.error.as_deref().unwrap_or("Unknown error")
            );
            std::process::exit(1);
        }
        return Ok(true);
    }

    Ok(false)
}
