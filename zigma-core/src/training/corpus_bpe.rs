//! Byte-level BPE trained on the project corpus.
//!
//! The GPT-2 tokenizer that ships with the inference path has a 50k vocabulary
//! whose embedding tables would dominate a 50M model. This module trains a
//! smaller byte-level BPE from the training corpus itself, and writes the
//! corpus as `u16` token ids so the existing [`BinaryTokenStream`] can stream it.
//!
//! [`BinaryTokenStream`]: super::dataset::BinaryTokenStream

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::Tokenizer as HfTokenizer;

use super::tokenizer::Tokenizer;

/// Token ids are stored as little-endian `u16` so the binary corpus stays half
/// the size of a `u32` file; that caps the usable vocabulary.
pub const MAX_BINARY_VOCAB: usize = u16::MAX as usize + 1;

/// Compression applied to the corpus by [`CorpusBpeTokenizer::tokenize_to_binary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenizeReport {
    pub tokens: u64,
    pub bytes: u64,
}

impl TokenizeReport {
    /// Corpus bytes per token: 1.0 means no compression.
    pub fn bytes_per_token(&self) -> f64 {
        if self.tokens == 0 {
            0.0
        } else {
            self.bytes as f64 / self.tokens as f64
        }
    }
}

/// A byte-level BPE tokenizer trained from a corpus and persisted as
/// HuggingFace `tokenizer.json`.
pub struct CorpusBpeTokenizer {
    inner: HfTokenizer,
    artifact_sha256: String,
}

impl CorpusBpeTokenizer {
    /// Trains a byte-level BPE with `vocab_size` entries on `corpus`.
    ///
    /// Training streams the file, so the corpus does not have to fit in memory.
    pub fn train(corpus: &Path, vocab_size: usize) -> Result<Self, String> {
        if vocab_size < 512 {
            return Err("BPE vocabulary must be at least 512 tokens".into());
        }
        if vocab_size > MAX_BINARY_VOCAB {
            return Err(format!(
                "BPE vocabulary {vocab_size} exceeds the {MAX_BINARY_VOCAB} token limit of u16 corpora"
            ));
        }
        let mut tokenizer = HfTokenizer::new(BPE::default());
        tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));

        let mut trainer: tokenizers::models::TrainerWrapper = BpeTrainerBuilder::new()
            .show_progress(true)
            .min_frequency(2)
            .vocab_size(vocab_size)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .build()
            .into();
        tokenizer
            .train_from_files(&mut trainer, vec![corpus.to_string_lossy().into_owned()])
            .map_err(|e| format!("BPE training failed: {e}"))?;
        let serialized = tokenizer
            .to_string(false)
            .map_err(|e| format!("Failed to serialize trained tokenizer: {e}"))?;
        let artifact_sha256 = format!("sha256:{:x}", Sha256::digest(serialized.as_bytes()));
        Ok(Self {
            inner: tokenizer,
            artifact_sha256,
        })
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read tokenizer {}: {e}", path.as_ref().display()))?;
        let artifact_sha256 = format!("sha256:{:x}", Sha256::digest(&bytes));
        let inner = HfTokenizer::from_bytes(&bytes)
            .map_err(|e| format!("Failed to load tokenizer {}: {e}", path.as_ref().display()))?;
        Ok(Self {
            inner,
            artifact_sha256,
        })
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        self.inner
            .save(path.as_ref(), false)
            .map_err(|e| format!("Failed to save tokenizer {}: {e}", path.as_ref().display()))
    }

    /// Rewrites `corpus` as `u16` token ids for `BinaryTokenStream`.
    ///
    /// The file is tokenized in chunks, flushing only at byte-level BPE
    /// pre-token boundaries. The trailing segment is retained so merges cannot
    /// be lost at an I/O chunk boundary.
    pub fn tokenize_to_binary(
        &self,
        corpus: &Path,
        output: &Path,
    ) -> Result<TokenizeReport, String> {
        const CHUNK: usize = 8 * 1024 * 1024;

        if corpus == output {
            return Err(
                "Source corpus and destination binary output paths must be distinct".into(),
            );
        }

        let corpus_meta = std::fs::metadata(corpus)
            .map_err(|e| format!("Failed to read metadata of {}: {e}", corpus.display()))?;
        if corpus_meta.len() == 0 {
            return Err(format!(
                "Corpus {} is empty (0 bytes); refusing to create empty binary dataset",
                corpus.display()
            ));
        }

        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        let mut input = BufReader::new(
            File::open(corpus).map_err(|e| format!("Failed to open {}: {e}", corpus.display()))?,
        );
        let out_name = output
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.bin");
        let temp = parent.join(format!(".{out_name}.{}.tmp", uuid::Uuid::new_v4()));

        let write_result: Result<(u64, u64, String), String> = (|| {
            let mut writer = BufWriter::new(
                File::create(&temp)
                    .map_err(|e| format!("Failed to create {}: {e}", temp.display()))?,
            );

            let mut tokens: u64 = 0;
            let mut bytes: u64 = 0;
            let mut bin_hasher = Sha256::new();
            let mut chunk = vec![0u8; CHUNK];
            let mut carry: Vec<u8> = Vec::new();
            let mut write_text = |text: &str| -> Result<(), String> {
                for id in self.encode_ids(text)? {
                    let le = (id as u16).to_le_bytes();
                    writer
                        .write_all(&le)
                        .map_err(|e| format!("Failed to write tokens: {e}"))?;
                    bin_hasher.update(le);
                    tokens += 1;
                }
                Ok(())
            };
            loop {
                let read = input
                    .read(&mut chunk)
                    .map_err(|e| format!("Failed to read corpus: {e}"))?;
                if read == 0 {
                    break;
                }
                carry.extend_from_slice(&chunk[..read]);
                bytes += read as u64;
                // Keep the trailing partial UTF-8 sequence for the next chunk.
                let utf8_split = match std::str::from_utf8(&carry) {
                    Ok(_) => carry.len(),
                    Err(error) if error.error_len().is_none() => error.valid_up_to(),
                    Err(error) => {
                        return Err(format!(
                            "Corpus is not valid UTF-8 at byte {} of {}",
                            bytes - carry.len() as u64 + error.valid_up_to() as u64,
                            corpus.display()
                        ))
                    }
                };
                if utf8_split == 0 {
                    continue;
                }
                let valid_text =
                    std::str::from_utf8(&carry[..utf8_split]).map_err(|e| e.to_string())?;
                let safe_split = valid_text
                    .char_indices()
                    .filter_map(|(idx, ch)| {
                        if idx > 0
                            && ch.is_whitespace()
                            && !valid_text[..idx]
                                .chars()
                                .next_back()
                                .unwrap()
                                .is_whitespace()
                        {
                            Some(idx)
                        } else {
                            None
                        }
                    })
                    .next_back()
                    .unwrap_or(0);
                if safe_split == 0 {
                    continue;
                }
                write_text(&valid_text[..safe_split])?;
                carry.drain(..safe_split);
            }
            if !carry.is_empty() {
                let text = std::str::from_utf8(&carry)
                    .map_err(|e| format!("Corpus ends with an incomplete UTF-8 sequence: {e}"))?;
                write_text(text)?;
            }

            if tokens == 0 {
                return Err(format!(
                    "Tokenization of {} produced zero tokens; refusing to create empty binary dataset",
                    corpus.display()
                ));
            }

            writer
                .flush()
                .map_err(|e| format!("Failed to flush token file: {e}"))?;
            let handle = writer
                .into_inner()
                .map_err(|e| format!("Failed to finish token file writer: {}", e.error()))?;
            handle
                .sync_all()
                .map_err(|e| format!("Failed to sync token file {}: {e}", temp.display()))?;
            Ok((tokens, bytes, format!("sha256:{:x}", bin_hasher.finalize())))
        })();

        let (tokens, bytes, bin_sha256) = match write_result {
            Ok(ok) => ok,
            Err(err) => {
                let _ = std::fs::remove_file(&temp);
                return Err(err);
            }
        };

        if let Err(e) = std::fs::rename(&temp, output) {
            let _ = std::fs::remove_file(&temp);
            return Err(format!(
                "Failed to move {} into place at {}: {e}",
                temp.display(),
                output.display()
            ));
        }
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        let meta = super::dataset::BinaryDatasetMeta {
            version: 1,
            vocab_size: self.vocab_size(),
            tokenizer_id: self.identity(),
            tokenizer_kind: self.kind().to_string(),
            token_count: tokens,
            bin_sha256,
        };
        super::dataset::BinaryDatasetMeta::write_atomic(output, &meta)
            .map_err(|e| format!("Failed to write binary metadata sidecar: {e}"))?;
        Ok(TokenizeReport { tokens, bytes })
    }
}

impl Tokenizer for CorpusBpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_ids(text).unwrap_or_default()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner
            .decode(tokens, false)
            .unwrap_or_else(|_| String::new())
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn kind(&self) -> &'static str {
        "corpus-bpe"
    }

    fn identity(&self) -> String {
        format!("hf:{}:{}", self.artifact_sha256, self.vocab_size())
    }

    fn encode_checked(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_ids(text)
    }
}

impl CorpusBpeTokenizer {
    /// Fallible encode used by the corpus writer so tokenization errors are not
    /// silently turned into empty batches.
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>, String> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("Failed to encode text: {e}"))?;
        let ids = encoding.get_ids();
        if let Some(id) = ids.iter().find(|id| **id as usize >= MAX_BINARY_VOCAB) {
            return Err(format!(
                "Token id {id} exceeds the u16 corpus limit; retrain with a smaller vocabulary"
            ));
        }
        Ok(ids.to_vec())
    }
}

/// Path helper: the default sidecar name for a corpus's token file.
pub fn tokenized_path_for(corpus: &Path) -> PathBuf {
    corpus.with_extension("bin")
}

/// Path helper: the default tokenizer artefact name.
pub fn tokenizer_path_for(name: &str) -> PathBuf {
    PathBuf::from("data").join(format!("{name}.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_corpus(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("zigma-bpe-{name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corpus.txt");
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(200)
            + &"pack my box with five dozen liquor jugs. ".repeat(200);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn trains_round_trips_and_compresses() {
        let corpus = write_corpus("train");
        let tokenizer = CorpusBpeTokenizer::train(&corpus, 600).expect("train");
        let vocab = tokenizer.vocab_size();
        assert!(vocab <= 600 && vocab > 256, "vocabulary {vocab}");

        let sample = "the quick brown fox jumps over the lazy dog";
        let ids = tokenizer.encode_ids(sample).expect("encode");
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|id| (*id as usize) < vocab));
        let decoded = tokenizer.decode(&ids);
        assert_eq!(decoded, sample);
        let unseen = "λ 日本語 🦊\n\t";
        assert_eq!(
            tokenizer.decode(&tokenizer.encode_ids(unseen).unwrap()),
            unseen
        );

        // A repeated English corpus must compress well below one token per byte.
        let text = std::fs::read_to_string(&corpus).unwrap();
        let tokens = tokenizer.encode_ids(&text).unwrap().len();
        assert!(
            tokens * 2 < text.len(),
            "{tokens} tokens for {} bytes is not compressing",
            text.len()
        );

        std::fs::remove_dir_all(corpus.parent().unwrap()).ok();
    }

    #[test]
    fn tokenized_corpus_is_readable_by_the_binary_stream() {
        use crate::training::dataset::{BinaryTokenStream, TokenStream};

        let corpus = write_corpus("binary");
        let tokenizer = CorpusBpeTokenizer::train(&corpus, 512).expect("train");
        let vocab = tokenizer.vocab_size();
        let output = corpus.with_extension("bin");
        let report = tokenizer
            .tokenize_to_binary(&corpus, &output)
            .expect("tokenize");
        assert!(report.tokens > 0);
        assert_eq!(
            std::fs::metadata(&output).unwrap().len(),
            report.tokens * 2,
            "binary corpus must be u16 per token"
        );
        assert!(report.bytes_per_token() > 1.0);

        let mut stream = BinaryTokenStream::open(&output, vocab).expect("open binary corpus");
        let (inputs, targets) = stream.next_batch(64).expect("batch");
        assert_eq!(inputs.len(), 64);
        assert_eq!(targets.len(), 64);
        assert!(inputs.iter().all(|id| (*id as usize) < vocab));

        std::fs::remove_dir_all(corpus.parent().unwrap()).ok();
    }

    #[test]
    fn build_bpe8k_bins_from_env() {
        let Some(dir) = std::env::var_os("ZIGMA_BPE_OUT_DIR") else {
            return;
        };
        let base = std::path::PathBuf::from(dir);
        let train_txt = base.join("train_clean.txt");
        let val_txt = base.join("val_clean.txt");
        let tok_json = base.join("tokenizer.json");
        let train_bin = base.join("train.bin");
        let val_bin = base.join("val.bin");
        let bpe = CorpusBpeTokenizer::train(&train_txt, 8192).expect("train BPE");
        bpe.save(&tok_json).expect("save tokenizer.json");
        println!(
            "      Saved tokenizer: {} (vocab_size = {})",
            tok_json.display(),
            bpe.vocab_size()
        );
        let rep = bpe
            .tokenize_to_binary(&train_txt, &train_bin)
            .expect("tokenize train.bin");
        println!(
            "      Saved train.bin: {} ({} tokens, {:.2} bytes/tok)",
            train_bin.display(),
            rep.tokens,
            rep.bytes_per_token()
        );
        if val_txt.is_file() {
            let vrep = bpe
                .tokenize_to_binary(&val_txt, &val_bin)
                .expect("tokenize val.bin");
            println!(
                "      Saved val.bin:   {} ({} tokens)",
                val_bin.display(),
                vrep.tokens
            );
        }
    }

    #[test]
    fn vocab_size_matches_hf_tokenizer_with_added_tokens() {
        use crate::training::tokenizer::HfTokenizer;

        let corpus = write_corpus("added-tok");
        let dir = corpus.parent().unwrap();
        let mut inner = tokenizers::Tokenizer::new(BPE::default());
        inner.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));
        let mut trainer: tokenizers::models::TrainerWrapper = BpeTrainerBuilder::new()
            .min_frequency(2)
            .vocab_size(512)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .build()
            .into();
        inner
            .train_from_files(&mut trainer, vec![corpus.to_string_lossy().into_owned()])
            .unwrap();
        inner.add_special_tokens(&[tokenizers::AddedToken::from("<|eos|>", true)]);
        let tok_path = dir.join("tokenizer.json");
        inner.save(&tok_path, false).unwrap();

        let corpus_bpe = CorpusBpeTokenizer::from_file(&tok_path).unwrap();
        let hf_tok = HfTokenizer::from_file(&tok_path).unwrap();
        assert_eq!(corpus_bpe.vocab_size(), hf_tok.vocab_size());
        assert_eq!(corpus_bpe.identity(), hf_tok.identity());
        assert_eq!(corpus_bpe.vocab_size(), inner.get_vocab_size(true));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn tokenize_to_binary_writes_meta_sidecar_and_cleans_temp_files() {
        use crate::training::dataset::BinaryDatasetMeta;

        let corpus = write_corpus("meta-sidecar");
        let dir = corpus.parent().unwrap();
        let tokenizer = CorpusBpeTokenizer::train(&corpus, 512).unwrap();
        let output = corpus.with_extension("bin");
        let report = tokenizer.tokenize_to_binary(&corpus, &output).unwrap();

        let meta = BinaryDatasetMeta::load_for(&output)
            .unwrap()
            .expect("binary metadata sidecar must exist");
        assert_eq!(meta.vocab_size, tokenizer.vocab_size());
        assert_eq!(meta.tokenizer_id, tokenizer.identity());
        assert_eq!(meta.token_count, report.tokens);

        let leftover_temps = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftover_temps, 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn tokenize_to_binary_matches_whole_corpus_across_chunk_boundaries() {
        let dir = std::env::temp_dir().join(format!("zigma-bpe-boundary-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let training = dir.join("training.txt");
        std::fs::write(&training, "abcdefghij ".repeat(10_000)).unwrap();
        let tokenizer = CorpusBpeTokenizer::train(&training, 512).unwrap();

        let corpus = dir.join("boundary.txt");
        let text = "abcdefghij".repeat(900_000);
        assert!(text.len() > 8 * 1024 * 1024);
        std::fs::write(&corpus, &text).unwrap();
        let output = dir.join("boundary.bin");
        let report = tokenizer.tokenize_to_binary(&corpus, &output).unwrap();

        let expected = tokenizer.encode_ids(&text).unwrap();
        let raw = std::fs::read(&output).unwrap();
        let actual: Vec<u32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair) as u32)
            .collect();
        assert_eq!(report.tokens as usize, expected.len());
        assert_eq!(actual, expected);

        let _ = std::fs::remove_dir_all(dir);
    }
}
