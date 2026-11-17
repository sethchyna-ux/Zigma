use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use sha2::{Digest, Sha256};
use crate::training::tokenizer::Tokenizer;

/// Seekable, cursor-tracked token dataset stream.
pub trait TokenStream {
    fn identity(&self) -> String {
        std::any::type_name::<Self>().into()
    }
    /// Canonical source path when this stream is backed by a file.
    fn source_path(&self) -> Option<PathBuf> {
        None
    }
    /// Current token or byte cursor position in the underlying corpus.
    fn cursor(&self) -> u64;

    /// Seeks the stream to a saved checkpoint cursor.
    fn seek(&mut self, cursor: u64) -> Result<(), std::io::Error>;

    /// Fetches the next training batch: (inputs [seq_len], targets [seq_len]).
    fn next_batch(&mut self, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)>;
}

/// In-memory synthetic token stream with predictable arithmetic patterns.
/// Excellent for zero-dependency unit tests, loss convergence proofs, and smoke verification.
#[derive(Debug, Clone)]
pub struct SyntheticTokenDataset {
    tokens: Vec<u32>,
    cursor: usize,
    #[allow(dead_code)]
    vocab_size: usize,
}

impl SyntheticTokenDataset {
    pub fn new(total_tokens: usize, vocab_size: usize) -> Self {
        let mut tokens = Vec::with_capacity(total_tokens);
        // Generate a repeating pseudo-random sequence with predictable patterns
        for i in 0..total_tokens {
            let tok = ((i * 7 + 13) % vocab_size.max(1)) as u32;
            tokens.push(tok);
        }
        Self {
            tokens,
            cursor: 0,
            vocab_size,
        }
    }
}

impl TokenStream for SyntheticTokenDataset {
    fn identity(&self) -> String {
        format!("synthetic:{}:{}", self.tokens.len(), self.vocab_size)
    }
    fn cursor(&self) -> u64 {
        self.cursor as u64
    }

    fn seek(&mut self, cursor: u64) -> Result<(), std::io::Error> {
        if cursor as usize > self.tokens.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Cursor exceeds dataset",
            ));
        }
        self.cursor = cursor as usize;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        if seq_len == 0 || seq_len + 1 > self.tokens.len() {
            return None;
        }
        if self.cursor + seq_len + 1 > self.tokens.len() {
            // Loop dataset
            self.cursor = 0;
        }

        let slice = &self.tokens[self.cursor..self.cursor + seq_len + 1];
        let inputs = slice[..seq_len].to_vec();
        let targets = slice[1..seq_len + 1].to_vec();

        self.cursor += seq_len;
        Some((inputs, targets))
    }
}

/// File-backed streaming token stream.
pub struct FileTokenStream {
    file: std::fs::File,
    #[allow(dead_code)]
    file_path: PathBuf,
    cursor: u64,
    vocab_size: usize,
}

impl FileTokenStream {
    pub fn open<P: AsRef<Path>>(path: P, vocab_size: usize) -> Result<Self, std::io::Error> {
        let file = std::fs::File::open(&path)?;
        Ok(Self {
            file,
            file_path: path.as_ref().to_path_buf(),
            cursor: 0,
            vocab_size,
        })
    }
}

impl TokenStream for FileTokenStream {
    fn identity(&self) -> String {
        file_identity(&self.file_path)
    }
    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn source_path(&self) -> Option<PathBuf> {
        std::fs::canonicalize(&self.file_path).ok()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), std::io::Error> {
        self.file.seek(SeekFrom::Start(cursor))?;
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        let mut bytes = vec![0u8; seq_len + 1];
        if seq_len == 0 || self.file.metadata().ok()?.len() < (seq_len + 1) as u64 {
            return None;
        }
        let bytes_read = self.file.read(&mut bytes).ok()?;
        if bytes_read < seq_len + 1 {
            // Rewind to beginning on EOF
            self.file.seek(SeekFrom::Start(0)).ok()?;
            self.cursor = 0;
            return self.next_batch(seq_len);
        }

        self.file.seek(SeekFrom::Current(-1)).ok()?;
        self.cursor = self.file.stream_position().ok()?;

        // Byte-level tokenization mapping bytes into vocab range
        let tokens: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();

        if tokens.iter().any(|&t| t as usize >= self.vocab_size) {
            return None;
        }
        let inputs = tokens[..seq_len].to_vec();
        let targets = tokens[1..seq_len + 1].to_vec();

        Some((inputs, targets))
    }
}

/// Binary streaming token stream for pre-tokenized `u16` token caches (e.g. `train.bin`).
pub struct BinaryTokenStream {
    file: std::fs::File,
    #[allow(dead_code)]
    file_path: PathBuf,
    cursor: u64,
    vocab_size: usize,
}

impl BinaryTokenStream {
    pub fn open<P: AsRef<Path>>(path: P, vocab_size: usize) -> Result<Self, std::io::Error> {
        let file = std::fs::File::open(&path)?;
        Ok(Self {
            file,
            file_path: path.as_ref().to_path_buf(),
            cursor: 0,
            vocab_size,
        })
    }
}

impl TokenStream for BinaryTokenStream {
    fn identity(&self) -> String {
        file_identity(&self.file_path)
    }
    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn source_path(&self) -> Option<PathBuf> {
        std::fs::canonicalize(&self.file_path).ok()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), std::io::Error> {
        // Cursor in bytes: tokens * 2
        self.file.seek(SeekFrom::Start(cursor))?;
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        let byte_count = (seq_len + 1) * 2;
        let mut raw_bytes = vec![0u8; byte_count];
        if seq_len == 0 || self.file.metadata().ok()?.len() < byte_count as u64 {
            return None;
        }
        let bytes_read = self.file.read(&mut raw_bytes).ok()?;
        if bytes_read < byte_count {
            // Rewind to beginning on EOF
            self.file.seek(SeekFrom::Start(0)).ok()?;
            self.cursor = 0;
            return self.next_batch(seq_len);
        }

        self.file.seek(SeekFrom::Current(-2)).ok()?;
        self.cursor = self.file.stream_position().ok()?;

        let mut tokens = Vec::with_capacity(seq_len + 1);
        for chunk in raw_bytes.as_chunks::<2>().0 {
            let tok = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
            if tok as usize >= self.vocab_size {
                return None;
            }
            tokens.push(tok);
        }

        let inputs = tokens[..seq_len].to_vec();
        let targets = tokens[1..seq_len + 1].to_vec();

        Some((inputs, targets))
    }
}

impl<T: TokenStream + ?Sized> TokenStream for Box<T> {
    fn identity(&self) -> String {
        (**self).identity()
    }

    fn source_path(&self) -> Option<PathBuf> {
        (**self).source_path()
    }
    fn cursor(&self) -> u64 {
        (**self).cursor()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), std::io::Error> {
        (**self).seek(cursor)
    }

    fn next_batch(&mut self, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        (**self).next_batch(seq_len)
    }
}

pub fn file_identity(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let Ok(file) = std::fs::File::open(path) else {
        return format!("unreadable:{}", path.display());
    };
    let mut reader = std::io::BufReader::new(file);
    let mut hash = Sha256::new();
    let mut chunk = [0u8; 65536];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hash.update(&chunk[..n]),
            Err(_) => return "unreadable".into(),
        }
    }
    format!("sha256:{:x}", hash.finalize())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DatasetFormat {
    RawText,
    PretokenizedBin,
    JsonLines,
    JsonCorpus,
    TokenizerSpec,
    WeightsSafetensors,
    Unknown(String),
}

impl DatasetFormat {
    pub fn badge_name(&self) -> &str {
        match self {
            DatasetFormat::RawText => "Text (.txt)",
            DatasetFormat::PretokenizedBin => "Binary (.bin u16)",
            DatasetFormat::JsonLines => "JSON Lines (.jsonl)",
            DatasetFormat::JsonCorpus => "JSON Corpus (.json)",
            DatasetFormat::TokenizerSpec => "Tokenizer Spec",
            DatasetFormat::WeightsSafetensors => "Safetensors",
            DatasetFormat::Unknown(ext) => ext.as_str(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMetadata {
    pub path: PathBuf,
    pub file_name: String,
    pub format: DatasetFormat,
    pub size_bytes: u64,
    pub line_count: Option<usize>,
    pub token_count_estimate: u64,
    pub sha256: Option<String>,
    pub preview_snippet: String,
    pub is_valid: bool,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeStats {
    pub total_tokens: usize,
    pub total_bytes_read: u64,
    pub output_bytes: u64,
    pub duration_ms: u64,
    pub tok_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitStats {
    pub train_records: usize,
    pub val_records: usize,
    pub train_bytes: u64,
    pub val_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParagraphSplitStats {
    pub source_sha256: String,
    pub total_paragraphs_seen: usize,
    pub unique_paragraphs: usize,
    pub duplicate_paragraphs: usize,
    pub train_paragraphs: usize,
    pub val_paragraphs: usize,
    pub train_bytes: usize,
    pub val_bytes: usize,
    pub manifest_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractStats {
    pub records_extracted: usize,
    pub lines_skipped: usize,
    pub output_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinValidationStats {
    pub total_tokens: usize,
    pub min_token: u16,
    pub max_token: u16,
    pub vocab_size: usize,
    pub is_valid: bool,
    pub error: Option<String>,
}

pub struct DatasetManager;

impl DatasetManager {
    /// Scans a directory for datasets (txt, bin, jsonl, json, safetensors, vocab).
    pub fn scan_directory<P: AsRef<Path>>(dir: P) -> Vec<DatasetMetadata> {
        let dir_ref = dir.as_ref();
        if !dir_ref.is_dir() {
            return Vec::new();
        }

        let mut results = Vec::new();
        let entries = match std::fs::read_dir(dir_ref) {
            Ok(e) => e,
            Err(_) => return Vec::new(),
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                if let Ok(meta) = Self::inspect_file(&path, false) {
                    let name = meta.file_name.to_lowercase();
                    if !name.starts_with('.') && !name.ends_with(".rs") && !name.ends_with(".py") && !name.ends_with(".sh") {
                        results.push(meta);
                    }
                }
            } else if path.is_dir() {
                // Scan 1 level of subdirectories (e.g. data/bpe8k/...)
                let dir_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !dir_name.starts_with('.') && dir_name != "target" && dir_name != "src" {
                    if let Ok(sub_entries) = std::fs::read_dir(&path) {
                        for sub in sub_entries.flatten() {
                            let sub_path = sub.path();
                            if sub_path.is_file() {
                                if let Ok(meta) = Self::inspect_file(&sub_path, false) {
                                    let name = meta.file_name.to_lowercase();
                                    if !name.starts_with('.') && !name.ends_with(".rs") && !name.ends_with(".py") {
                                        results.push(meta);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sort: pretokenized .bin first, then raw text, then jsonl, then others; alphabetical within groups
        results.sort_by(|a, b| {
            let rank = |f: &DatasetFormat| match f {
                DatasetFormat::PretokenizedBin => 0,
                DatasetFormat::RawText => 1,
                DatasetFormat::JsonLines => 2,
                DatasetFormat::JsonCorpus => 3,
                DatasetFormat::TokenizerSpec => 4,
                DatasetFormat::WeightsSafetensors => 5,
                DatasetFormat::Unknown(_) => 6,
            };
            rank(&a.format)
                .cmp(&rank(&b.format))
                .then_with(|| a.file_name.cmp(&b.file_name))
        });

        results
    }

    /// Inspects a single file and extracts format, token counts, snippet, and optional SHA256.
    pub fn inspect_file<P: AsRef<Path>>(path: P, compute_sha256: bool) -> Result<DatasetMetadata, std::io::Error> {
        let p = path.as_ref();
        let metadata = std::fs::metadata(p)?;
        let size_bytes = metadata.len();
        let file_name = p.file_name().and_then(|n| n.to_str()).unwrap_or("unknown").to_string();
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();

        let format = match ext.as_str() {
            "bin" => DatasetFormat::PretokenizedBin,
            "txt" | "text" | "md" => DatasetFormat::RawText,
            "jsonl" => DatasetFormat::JsonLines,
            "json" => {
                if file_name.contains("vocab") || file_name.contains("tokenizer") {
                    DatasetFormat::TokenizerSpec
                } else {
                    DatasetFormat::JsonCorpus
                }
            }
            "safetensors" => DatasetFormat::WeightsSafetensors,
            other => DatasetFormat::Unknown(other.to_string()),
        };

        let mut line_count = None;
        let mut token_count_estimate = 0u64;
        let mut preview_snippet = String::new();
        let mut is_valid = true;
        let mut error_message = None;

        match &format {
            DatasetFormat::PretokenizedBin => {
                if size_bytes % 2 != 0 {
                    is_valid = false;
                    error_message = Some("Binary dataset byte length is not a multiple of 2 (u16 little-endian)".into());
                }
                token_count_estimate = size_bytes / 2;
                if let Ok(mut f) = std::fs::File::open(p) {
                    let mut buf = [0u8; 32];
                    if let Ok(n) = f.read(&mut buf) {
                        let sample: Vec<String> = buf[..n]
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]).to_string())
                            .collect();
                        preview_snippet = format!("[u16 Tokens]: {}", sample.join(", "));
                    }
                }
            }
            DatasetFormat::RawText => {
                token_count_estimate = (size_bytes / 4).max(1);
                if let Ok(mut f) = std::fs::File::open(p) {
                    let mut buf = vec![0u8; 2048.min(size_bytes as usize)];
                    if let Ok(n) = f.read(&mut buf) {
                        preview_snippet = String::from_utf8_lossy(&buf[..n])
                            .chars()
                            .take(500)
                            .collect();
                    }
                }
                if size_bytes < 20 * 1024 * 1024 {
                    if let Ok(f) = std::fs::File::open(p) {
                        let reader = BufReader::new(f);
                        line_count = Some(reader.lines().count());
                    }
                }
            }
            DatasetFormat::JsonLines => {
                if let Ok(f) = std::fs::File::open(p) {
                    let mut reader = BufReader::new(f);
                    let mut first_line = String::new();
                    if reader.read_line(&mut first_line).is_ok() {
                        preview_snippet = first_line.chars().take(500).collect();
                    }
                }
                if !preview_snippet.is_empty() {
                    let avg_line = preview_snippet.len().max(50) as u64;
                    let est_lines = size_bytes / avg_line;
                    line_count = Some(est_lines as usize);
                    token_count_estimate = size_bytes / 4;
                }
            }
            DatasetFormat::JsonCorpus | DatasetFormat::TokenizerSpec => {
                if let Ok(mut f) = std::fs::File::open(p) {
                    let mut buf = vec![0u8; 1024.min(size_bytes as usize)];
                    if let Ok(n) = f.read(&mut buf) {
                        preview_snippet = String::from_utf8_lossy(&buf[..n])
                            .chars()
                            .take(500)
                            .collect();
                    }
                }
            }
            _ => {
                preview_snippet = format!("File size: {} bytes", size_bytes);
            }
        }

        let sha256 = if compute_sha256 || size_bytes <= 10 * 1024 * 1024 {
            Some(file_identity(p))
        } else {
            None
        };

        Ok(DatasetMetadata {
            path: p.to_path_buf(),
            file_name,
            format,
            size_bytes,
            line_count,
            token_count_estimate,
            sha256,
            preview_snippet,
            is_valid,
            error_message,
        })
    }

    /// Pre-tokenizes a raw text or JSONL dataset into a compact little-endian u16 binary dataset (.bin).
    pub fn tokenize_to_bin<P1: AsRef<Path>, P2: AsRef<Path>, F>(
        input_path: P1,
        output_bin_path: P2,
        tokenizer: &dyn Tokenizer,
        mut progress: F,
    ) -> Result<TokenizeStats, std::io::Error>
    where
        F: FnMut(usize, usize),
    {
        let start = Instant::now();
        let in_file = std::fs::File::open(input_path.as_ref())?;
        let total_bytes = in_file.metadata()?.len() as usize;
        let mut reader = BufReader::with_capacity(128 * 1024, in_file);

        let out_file = std::fs::File::create(output_bin_path.as_ref())?;
        let mut writer = BufWriter::with_capacity(512 * 1024, out_file);

        let mut line = String::new();
        let mut bytes_read = 0usize;
        let mut total_tokens = 0usize;
        let mut last_reported = 0usize;

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            bytes_read += n;

            let text_to_encode = if input_path.as_ref().extension().and_then(|e| e.to_str()) == Some("jsonl") {
                extract_text_from_json_line(&line).unwrap_or_else(|| line.clone())
            } else {
                line.clone()
            };

            let tokens = tokenizer.encode(&text_to_encode);
            for tok in tokens {
                if tok > 65535 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Token ID {tok} exceeds u16 range (max 65535) for binary stream"),
                    ));
                }
                let bytes = (tok as u16).to_le_bytes();
                writer.write_all(&bytes)?;
                total_tokens += 1;
            }

            if bytes_read.saturating_sub(last_reported) >= 1024 * 1024 {
                progress(bytes_read, total_bytes);
                last_reported = bytes_read;
            }
        }

        writer.flush()?;
        progress(total_bytes, total_bytes);

        let elapsed = start.elapsed();
        let duration_ms = elapsed.as_millis().max(1) as u64;
        let tok_per_sec = (total_tokens as f64) / (elapsed.as_secs_f64().max(0.001));

        Ok(TokenizeStats {
            total_tokens,
            total_bytes_read: bytes_read as u64,
            output_bytes: (total_tokens * 2) as u64,
            duration_ms,
            tok_per_sec,
        })
    }

    /// Splits a text or JSONL dataset into train and validation sets with a given train ratio.
    pub fn split_corpus<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        input_path: P1,
        train_path: P2,
        val_path: P3,
        train_ratio: f64,
    ) -> Result<SplitStats, std::io::Error> {
        let in_file = std::fs::File::open(input_path)?;
        let mut reader = BufReader::with_capacity(128 * 1024, in_file);

        let train_file = std::fs::File::create(train_path)?;
        let mut train_writer = BufWriter::with_capacity(256 * 1024, train_file);

        let val_file = std::fs::File::create(val_path)?;
        let mut val_writer = BufWriter::with_capacity(64 * 1024, val_file);

        let mut line = String::new();
        let mut counter = 0usize;
        let mut train_records = 0usize;
        let mut val_records = 0usize;
        let mut train_bytes = 0u64;
        let mut val_bytes = 0u64;

        let val_ratio = (1.0 - train_ratio).clamp(0.01, 0.50);
        let val_threshold = (val_ratio * 100.0) as usize;

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            counter += 1;
            let bucket = (counter * 37 + 13) % 100;
            if bucket < val_threshold {
                val_writer.write_all(line.as_bytes())?;
                val_records += 1;
                val_bytes += n as u64;
            } else {
                train_writer.write_all(line.as_bytes())?;
                train_records += 1;
                train_bytes += n as u64;
            }
        }

        train_writer.flush()?;
        val_writer.flush()?;

        Ok(SplitStats {
            train_records,
            val_records,
            train_bytes,
            val_bytes,
        })
    }

    /// Creates disjoint, content-hashed paragraph splits with deduplication and manifest.json.
    /// Replicates the deterministic SHA-256 paragraph hash partitioning from prepare_splits.
    pub fn split_corpus_paragraphs<P1: AsRef<Path>, P2: AsRef<Path>>(
        source: P1,
        destination_dir: P2,
        val_ratio: f64,
    ) -> Result<ParagraphSplitStats, std::io::Error> {
        let source_path = source.as_ref();
        let dest = destination_dir.as_ref();
        let raw_bytes = std::fs::read(source_path)?;
        let mut hasher = Sha256::new();
        hasher.update(&raw_bytes);
        let source_sha256 = format!("{:x}", hasher.finalize());

        let text = std::str::from_utf8(&raw_bytes).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("UTF-8 decode error: {e}"))
        })?;

        let mut train: Vec<&str> = Vec::new();
        let mut validation: Vec<&str> = Vec::new();
        let mut seen: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
        let mut total_seen = 0usize;

        let val_ratio = val_ratio.clamp(0.01, 0.50);
        let val_threshold = (val_ratio * 100.0) as u32;

        for paragraph in text.split("\n\n") {
            let p_trim = paragraph.trim();
            if p_trim.is_empty() {
                continue;
            }
            total_seen += 1;

            let mut p_hasher = Sha256::new();
            p_hasher.update(p_trim.as_bytes());
            let digest: [u8; 32] = p_hasher.finalize().into();

            if !seen.insert(digest) {
                continue;
            }

            let prefix_val = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
            if prefix_val % 100 < val_threshold {
                validation.push(p_trim);
            } else {
                train.push(p_trim);
            }
        }

        if train.is_empty() || validation.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Corpus needs enough distinct paragraphs for both train and validation splits",
            ));
        }

        std::fs::create_dir_all(dest)?;

        let mut train_data = train.join("\n\n");
        train_data.push('\n');
        let train_bytes = train_data.len();
        std::fs::write(dest.join("train.txt"), train_data.as_bytes())?;

        let mut val_data = validation.join("\n\n");
        val_data.push('\n');
        let val_bytes = val_data.len();
        std::fs::write(dest.join("validation.txt"), val_data.as_bytes())?;

        let mut train_hasher = Sha256::new();
        train_hasher.update(train_data.as_bytes());
        let train_sha256 = format!("{:x}", train_hasher.finalize());

        let mut val_hasher = Sha256::new();
        val_hasher.update(val_data.as_bytes());
        let val_sha256 = format!("{:x}", val_hasher.finalize());

        let manifest = serde_json::json!({
            "source": source_path.display().to_string(),
            "source_sha256": source_sha256,
            "method": "sha256_paragraph_hash_dedup",
            "splits": {
                "train": {
                    "bytes": train_bytes,
                    "paragraphs": train.len(),
                    "sha256": train_sha256
                },
                "validation": {
                    "bytes": val_bytes,
                    "paragraphs": validation.len(),
                    "sha256": val_sha256
                }
            }
        });

        let manifest_path = dest.join("manifest.json");
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap_or_default())?;

        Ok(ParagraphSplitStats {
            source_sha256,
            total_paragraphs_seen: total_seen,
            unique_paragraphs: seen.len(),
            duplicate_paragraphs: total_seen.saturating_sub(seen.len()),
            train_paragraphs: train.len(),
            val_paragraphs: validation.len(),
            train_bytes,
            val_bytes,
            manifest_path,
        })
    }

    /// Extracts clean training text from a JSONL corpus (e.g. instruction/response, chat, prompt/chosen).
    pub fn extract_jsonl_to_text<P1: AsRef<Path>, P2: AsRef<Path>>(
        jsonl_path: P1,
        txt_path: P2,
    ) -> Result<ExtractStats, std::io::Error> {
        let in_file = std::fs::File::open(jsonl_path)?;
        let mut reader = BufReader::with_capacity(128 * 1024, in_file);

        let out_file = std::fs::File::create(txt_path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, out_file);

        let mut line = String::new();
        let mut records_extracted = 0usize;
        let mut lines_skipped = 0usize;
        let mut output_bytes = 0u64;

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if let Some(clean_text) = extract_text_from_json_line(&line) {
                if clean_text.len() >= 10 {
                    let formatted = format!("{}\n\n", clean_text);
                    let bytes = formatted.as_bytes();
                    writer.write_all(bytes)?;
                    output_bytes += bytes.len() as u64;
                    records_extracted += 1;
                    continue;
                }
            }
            lines_skipped += 1;
        }

        writer.flush()?;

        Ok(ExtractStats {
            records_extracted,
            lines_skipped,
            output_bytes,
        })
    }

    /// Validates a pre-tokenized binary dataset (.bin), ensuring alignment and checking bounds.
    pub fn validate_binary<P: AsRef<Path>>(
        path: P,
        vocab_size: usize,
    ) -> Result<BinValidationStats, std::io::Error> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        if len % 2 != 0 {
            return Ok(BinValidationStats {
                total_tokens: 0,
                min_token: 0,
                max_token: 0,
                vocab_size,
                is_valid: false,
                error: Some(format!("Invalid binary file size ({len} bytes): odd byte count")),
            });
        }

        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut buf = [0u8; 8192];
        let mut total_tokens = 0usize;
        let mut min_token = u16::MAX;
        let mut max_token = 0u16;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            for chunk in buf[..n].chunks_exact(2) {
                let tok = u16::from_le_bytes([chunk[0], chunk[1]]);
                if tok as usize >= vocab_size {
                    return Ok(BinValidationStats {
                        total_tokens,
                        min_token,
                        max_token,
                        vocab_size,
                        is_valid: false,
                        error: Some(format!(
                            "Token ID {tok} at index {total_tokens} exceeds vocab size {vocab_size}"
                        )),
                    });
                }
                min_token = min_token.min(tok);
                max_token = max_token.max(tok);
                total_tokens += 1;
            }
        }

        Ok(BinValidationStats {
            total_tokens,
            min_token: if total_tokens > 0 { min_token } else { 0 },
            max_token,
            vocab_size,
            is_valid: true,
            error: None,
        })
    }
}

pub fn extract_text_from_json_line(line: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(line).ok()?;
    if let Some(obj) = val.as_object() {
        if let (Some(p), Some(c)) = (obj.get("prompt"), obj.get("chosen")) {
            if let (Some(ps), Some(cs)) = (p.as_str(), c.as_str()) {
                return Some(format!("User: {}\nAssistant: {}", ps.trim(), cs.trim()));
            }
        }
        if let (Some(inst), Some(out)) = (obj.get("instruction"), obj.get("output")) {
            if let (Some(is), Some(os)) = (inst.as_str(), out.as_str()) {
                return Some(format!("### Instruction:\n{}\n\n### Response:\n{}", is.trim(), os.trim()));
            }
        }
        for key in &["text", "content", "response", "caption", "body"] {
            if let Some(v) = obj.get(*key).and_then(|v| v.as_str()) {
                if !v.trim().is_empty() {
                    return Some(v.trim().to_string());
                }
            }
        }
        let mut parts = Vec::new();
        for (k, v) in obj {
            if k != "rejected" && k != "id" && k != "hash" && k != "source" {
                if let Some(s) = v.as_str() {
                    if s.len() > 3 {
                        parts.push(s.trim());
                    }
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    } else if let Some(s) = val.as_str() {
        return Some(s.trim().to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_synthetic_token_dataset_streaming_and_seek() {
        let mut dataset = SyntheticTokenDataset::new(1000, 128);

        let (in1, out1) = dataset.next_batch(16).expect("Fetch batch 1");
        assert_eq!(in1.len(), 16);
        assert_eq!(out1.len(), 16);
        assert_eq!(in1[1], out1[0]); // Targets are inputs shifted by 1 token!

        let cursor_after_b1 = dataset.cursor();
        assert_eq!(cursor_after_b1, 16);

        let (in2, _) = dataset.next_batch(16).expect("Fetch batch 2");
        assert_ne!(in1, in2);

        // Seek back to cursor 0 and verify exact repeatability
        dataset.seek(0).expect("Seek to 0");
        let (in1_repeat, _) = dataset.next_batch(16).expect("Fetch repeated batch 1");
        assert_eq!(in1, in1_repeat);
    }

    #[test]
    fn test_file_token_stream_and_boxed_dispatch() {
        let temp_file =
            std::env::temp_dir().join(format!("test_stream_{}.txt", uuid::Uuid::new_v4()));
        {
            let mut f = std::fs::File::create(&temp_file).expect("Create temp file");
            f.write_all(b"Hello Zigma World! Autonomous Heterogeneous Machine Learning Engine.")
                .expect("Write bytes");
        }

        let file_stream = FileTokenStream::open(&temp_file, 256).expect("Open file token stream");
        let mut boxed_stream: Box<dyn TokenStream> = Box::new(file_stream);

        let (in1, tgt1) = boxed_stream.next_batch(8).expect("Read batch");
        assert_eq!(in1.len(), 8);
        assert_eq!(tgt1.len(), 8);
        assert_eq!(in1[0], b'H' as u32);
        assert_eq!(in1[1], b'e' as u32);
        assert_eq!(tgt1[0], b'e' as u32);
        assert_eq!(boxed_stream.cursor(), 8);

        // Seek back to 0
        boxed_stream.seek(0).expect("Seek back to 0");
        assert_eq!(boxed_stream.cursor(), 0);
        let (in_rewound, _) = boxed_stream.next_batch(8).expect("Read batch after rewind");
        assert_eq!(in1, in_rewound);

        let _ = std::fs::remove_file(&temp_file);
    }

    #[test]
    fn test_binary_token_stream_roundtrip() {
        let temp_bin =
            std::env::temp_dir().join(format!("test_stream_{}.bin", uuid::Uuid::new_v4()));
        {
            let mut f = std::fs::File::create(&temp_bin).expect("Create temp bin file");
            let tokens: Vec<u16> = vec![101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
            let mut bytes = Vec::new();
            for &tok in &tokens {
                bytes.extend_from_slice(&tok.to_le_bytes());
            }
            f.write_all(&bytes).expect("Write tokens");
        }

        let mut bin_stream = BinaryTokenStream::open(&temp_bin, 1000).expect("Open binary stream");
        let (in1, tgt1) = bin_stream.next_batch(4).expect("Read batch");
        assert_eq!(in1, vec![101, 102, 103, 104]);
        assert_eq!(tgt1, vec![102, 103, 104, 105]);
        assert_eq!(bin_stream.cursor(), 8);

        bin_stream.seek(0).expect("Seek 0");
        assert_eq!(bin_stream.cursor(), 0);
        let (in_rewound, _) = bin_stream.next_batch(4).expect("Read batch after rewind");
        assert_eq!(in1, in_rewound);

        let _ = std::fs::remove_file(&temp_bin);
    }

    #[test]
    fn test_dataset_manager_tokenize_split_and_validate() {
        let temp_dir = std::env::temp_dir().join(format!("test_dataset_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).expect("Create test dataset dir");

        let txt_path = temp_dir.join("corpus.txt");
        let bin_path = temp_dir.join("corpus.bin");
        let train_split = temp_dir.join("train.txt");
        let val_split = temp_dir.join("val.txt");
        let jsonl_path = temp_dir.join("prompts.jsonl");
        let extracted_path = temp_dir.join("extracted.txt");

        // Write corpus
        std::fs::write(&txt_path, "Line 1: Zigma autonomous engine\nLine 2: High performance compute\nLine 3: Distributed pipeline parallel\nLine 4: Heterogeneous nodes\nLine 5: Metal and CUDA kernels\n").expect("Write text");

        // Test inspect
        let meta = DatasetManager::inspect_file(&txt_path, true).expect("Inspect text file");
        assert_eq!(meta.format, DatasetFormat::RawText);
        assert!(meta.sha256.is_some());
        assert!(meta.preview_snippet.contains("Line 1"));

        // Test tokenize_to_bin using ByteTokenizer
        let tok = crate::training::tokenizer::ByteTokenizer;
        let stats = DatasetManager::tokenize_to_bin(&txt_path, &bin_path, &tok, |_, _| {})
            .expect("Tokenize to bin");
        assert!(stats.total_tokens > 50);
        assert_eq!(stats.output_bytes, (stats.total_tokens * 2) as u64);

        // Test validate_binary
        let val_stats = DatasetManager::validate_binary(&bin_path, 256).expect("Validate bin");
        assert!(val_stats.is_valid);
        assert_eq!(val_stats.total_tokens, stats.total_tokens);

        // Test split_corpus
        let split_stats = DatasetManager::split_corpus(&txt_path, &train_split, &val_split, 0.70)
            .expect("Split corpus");
        assert!(split_stats.train_records > 0);
        assert_eq!(split_stats.train_records + split_stats.val_records, 5);

        // Test split_corpus_paragraphs (content-hashed deduplication and manifest)
        let paragraph_dest = temp_dir.join("splits_out");
        let para_text = "First paragraph here.\n\nSecond paragraph here.\n\nFirst paragraph here.\n\nThird paragraph.\n\nFourth paragraph.\n";
        let para_src = temp_dir.join("para_corpus.txt");
        std::fs::write(&para_src, para_text).expect("Write para corpus");
        let para_stats = DatasetManager::split_corpus_paragraphs(&para_src, &paragraph_dest, 0.20)
            .expect("Split paragraphs");
        assert_eq!(para_stats.total_paragraphs_seen, 5);
        assert_eq!(para_stats.unique_paragraphs, 4);
        assert_eq!(para_stats.duplicate_paragraphs, 1);
        assert!(paragraph_dest.join("train.txt").exists());
        assert!(paragraph_dest.join("validation.txt").exists());
        assert!(paragraph_dest.join("manifest.json").exists());

        // Test JSONL extraction
        std::fs::write(&jsonl_path, "{\"instruction\": \"What is Zigma?\", \"output\": \"An autonomous ML system.\"}\n{\"text\": \"Pure raw text line in jsonl.\"}\n").expect("Write jsonl");
        let ext_stats = DatasetManager::extract_jsonl_to_text(&jsonl_path, &extracted_path)
            .expect("Extract jsonl");
        assert_eq!(ext_stats.records_extracted, 2);
        let extracted_content = std::fs::read_to_string(&extracted_path).expect("Read extracted");
        assert!(extracted_content.contains("Instruction"));
        assert!(extracted_content.contains("Pure raw text line"));

        // Test scan_directory
        let scanned = DatasetManager::scan_directory(&temp_dir);
        assert!(scanned.iter().any(|d| d.format == DatasetFormat::PretokenizedBin));
        assert!(scanned.iter().any(|d| d.format == DatasetFormat::RawText));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
