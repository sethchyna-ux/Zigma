use crate::training::midtraining::{ReplayCoverage, SourceDescriptor, TrainingAccounting};
use crate::training::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error("invalid dataset sequence length {seq_len} (must be > 0)")]
    InvalidSeqLen { seq_len: usize },

    #[error(
        "insufficient dataset data in {path}: have {available} {unit}, require at least {required} for seq_len={seq_len}"
    )]
    InsufficientData {
        path: String,
        available: u64,
        required: u64,
        seq_len: usize,
        unit: &'static str,
    },

    #[error(
        "token ID {token_id} at byte offset {offset} in {path} exceeds vocab_size {vocab_size}"
    )]
    TokenOutOfRange {
        path: String,
        offset: u64,
        token_id: u32,
        vocab_size: usize,
    },

    #[error("misaligned binary token stream {path}: {detail}")]
    MisalignedBinary { path: String, detail: String },

    #[error("invalid UTF-8 sequence in {path} at byte offset {offset}: {detail}")]
    InvalidUtf8 {
        path: String,
        offset: u64,
        detail: String,
    },

    #[error("tokenizer '{tokenizer_id}' failed on {path}: {detail}")]
    TokenizerFailure {
        path: String,
        tokenizer_id: String,
        detail: String,
    },

    #[error("invalid stream cursor {cursor} for {path}: {detail}")]
    InvalidCursor {
        path: String,
        cursor: u64,
        detail: String,
    },

    #[error("dataset I/O error for {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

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
    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError>;

    /// Fetches the next training batch: (inputs [seq_len], targets [seq_len]).
    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError>;

    /// Source descriptors used for mixture hashing and exposure accounting.
    fn source_descriptors(&self) -> Vec<SourceDescriptor> {
        vec![SourceDescriptor {
            source_id: crate::training::midtraining::PRIMARY_SOURCE_ID.into(),
            identity: self.identity(),
            source_path: self.source_path().map(|p| p.display().to_string()),
            cursor: self.cursor(),
        }]
    }

    /// Source id that served the most recent batch, if the stream tracks multiple sources.
    fn last_batch_source(&self) -> Option<String> {
        None
    }

    /// Replay guarantee/coverage reported by replay-guarded streams.
    fn replay_coverage(&self) -> Option<ReplayCoverage> {
        None
    }

    /// Restores per-source cursors from persisted checkpoint accounting.
    fn restore_source_cursors(
        &mut self,
        _accounting: &TrainingAccounting,
    ) -> Result<(), DatasetError> {
        Ok(())
    }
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

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        if cursor as usize > self.tokens.len() {
            return Err(DatasetError::InvalidCursor {
                path: "<synthetic>".into(),
                cursor,
                detail: format!(
                    "cursor exceeds synthetic dataset length {}",
                    self.tokens.len()
                ),
            });
        }
        self.cursor = cursor as usize;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        if seq_len == 0 {
            return Err(DatasetError::InvalidSeqLen { seq_len });
        }
        if seq_len + 1 > self.tokens.len() {
            return Err(DatasetError::InsufficientData {
                path: "<synthetic>".into(),
                available: self.tokens.len() as u64,
                required: (seq_len + 1) as u64,
                seq_len,
                unit: "tokens",
            });
        }
        if self.cursor + seq_len + 1 > self.tokens.len() {
            // Loop dataset
            self.cursor = 0;
        }

        let slice = &self.tokens[self.cursor..self.cursor + seq_len + 1];
        let inputs = slice[..seq_len].to_vec();
        let targets = slice[1..seq_len + 1].to_vec();

        self.cursor += seq_len;
        Ok((inputs, targets))
    }
}

/// File-backed byte-level streaming token stream.
pub struct FileTokenStream {
    file: std::fs::File,
    file_path: PathBuf,
    file_sha256: String,
    cursor: u64,
    vocab_size: usize,
}

impl FileTokenStream {
    pub fn open<P: AsRef<Path>>(path: P, vocab_size: usize) -> Result<Self, DatasetError> {
        let file_path = path.as_ref().to_path_buf();
        let path_str = file_path.display().to_string();
        let mut file = std::fs::File::open(&file_path).map_err(|source| DatasetError::Io {
            path: path_str.clone(),
            source,
        })?;
        let file_sha256 = hash_open_file(&mut file, &path_str)?;
        file.seek(SeekFrom::Start(0))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        Ok(Self {
            file,
            file_path,
            file_sha256,
            cursor: 0,
            vocab_size,
        })
    }
}

fn read_full_or_eof(file: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

impl TokenStream for FileTokenStream {
    fn identity(&self) -> String {
        self.file_sha256.clone()
    }
    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn source_path(&self) -> Option<PathBuf> {
        std::fs::canonicalize(&self.file_path).ok()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        let path_str = self.file_path.display().to_string();
        let len = self
            .file
            .metadata()
            .map_err(|source| DatasetError::Io {
                path: path_str.clone(),
                source,
            })?
            .len();
        if cursor > len {
            return Err(DatasetError::InvalidCursor {
                path: path_str,
                cursor,
                detail: format!("cursor exceeds file length {len}"),
            });
        }
        self.file
            .seek(SeekFrom::Start(cursor))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        if seq_len == 0 {
            return Err(DatasetError::InvalidSeqLen { seq_len });
        }
        let path_str = self.file_path.display().to_string();
        let file_len = self
            .file
            .metadata()
            .map_err(|source| DatasetError::Io {
                path: path_str.clone(),
                source,
            })?
            .len();
        let required_bytes = (seq_len + 1) as u64;
        if file_len < required_bytes {
            return Err(DatasetError::InsufficientData {
                path: path_str,
                available: file_len,
                required: required_bytes,
                seq_len,
                unit: "bytes",
            });
        }

        let saved_cursor = self.cursor;
        let mut bytes = vec![0u8; seq_len + 1];
        for attempt in 0..2 {
            let batch_start = if attempt == 0 { saved_cursor } else { 0 };
            let bytes_read = read_full_or_eof(&mut self.file, &mut bytes).map_err(|source| {
                DatasetError::Io {
                    path: path_str.clone(),
                    source,
                }
            })?;
            if bytes_read == seq_len + 1 {
                for (idx, &b) in bytes.iter().enumerate() {
                    let tok = b as u32;
                    if tok as usize >= self.vocab_size {
                        let _ = self.file.seek(SeekFrom::Start(saved_cursor));
                        return Err(DatasetError::TokenOutOfRange {
                            path: path_str,
                            offset: batch_start + idx as u64,
                            token_id: tok,
                            vocab_size: self.vocab_size,
                        });
                    }
                }
                self.file
                    .seek(SeekFrom::Current(-1))
                    .map_err(|source| DatasetError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                self.cursor = self
                    .file
                    .stream_position()
                    .map_err(|source| DatasetError::Io {
                        path: path_str,
                        source,
                    })?;

                let tokens: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
                let inputs = tokens[..seq_len].to_vec();
                let targets = tokens[1..seq_len + 1].to_vec();
                return Ok((inputs, targets));
            }
            if attempt == 0 {
                self.file
                    .seek(SeekFrom::Start(0))
                    .map_err(|source| DatasetError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                self.cursor = 0;
            }
        }
        Err(DatasetError::InsufficientData {
            path: path_str,
            available: file_len,
            required: required_bytes,
            seq_len,
            unit: "bytes",
        })
    }
}

/// Binary streaming token stream for pre-tokenized `u16` token caches (e.g. `train.bin`).
pub struct BinaryTokenStream {
    file: std::fs::File,
    file_path: PathBuf,
    file_sha256: String,
    cursor: u64,
    vocab_size: usize,
}

impl BinaryTokenStream {
    pub fn open<P: AsRef<Path>>(path: P, vocab_size: usize) -> Result<Self, DatasetError> {
        let file_path = path.as_ref().to_path_buf();
        let path_str = file_path.display().to_string();
        let mut file = std::fs::File::open(&file_path).map_err(|source| DatasetError::Io {
            path: path_str.clone(),
            source,
        })?;
        let len = file
            .metadata()
            .map_err(|source| DatasetError::Io {
                path: path_str.clone(),
                source,
            })?
            .len();
        if len % 2 != 0 {
            return Err(DatasetError::MisalignedBinary {
                path: path_str,
                detail: format!("byte length {len} is not a multiple of 2 (u16 little-endian)"),
            });
        }
        let file_sha256 = hash_open_file(&mut file, &path_str)?;
        file.seek(SeekFrom::Start(0))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        Ok(Self {
            file,
            file_path,
            file_sha256,
            cursor: 0,
            vocab_size,
        })
    }
}

impl TokenStream for BinaryTokenStream {
    fn identity(&self) -> String {
        self.file_sha256.clone()
    }
    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn source_path(&self) -> Option<PathBuf> {
        std::fs::canonicalize(&self.file_path).ok()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        let path_str = self.file_path.display().to_string();
        if !cursor.is_multiple_of(2) {
            return Err(DatasetError::InvalidCursor {
                path: path_str,
                cursor,
                detail: "binary stream byte cursor must be a multiple of 2".into(),
            });
        }
        let len = self
            .file
            .metadata()
            .map_err(|source| DatasetError::Io {
                path: path_str.clone(),
                source,
            })?
            .len();
        if cursor > len {
            return Err(DatasetError::InvalidCursor {
                path: path_str,
                cursor,
                detail: format!("cursor exceeds binary file length {len}"),
            });
        }
        // Cursor in bytes: tokens * 2
        self.file
            .seek(SeekFrom::Start(cursor))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        if seq_len == 0 {
            return Err(DatasetError::InvalidSeqLen { seq_len });
        }
        let path_str = self.file_path.display().to_string();
        let byte_count = (seq_len + 1)
            .checked_mul(2)
            .ok_or(DatasetError::InvalidSeqLen { seq_len })?;
        let file_len = self
            .file
            .metadata()
            .map_err(|source| DatasetError::Io {
                path: path_str.clone(),
                source,
            })?
            .len();
        if file_len % 2 != 0 {
            return Err(DatasetError::MisalignedBinary {
                path: path_str,
                detail: format!(
                    "byte length {file_len} is not a multiple of 2 (u16 little-endian)"
                ),
            });
        }
        if file_len < byte_count as u64 {
            return Err(DatasetError::InsufficientData {
                path: path_str,
                available: file_len,
                required: byte_count as u64,
                seq_len,
                unit: "bytes",
            });
        }
        let saved_cursor = self.cursor;
        let mut raw_bytes = vec![0u8; byte_count];
        for attempt in 0..2 {
            let batch_start = if attempt == 0 { saved_cursor } else { 0 };
            let bytes_read =
                read_full_or_eof(&mut self.file, &mut raw_bytes).map_err(|source| {
                    DatasetError::Io {
                        path: path_str.clone(),
                        source,
                    }
                })?;
            if bytes_read == byte_count {
                let mut tokens = Vec::with_capacity(seq_len + 1);
                for (idx, chunk) in raw_bytes.as_chunks::<2>().0.iter().enumerate() {
                    let tok = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                    if tok as usize >= self.vocab_size {
                        let _ = self.file.seek(SeekFrom::Start(saved_cursor));
                        return Err(DatasetError::TokenOutOfRange {
                            path: path_str,
                            offset: batch_start + (idx as u64) * 2,
                            token_id: tok,
                            vocab_size: self.vocab_size,
                        });
                    }
                    tokens.push(tok);
                }

                self.file
                    .seek(SeekFrom::Current(-2))
                    .map_err(|source| DatasetError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                self.cursor = self
                    .file
                    .stream_position()
                    .map_err(|source| DatasetError::Io {
                        path: path_str,
                        source,
                    })?;

                let inputs = tokens[..seq_len].to_vec();
                let targets = tokens[1..seq_len + 1].to_vec();

                return Ok((inputs, targets));
            }
            if bytes_read % 2 != 0 {
                return Err(DatasetError::MisalignedBinary {
                    path: path_str,
                    detail: format!("read {bytes_read} trailing bytes at offset {batch_start}"),
                });
            }
            if attempt == 0 {
                // Rewind to beginning on EOF
                self.file
                    .seek(SeekFrom::Start(0))
                    .map_err(|source| DatasetError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                self.cursor = 0;
            }
        }
        Err(DatasetError::InsufficientData {
            path: path_str,
            available: file_len,
            required: byte_count as u64,
            seq_len,
            unit: "bytes",
        })
    }
}

/// Streaming raw-text dataset that deterministically tokenizes UTF-8 text chunks
/// using the selected [`Tokenizer`] (e.g. GPT-2 BPE, HuggingFace BPE, or CharTokenizer).
pub struct TokenizedTextStream {
    file: std::fs::File,
    file_path: PathBuf,
    file_sha256: String,
    tokenizer: Arc<dyn Tokenizer>,
    vocab_size: usize,
    cursor: u64,
    byte_offset: u64,
    carry: Vec<u8>,
    buffer: VecDeque<u32>,
    eof_reached: bool,
}

impl TokenizedTextStream {
    const CHUNK_BYTES: usize = 1024 * 1024;

    pub fn open<P: AsRef<Path>>(
        path: P,
        tokenizer: Arc<dyn Tokenizer>,
        vocab_size: usize,
    ) -> Result<Self, DatasetError> {
        let file_path = path.as_ref().to_path_buf();
        let path_str = file_path.display().to_string();
        let mut file = std::fs::File::open(&file_path).map_err(|source| DatasetError::Io {
            path: path_str.clone(),
            source,
        })?;
        let file_sha256 = hash_open_file(&mut file, &path_str)?;
        file.seek(SeekFrom::Start(0))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        Ok(Self {
            file,
            file_path,
            file_sha256,
            tokenizer,
            vocab_size,
            cursor: 0,
            byte_offset: 0,
            carry: Vec::new(),
            buffer: VecDeque::new(),
            eof_reached: false,
        })
    }

    fn reset_to_start(&mut self) -> Result<(), DatasetError> {
        let path_str = self.file_path.display().to_string();
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|source| DatasetError::Io {
                path: path_str,
                source,
            })?;
        self.cursor = 0;
        self.byte_offset = 0;
        self.carry.clear();
        self.buffer.clear();
        self.eof_reached = false;
        Ok(())
    }

    fn encode_slice_into_buffer(
        &mut self,
        slice_len: usize,
        chunk_offset: u64,
    ) -> Result<(), DatasetError> {
        let path_str = self.file_path.display().to_string();
        let text = std::str::from_utf8(&self.carry[..slice_len]).map_err(|err| {
            DatasetError::InvalidUtf8 {
                path: path_str.clone(),
                offset: chunk_offset + err.valid_up_to() as u64,
                detail: err.to_string(),
            }
        })?;
        let ids = self.tokenizer.encode_checked(text).map_err(|detail| {
            DatasetError::TokenizerFailure {
                path: path_str.clone(),
                tokenizer_id: self.tokenizer.identity(),
                detail,
            }
        })?;
        for tok in ids {
            if tok as usize >= self.vocab_size {
                return Err(DatasetError::TokenOutOfRange {
                    path: path_str,
                    offset: chunk_offset,
                    token_id: tok,
                    vocab_size: self.vocab_size,
                });
            }
            self.buffer.push_back(tok);
        }
        Ok(())
    }

    fn fill_next_chunk(&mut self) -> Result<(), DatasetError> {
        if self.eof_reached {
            return Ok(());
        }
        let path_str = self.file_path.display().to_string();
        let mut read_buf = vec![0u8; Self::CHUNK_BYTES];
        loop {
            let n = match self.file.read(&mut read_buf) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(source) => {
                    return Err(DatasetError::Io {
                        path: path_str,
                        source,
                    });
                }
            };
            if n == 0 {
                if !self.carry.is_empty() {
                    let len = self.carry.len();
                    let chunk_offset = self.byte_offset;
                    self.encode_slice_into_buffer(len, chunk_offset)?;
                    self.byte_offset += len as u64;
                    self.carry.clear();
                }
                self.eof_reached = true;
                return Ok(());
            }

            self.carry.extend_from_slice(&read_buf[..n]);
            let valid_end = match std::str::from_utf8(&self.carry) {
                Ok(_) => self.carry.len(),
                Err(err) if err.error_len().is_none() => err.valid_up_to(),
                Err(err) => {
                    return Err(DatasetError::InvalidUtf8 {
                        path: path_str,
                        offset: self.byte_offset + err.valid_up_to() as u64,
                        detail: err.to_string(),
                    });
                }
            };
            if valid_end == 0 {
                continue;
            }
            let split = self.carry[..valid_end]
                .iter()
                .rposition(|&b| b == b'\n')
                .map(|pos| pos + 1)
                .filter(|&pos| pos > 0)
                .unwrap_or(valid_end);
            let chunk_offset = self.byte_offset;
            self.encode_slice_into_buffer(split, chunk_offset)?;
            self.carry.drain(..split);
            self.byte_offset += split as u64;
            if !self.buffer.is_empty() {
                return Ok(());
            }
        }
    }
}

impl TokenStream for TokenizedTextStream {
    fn identity(&self) -> String {
        format!("{}|tok:{}", self.file_sha256, self.tokenizer.identity())
    }

    fn source_path(&self) -> Option<PathBuf> {
        std::fs::canonicalize(&self.file_path).ok()
    }

    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        self.reset_to_start()?;
        let mut remaining = cursor;
        while remaining > 0 {
            if self.buffer.is_empty() {
                if self.eof_reached {
                    let available = cursor - remaining;
                    return Err(DatasetError::InvalidCursor {
                        path: self.file_path.display().to_string(),
                        cursor,
                        detail: format!(
                            "token cursor {cursor} exceeds tokenized corpus length ({available} tokens)"
                        ),
                    });
                }
                self.fill_next_chunk()?;
                continue;
            }
            let drop_count = (remaining as usize).min(self.buffer.len());
            self.buffer.drain(..drop_count);
            remaining -= drop_count as u64;
        }
        self.cursor = cursor;
        Ok(())
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        if seq_len == 0 {
            return Err(DatasetError::InvalidSeqLen { seq_len });
        }
        let path_str = self.file_path.display().to_string();
        while self.buffer.len() < seq_len + 1 && !self.eof_reached {
            self.fill_next_chunk()?;
        }
        if self.buffer.len() < seq_len + 1 {
            if self.cursor == 0 {
                return Err(DatasetError::InsufficientData {
                    path: path_str,
                    available: self.buffer.len() as u64,
                    required: (seq_len + 1) as u64,
                    seq_len,
                    unit: "tokens",
                });
            }
            self.reset_to_start()?;
            while self.buffer.len() < seq_len + 1 && !self.eof_reached {
                self.fill_next_chunk()?;
            }
            if self.buffer.len() < seq_len + 1 {
                return Err(DatasetError::InsufficientData {
                    path: path_str,
                    available: self.buffer.len() as u64,
                    required: (seq_len + 1) as u64,
                    seq_len,
                    unit: "tokens",
                });
            }
        }

        let inputs: Vec<u32> = self.buffer.iter().take(seq_len).copied().collect();
        let targets: Vec<u32> = self.buffer.iter().skip(1).take(seq_len).copied().collect();
        self.buffer.drain(..seq_len);
        self.cursor += seq_len as u64;
        Ok((inputs, targets))
    }
}

fn hash_open_file(file: &mut std::fs::File, path_str: &str) -> Result<String, DatasetError> {
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 65536];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hasher.update(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(source) => {
                return Err(DatasetError::Io {
                    path: path_str.to_string(),
                    source,
                });
            }
        }
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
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

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        (**self).seek(cursor)
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        (**self).next_batch(seq_len)
    }

    fn source_descriptors(&self) -> Vec<SourceDescriptor> {
        (**self).source_descriptors()
    }

    fn last_batch_source(&self) -> Option<String> {
        (**self).last_batch_source()
    }

    fn replay_coverage(&self) -> Option<ReplayCoverage> {
        (**self).replay_coverage()
    }

    fn restore_source_cursors(
        &mut self,
        accounting: &TrainingAccounting,
    ) -> Result<(), DatasetError> {
        (**self).restore_source_cursors(accounting)
    }
}

/// Computes the SHA-256 hex digest (`sha256:<hex>`) of `path`, surfacing I/O failures.
pub fn try_file_identity(path: &Path) -> Result<String, DatasetError> {
    let path_str = path.display().to_string();
    let mut file = std::fs::File::open(path).map_err(|source| DatasetError::Io {
        path: path_str.clone(),
        source,
    })?;
    hash_open_file(&mut file, &path_str)
}

pub fn file_identity(path: &Path) -> String {
    try_file_identity(path).unwrap_or_else(|_| format!("unreadable:{}", path.display()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DatasetFormat {
    RawText,
    PretokenizedBin,
    JsonLines,
    JsonCorpus,
    DatasetManifest,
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
            DatasetFormat::DatasetManifest => "Dataset Manifest",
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
    #[serde(default)]
    pub skipped_lines: usize,
}

/// Durable catalog record created by the one-click dataset import pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetImportManifest {
    pub version: u32,
    pub dataset_id: String,
    pub label: String,
    pub created_unix_ms: u64,
    pub original_source: PathBuf,
    pub imported_source: PathBuf,
    pub source_format: String,
    pub source_size_bytes: u64,
    pub source_sha256: String,
    pub tokenizer_strategy: String,
    pub tokenizer_kind: String,
    pub tokenizer_id: String,
    pub tokenizer_vocab_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_artifact: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_artifact_sha256: Option<String>,
    pub tokenized_file: PathBuf,
    pub tokenized_meta_file: PathBuf,
    pub tokenized_sha256: String,
    pub token_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetImportResult {
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub imported_source_path: PathBuf,
    pub tokenized_path: PathBuf,
    pub manifest: DatasetImportManifest,
}

/// Sidecar manifest written alongside `.bin` token datasets (`<name>.bin.meta.json`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BinaryDatasetMeta {
    pub version: u32,
    pub vocab_size: usize,
    pub tokenizer_id: String,
    pub tokenizer_kind: String,
    pub token_count: u64,
    pub bin_sha256: String,
}

impl BinaryDatasetMeta {
    /// True when the sidecar was written for the tokenizer-free byte-patch codec.
    pub fn is_byte_patch(&self) -> bool {
        self.tokenizer_id.starts_with("byte-patch:")
    }

    /// Sidecar for a raw-byte (`byte-patch`) token file.
    pub fn for_byte_patch(token_count: u64, bin_sha256: String) -> Self {
        Self {
            version: 1,
            vocab_size: crate::training::byte_patch::BYTE_PATCH_VOCAB_SIZE,
            tokenizer_id: crate::training::byte_patch::BYTE_PATCH_IDENTITY.into(),
            tokenizer_kind: "byte-patch".into(),
            token_count,
            bin_sha256,
        }
    }

    /// A pre-tokenized `.bin` may feed the byte-patch codec only if it holds raw bytes:
    /// a byte-patch sidecar or the legacy `byte:` identity. BPE/char/HF corpora are
    /// rejected so a subword id stream is never reinterpreted as bytes.
    pub fn validate_for_byte_patch(&self) -> Result<(), String> {
        if self.tokenizer_id.starts_with("byte-patch:") || self.tokenizer_id.starts_with("byte:") {
            Ok(())
        } else {
            Err(format!(
                "binary dataset tokenizer '{}' is not a raw-byte stream; the byte-patch codec requires byte-patch:* or byte:* data (or a raw text file)",
                self.tokenizer_id
            ))
        }
    }

    pub fn meta_path_for(bin_path: &Path) -> PathBuf {
        let mut os = bin_path.as_os_str().to_os_string();
        os.push(".meta.json");
        PathBuf::from(os)
    }

    pub fn write_atomic(bin_path: &Path, meta: &Self) -> Result<PathBuf, std::io::Error> {
        let meta_path = Self::meta_path_for(bin_path);
        let parent = meta_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let file_name = meta_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.bin.meta.json");
        let temp_path = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
        let bytes = serde_json::to_vec_pretty(meta)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let write_res: std::io::Result<()> = (|| {
            let mut f = std::fs::File::create(&temp_path)?;
            f.write_all(&bytes)?;
            f.write_all(b"\n")?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&temp_path, &meta_path) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(meta_path)
    }

    pub fn load_for(bin_path: &Path) -> Result<Option<Self>, DatasetError> {
        let meta_path = Self::meta_path_for(bin_path);
        if !meta_path.exists() {
            return Ok(None);
        }
        let path_str = meta_path.display().to_string();
        let bytes = std::fs::read(&meta_path).map_err(|source| DatasetError::Io {
            path: path_str.clone(),
            source,
        })?;
        let meta: Self =
            serde_json::from_slice(&bytes).map_err(|e| DatasetError::MisalignedBinary {
                path: path_str,
                detail: format!("invalid binary dataset metadata sidecar: {e}"),
            })?;

        if meta.version != 1 {
            return Err(DatasetError::MisalignedBinary {
                path: meta_path.display().to_string(),
                detail: format!(
                    "unsupported binary dataset metadata version {}",
                    meta.version
                ),
            });
        }
        if meta.vocab_size == 0 {
            return Err(DatasetError::MisalignedBinary {
                path: meta_path.display().to_string(),
                detail: "binary dataset metadata vocab_size must be positive".into(),
            });
        }

        let bin_len = std::fs::metadata(bin_path)
            .map_err(|source| DatasetError::Io {
                path: bin_path.display().to_string(),
                source,
            })?
            .len();
        if bin_len == 0 || meta.token_count == 0 {
            return Err(DatasetError::MisalignedBinary {
                path: bin_path.display().to_string(),
                detail: "binary dataset is empty".into(),
            });
        }
        if bin_len % 2 != 0 {
            return Err(DatasetError::MisalignedBinary {
                path: bin_path.display().to_string(),
                detail: format!("byte length {bin_len} is not a multiple of 2"),
            });
        }
        let actual_token_count = bin_len / 2;
        if meta.token_count != actual_token_count {
            return Err(DatasetError::MisalignedBinary {
                path: bin_path.display().to_string(),
                detail: format!(
                    "metadata token_count={} does not match binary token count {actual_token_count}",
                    meta.token_count
                ),
            });
        }
        let actual_sha256 = try_file_identity(bin_path)?;
        if meta.bin_sha256 != actual_sha256 {
            return Err(DatasetError::MisalignedBinary {
                path: bin_path.display().to_string(),
                detail: format!(
                    "metadata bin_sha256={} does not match actual {actual_sha256}",
                    meta.bin_sha256
                ),
            });
        }
        Ok(Some(meta))
    }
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

fn dataset_error_to_io(error: DatasetError) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, error)
}

fn dataset_slug(label: &str) -> Result<String, std::io::Error> {
    let mut slug = String::new();
    let mut last_was_separator = false;
    for character in label.trim().chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
            last_was_separator = false;
        } else if matches!(character, '-' | '_' | ' ' | '.')
            && !slug.is_empty()
            && !last_was_separator
        {
            slug.push('-');
            last_was_separator = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Dataset label must contain at least one ASCII letter or number",
        ));
    }
    Ok(slug)
}

impl DatasetManager {
    /// Copies, verifies, tokenizes, and catalogs a text/JSONL source as one atomic import.
    /// Existing catalog entries are never overwritten and the original source is untouched.
    pub fn import_and_tokenize<P1: AsRef<Path>, P2: AsRef<Path>, F>(
        source: P1,
        catalog_dir: P2,
        label: &str,
        tokenizer_strategy: &str,
        tokenizer: &dyn Tokenizer,
        tokenizer_artifact: Option<&Path>,
        progress: F,
    ) -> Result<DatasetImportResult, std::io::Error>
    where
        F: FnMut(usize, usize),
    {
        let source = source.as_ref();
        let catalog_dir = catalog_dir.as_ref();
        if !source.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Dataset source not found: {}", source.display()),
            ));
        }
        let extension = source
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !matches!(extension.as_str(), "txt" | "text" | "md" | "jsonl") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "One-click import supports text, Markdown, and JSONL sources; got .{extension}"
                ),
            ));
        }

        let dataset_id = dataset_slug(label)?;
        std::fs::create_dir_all(catalog_dir)?;
        let final_dir = catalog_dir.join(&dataset_id);
        if final_dir.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "Dataset label '{dataset_id}' already exists at {}; choose a new label",
                    final_dir.display()
                ),
            ));
        }

        let temp_dir =
            catalog_dir.join(format!(".{dataset_id}.{}.importing", uuid::Uuid::new_v4()));
        std::fs::create_dir(&temp_dir)?;
        let import_result = (|| -> Result<DatasetImportResult, std::io::Error> {
            let source_name = format!("{dataset_id}.source.{extension}");
            let bin_name = format!("{dataset_id}.tokens.bin");
            let manifest_name = format!("{dataset_id}.dataset.json");
            let imported_source = temp_dir.join(&source_name);
            let tokenized_path = temp_dir.join(&bin_name);

            let source_sha256 = try_file_identity(source).map_err(dataset_error_to_io)?;
            let source_size_bytes = std::fs::metadata(source)?.len();
            std::fs::copy(source, &imported_source)?;
            std::fs::OpenOptions::new()
                .read(true)
                .open(&imported_source)?
                .sync_all()?;
            let copied_sha256 = try_file_identity(&imported_source).map_err(dataset_error_to_io)?;
            if copied_sha256 != source_sha256 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "SHA-256 verification failed after copying {} (source {source_sha256}, copy {copied_sha256})",
                        source.display()
                    ),
                ));
            }

            let (tokenizer_artifact_rel, artifact_sha256) = if let Some(artifact) =
                tokenizer_artifact
            {
                if !artifact.is_file() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("Tokenizer artifact not found: {}", artifact.display()),
                    ));
                }
                let requested_name = artifact
                    .file_name()
                    .and_then(|name| name.to_str())
                    .filter(|name| !name.is_empty())
                    .unwrap_or("tokenizer.json");
                let artifact_name = if [
                    source_name.as_str(),
                    bin_name.as_str(),
                    manifest_name.as_str(),
                ]
                .contains(&requested_name)
                {
                    "tokenizer.json"
                } else {
                    requested_name
                };
                let imported_artifact = temp_dir.join(artifact_name);
                let source_artifact_sha256 =
                    try_file_identity(artifact).map_err(dataset_error_to_io)?;
                std::fs::copy(artifact, &imported_artifact)?;
                std::fs::OpenOptions::new()
                    .read(true)
                    .open(&imported_artifact)?
                    .sync_all()?;
                let copied_artifact_sha256 =
                    try_file_identity(&imported_artifact).map_err(dataset_error_to_io)?;
                if copied_artifact_sha256 != source_artifact_sha256 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "SHA-256 verification failed after copying tokenizer artifact {} (source {source_artifact_sha256}, copy {copied_artifact_sha256})",
                            artifact.display()
                        ),
                    ));
                }
                (
                    Some(PathBuf::from(artifact_name)),
                    Some(copied_artifact_sha256),
                )
            } else {
                (None, None)
            };

            let stats =
                Self::tokenize_to_bin(&imported_source, &tokenized_path, tokenizer, progress)?;
            let binary_meta = BinaryDatasetMeta::load_for(&tokenized_path)
                .map_err(dataset_error_to_io)?
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Tokenized dataset metadata was not created",
                    )
                })?;
            let created_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let manifest = DatasetImportManifest {
                version: 1,
                dataset_id: dataset_id.clone(),
                label: label.trim().to_string(),
                created_unix_ms,
                original_source: source.to_path_buf(),
                imported_source: PathBuf::from(&source_name),
                source_format: extension.clone(),
                source_size_bytes,
                source_sha256,
                tokenizer_strategy: tokenizer_strategy.to_string(),
                tokenizer_kind: tokenizer.kind().to_string(),
                tokenizer_id: tokenizer.identity(),
                tokenizer_vocab_size: tokenizer.vocab_size(),
                tokenizer_artifact: tokenizer_artifact_rel,
                tokenizer_artifact_sha256: artifact_sha256,
                tokenized_file: PathBuf::from(&bin_name),
                tokenized_meta_file: PathBuf::from(format!("{bin_name}.meta.json")),
                tokenized_sha256: binary_meta.bin_sha256,
                token_count: stats.total_tokens as u64,
            };
            let manifest_path = temp_dir.join(&manifest_name);
            let bytes = serde_json::to_vec_pretty(&manifest)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
            let mut manifest_file = std::fs::File::create(&manifest_path)?;
            manifest_file.write_all(&bytes)?;
            manifest_file.write_all(b"\n")?;
            manifest_file.sync_all()?;
            if let Ok(dir) = std::fs::File::open(&temp_dir) {
                let _ = dir.sync_all();
            }

            Ok(DatasetImportResult {
                dataset_dir: final_dir.clone(),
                manifest_path: final_dir.join(&manifest_name),
                imported_source_path: final_dir.join(&source_name),
                tokenized_path: final_dir.join(&bin_name),
                manifest,
            })
        })();

        match import_result {
            Ok(result) => {
                if let Err(err) = std::fs::rename(&temp_dir, &final_dir) {
                    let _ = std::fs::remove_dir_all(&temp_dir);
                    return Err(err);
                }
                if let Ok(dir) = std::fs::File::open(catalog_dir) {
                    let _ = dir.sync_all();
                }
                Ok(result)
            }
            Err(err) => {
                let _ = std::fs::remove_dir_all(&temp_dir);
                Err(err)
            }
        }
    }

    fn is_ignored_scan_dir(name: &str) -> bool {
        let n = name.to_lowercase();
        n.starts_with('.')
            || n.starts_with("zigma-")
            || matches!(
                n.as_str(),
                "target"
                    | "src"
                    | "vendor"
                    | "node_modules"
                    | "scripts"
                    | "docs"
                    | "checkpoints"
                    | "models"
                    | "android"
                    | "proto"
            )
    }

    fn is_ignored_scan_file(path: &Path) -> bool {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_lowercase();
        if name.starts_with('.') || name.ends_with(".meta.json") {
            return true;
        }
        if matches!(
            name.as_str(),
            "agents.md"
                | "readme.md"
                | "claude.md"
                | "copilot-instructions.md"
                | "license"
                | "license.md"
                | "cargo.toml"
                | "cargo.lock"
                | "package.json"
                | "package-lock.json"
                | "checkpoint.json"
                | "manifest.sha256"
        ) {
            return true;
        }
        const BAD: [&str; 18] = [
            ".rs", ".py", ".sh", ".toml", ".lock", ".mm", ".cu", ".zig", ".kt", ".kts", ".xml",
            ".plist", ".proto", ".png", ".jpg", ".jpeg", ".webp", ".dmg",
        ];
        BAD.iter().any(|e| name.ends_with(e)) || name.ends_with(".icns")
    }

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
                if Self::is_ignored_scan_file(&path) {
                    continue;
                }
                if let Ok(meta) = Self::inspect_file(&path, false) {
                    results.push(meta);
                }
            } else if path.is_dir() {
                // Scan 1 level of subdirectories (e.g. data/bpe8k/...)
                let dir_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if Self::is_ignored_scan_dir(dir_name) {
                    continue;
                }
                if let Ok(sub_entries) = std::fs::read_dir(&path) {
                    for sub in sub_entries.flatten() {
                        let sub_path = sub.path();
                        if sub_path.is_file() && !Self::is_ignored_scan_file(&sub_path) {
                            if let Ok(meta) = Self::inspect_file(&sub_path, false) {
                                results.push(meta);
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
                DatasetFormat::DatasetManifest => 4,
                DatasetFormat::TokenizerSpec => 5,
                DatasetFormat::WeightsSafetensors => 6,
                DatasetFormat::Unknown(_) => 7,
            };
            rank(&a.format)
                .cmp(&rank(&b.format))
                .then_with(|| a.file_name.cmp(&b.file_name))
        });

        results
    }

    /// Inspects a single file and extracts format, token counts, snippet, and optional SHA256.
    pub fn inspect_file<P: AsRef<Path>>(
        path: P,
        compute_sha256: bool,
    ) -> Result<DatasetMetadata, std::io::Error> {
        let p = path.as_ref();
        let metadata = std::fs::metadata(p)?;
        let size_bytes = metadata.len();
        let file_name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let format = match ext.as_str() {
            "bin" => DatasetFormat::PretokenizedBin,
            "txt" | "text" | "md" => DatasetFormat::RawText,
            "jsonl" => DatasetFormat::JsonLines,
            "json" => {
                if file_name.ends_with(".dataset.json") {
                    DatasetFormat::DatasetManifest
                } else if file_name.contains("vocab") || file_name.contains("tokenizer") {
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
                    error_message = Some(
                        "Binary dataset byte length is not a multiple of 2 (u16 little-endian)"
                            .into(),
                    );
                }
                token_count_estimate = size_bytes / 2;
                if let Ok(mut f) = std::fs::File::open(p) {
                    let mut buf = [0u8; 32];
                    if let Ok(n) = f.read(&mut buf) {
                        let sample: Vec<String> = buf[..n]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| u16::from_le_bytes(*c).to_string())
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
            DatasetFormat::JsonCorpus
            | DatasetFormat::DatasetManifest
            | DatasetFormat::TokenizerSpec => {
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
            try_file_identity(p).ok()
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

    /// Pre-tokenizes a raw text or JSONL dataset into a compact little-endian u16 binary dataset (.bin)
    /// atomically via a temporary file + sidecar `.bin.meta.json`.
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
        let in_ref = input_path.as_ref();
        let out_ref = output_bin_path.as_ref();

        if in_ref == out_ref {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Source input dataset and destination binary output paths must be distinct",
            ));
        }

        let is_jsonl = in_ref
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));

        let in_file = std::fs::File::open(in_ref)?;
        let total_bytes = in_file.metadata()?.len() as usize;
        if total_bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Input dataset {} is empty (0 bytes); refusing to create empty binary dataset",
                    in_ref.display()
                ),
            ));
        }
        let mut reader = BufReader::with_capacity(128 * 1024, in_file);

        let out_parent = out_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(out_parent)?;
        let out_name = out_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.bin");
        let temp_path = out_parent.join(format!(".{out_name}.{}.tmp", uuid::Uuid::new_v4()));

        let write_result: Result<(usize, usize, usize, String), std::io::Error> = (|| {
            let out_file = std::fs::File::create(&temp_path)?;
            let mut writer = BufWriter::with_capacity(512 * 1024, out_file);
            let mut bin_hasher = Sha256::new();

            let mut line = String::new();
            let mut bytes_read = 0usize;
            let mut line_number = 0usize;
            let mut total_tokens = 0usize;
            let mut skipped_lines = 0usize;
            let mut last_reported = 0usize;

            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                bytes_read += n;
                line_number += 1;

                let text_to_encode = if is_jsonl {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value: serde_json::Value = serde_json::from_str(&line).map_err(|err| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "Malformed JSONL record at line {} in {}: {err}",
                                line_number,
                                in_ref.display()
                            ),
                        )
                    })?;
                    match extract_text_from_json_value(&value) {
                        Some(clean) => format!("{clean}\n\n"),
                        None => {
                            skipped_lines += 1;
                            continue;
                        }
                    }
                } else {
                    line.clone()
                };

                let tokens = tokenizer.encode_checked(&text_to_encode).map_err(|err| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Tokenizer failed during binary conversion: {err}"),
                    )
                })?;
                for tok in tokens {
                    if tok > 65535 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "Token ID {tok} exceeds u16 range (max 65535) for binary stream"
                            ),
                        ));
                    }
                    let bytes = (tok as u16).to_le_bytes();
                    writer.write_all(&bytes)?;
                    bin_hasher.update(bytes);
                    total_tokens += 1;
                }

                if bytes_read.saturating_sub(last_reported) >= 1024 * 1024 {
                    progress(bytes_read, total_bytes);
                    last_reported = bytes_read;
                }
            }

            if total_tokens == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Tokenization produced zero tokens from {} (skipped_lines={skipped_lines}); refusing to create empty binary dataset",
                        in_ref.display()
                    ),
                ));
            }

            writer.flush()?;
            let handle = writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            handle.sync_all()?;
            progress(total_bytes, total_bytes);
            Ok((
                total_tokens,
                bytes_read,
                skipped_lines,
                format!("sha256:{:x}", bin_hasher.finalize()),
            ))
        })();

        let (total_tokens, bytes_read, skipped_lines, bin_sha256) = match write_result {
            Ok(ok) => ok,
            Err(err) => {
                let _ = std::fs::remove_file(&temp_path);
                return Err(err);
            }
        };

        if let Err(err) = std::fs::rename(&temp_path, out_ref) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }
        if let Ok(dir) = std::fs::File::open(out_parent) {
            let _ = dir.sync_all();
        }
        let meta = BinaryDatasetMeta {
            version: 1,
            vocab_size: tokenizer.vocab_size(),
            tokenizer_id: tokenizer.identity(),
            tokenizer_kind: tokenizer.kind().to_string(),
            token_count: total_tokens as u64,
            bin_sha256,
        };
        BinaryDatasetMeta::write_atomic(out_ref, &meta)?;

        let elapsed = start.elapsed();
        let duration_ms = elapsed.as_millis().max(1) as u64;
        let tok_per_sec = (total_tokens as f64) / (elapsed.as_secs_f64().max(0.001));

        Ok(TokenizeStats {
            total_tokens,
            total_bytes_read: bytes_read as u64,
            output_bytes: (total_tokens * 2) as u64,
            duration_ms,
            tok_per_sec,
            skipped_lines,
        })
    }

    /// Pre-tokenizes a raw text or JSONL dataset into a little-endian `u16` binary dataset (`.bin`)
    /// by offloading batch BPE/HF tokenization to a remote Zigma worker node over gRPC (`TokenizeBatch`).
    /// The tokenizer JSON is uploaded once (or on cache miss) and cached in memory on the worker.
    #[allow(clippy::too_many_arguments)]
    pub fn tokenize_to_bin_remote<P1: AsRef<Path>, P2: AsRef<Path>, F>(
        input_path: P1,
        output_bin_path: P2,
        worker_endpoint: &str,
        auth_token: Option<&str>,
        tokenizer_path: Option<&Path>,
        strategy: Option<&str>,
        vocab_size_hint: Option<usize>,
        mut progress: F,
    ) -> Result<(TokenizeStats, String), std::io::Error>
    where
        F: FnMut(usize, usize),
    {
        let start = Instant::now();
        let in_ref = input_path.as_ref();
        let out_ref = output_bin_path.as_ref();

        if in_ref == out_ref {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Source input dataset and destination binary output paths must be distinct",
            ));
        }

        let (tokenizer_id, tokenizer_json, remote_strategy, tokenizer_kind) = if let Some(
            tok_path,
        ) = tokenizer_path
        {
            let bytes = std::fs::read(tok_path)?;
            let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
            (digest, bytes, String::new(), "hf".to_string())
        } else {
            let strat = match (strategy, vocab_size_hint) {
                (Some(s), _) if !s.trim().is_empty() => s.trim().to_ascii_lowercase(),
                (_, Some(256)) => "byte".to_string(),
                (_, None | Some(50257)) => "gpt2".to_string(),
                (_, Some(other)) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "Cannot remotely pre-tokenize for vocab_size={other} without a tokenizer.json path"
                        ),
                    ));
                }
            };
            (
                format!("strategy:{strat}"),
                Vec::new(),
                strat.clone(),
                strat,
            )
        };

        let is_jsonl = in_ref
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));

        let in_file = std::fs::File::open(in_ref)?;
        let total_bytes = in_file.metadata()?.len() as usize;
        if total_bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Input dataset {} is empty (0 bytes); refusing to create empty binary dataset",
                    in_ref.display()
                ),
            ));
        }
        let mut reader = BufReader::with_capacity(128 * 1024, in_file);

        let endpoint = worker_endpoint.trim().to_string();
        let token_opt = auth_token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());

        // Run the gRPC client on a dedicated OS thread with its own single-threaded Tokio runtime
        // so this function is safe whether called from a plain sync thread (zigma-ui) or from
        // inside an existing #[tokio::main] runtime (zigma-cli).
        let (req_tx, req_rx) =
            std::sync::mpsc::sync_channel::<crate::zgeneration::TokenizeBatchRequest>(1);
        let (resp_tx, resp_rx) = std::sync::mpsc::sync_channel::<
            Result<crate::zgeneration::TokenizeBatchResponse, String>,
        >(1);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let endpoint_bg = endpoint.clone();
        let grpc_thread = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = init_tx.send(Err(format!("Failed to build Tokio runtime: {e}")));
                    return;
                }
            };
            let mut client = match rt.block_on(
                crate::training::distributed::DistributedCoordinatorClient::connect_with_token(
                    endpoint_bg.clone(),
                    token_opt,
                ),
            ) {
                Ok(c) => c,
                Err(e) => {
                    let _ = init_tx.send(Err(format!(
                        "Failed to connect to remote tokenizer node {endpoint_bg}: {e}"
                    )));
                    return;
                }
            };
            let _ = init_tx.send(Ok(()));
            while let Ok(req) = req_rx.recv() {
                let res = rt
                    .block_on(client.tokenize_batch(req))
                    .map_err(|e| e.to_string());
                if resp_tx.send(res).is_err() {
                    break;
                }
            }
        });

        match init_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => {
                let _ = grpc_thread.join();
                return Err(std::io::Error::new(std::io::ErrorKind::NotConnected, msg));
            }
            Err(_) => {
                let _ = grpc_thread.join();
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    format!(
                        "Remote tokenizer client thread terminated while connecting to {endpoint}"
                    ),
                ));
            }
        }

        let send_rpc = |req: crate::zgeneration::TokenizeBatchRequest| -> Result<crate::zgeneration::TokenizeBatchResponse, String> {
            req_tx
                .send(req)
                .map_err(|_| format!("Remote tokenizer channel closed for {endpoint}"))?;
            resp_rx
                .recv()
                .map_err(|_| format!("Remote tokenizer response channel closed for {endpoint}"))?
        };

        let out_parent = out_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(out_parent)?;
        let out_name = out_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("dataset.bin");
        let temp_path = out_parent.join(format!(".{out_name}.{}.tmp", uuid::Uuid::new_v4()));

        const BATCH_TARGET_BYTES: usize = 256 * 1024;
        const BATCH_MAX_LINES: usize = 512;

        type TokenizeWriteSummary = (usize, usize, usize, String, usize, String, String);
        let write_result: Result<TokenizeWriteSummary, std::io::Error> = (|| {
            let out_file = std::fs::File::create(&temp_path)?;
            let mut writer = BufWriter::with_capacity(512 * 1024, out_file);
            let mut bin_hasher = Sha256::new();

            let mut line = String::new();
            let mut batch: Vec<String> = Vec::with_capacity(BATCH_MAX_LINES);
            let mut batch_bytes = 0usize;
            let mut bytes_read = 0usize;
            let mut line_number = 0usize;
            let mut total_tokens = 0usize;
            let mut skipped_lines = 0usize;
            let mut sent_json_once = false;
            let mut reported_vocab = 0usize;
            let mut reported_identity = String::new();
            let mut device_label = endpoint.clone();

            let mut flush_batch = |texts: &mut Vec<String>| -> Result<(), std::io::Error> {
                if texts.is_empty() {
                    return Ok(());
                }
                let payload_texts = std::mem::take(texts);
                let first_send = !sent_json_once && !tokenizer_json.is_empty();
                let make_req = |include_json: bool, texts_vec: Vec<String>| {
                    crate::zgeneration::TokenizeBatchRequest {
                        tokenizer_id: tokenizer_id.clone(),
                        tokenizer_json: if include_json {
                            tokenizer_json.clone()
                        } else {
                            Vec::new()
                        },
                        tokenizer_path: String::new(),
                        strategy: remote_strategy.clone(),
                        texts: texts_vec,
                    }
                };

                let resp = match send_rpc(make_req(first_send, payload_texts.clone())) {
                    Ok(r) => {
                        if first_send {
                            sent_json_once = true;
                        }
                        r
                    }
                    Err(err)
                        if !tokenizer_json.is_empty() && err.contains("TOKENIZER_CACHE_MISS") =>
                    {
                        let r = send_rpc(make_req(true, payload_texts)).map_err(|e| {
                            std::io::Error::other(format!(
                                "Remote TokenizeBatch retry failed on {endpoint}: {e}"
                            ))
                        })?;
                        sent_json_once = true;
                        r
                    }
                    Err(err) => {
                        return Err(std::io::Error::other(format!(
                            "Remote TokenizeBatch failed on {endpoint}: {err}"
                        )));
                    }
                };

                if reported_vocab == 0 && resp.vocab_size > 0 {
                    reported_vocab = resp.vocab_size as usize;
                }
                if reported_identity.is_empty() && !resp.tokenizer_identity.is_empty() {
                    reported_identity = resp.tokenizer_identity;
                }
                if !resp.device_label.is_empty() {
                    device_label = resp.device_label;
                }

                for tok in resp.token_ids {
                    if tok > 65535 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "Token ID {tok} exceeds u16 range (max 65535) for binary stream"
                            ),
                        ));
                    }
                    let bytes = (tok as u16).to_le_bytes();
                    writer.write_all(&bytes)?;
                    bin_hasher.update(bytes);
                    total_tokens += 1;
                }
                Ok(())
            };

            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                bytes_read += n;
                line_number += 1;

                let text_to_encode = if is_jsonl {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value: serde_json::Value = serde_json::from_str(&line).map_err(|err| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "Malformed JSONL record at line {} in {}: {err}",
                                line_number,
                                in_ref.display()
                            ),
                        )
                    })?;
                    match extract_text_from_json_value(&value) {
                        Some(clean) => format!("{clean}\n\n"),
                        None => {
                            skipped_lines += 1;
                            continue;
                        }
                    }
                } else {
                    line.clone()
                };

                batch_bytes += text_to_encode.len();
                batch.push(text_to_encode);

                if batch_bytes >= BATCH_TARGET_BYTES || batch.len() >= BATCH_MAX_LINES {
                    flush_batch(&mut batch)?;
                    batch_bytes = 0;
                    progress(bytes_read, total_bytes);
                }
            }

            flush_batch(&mut batch)?;

            if total_tokens == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Remote tokenization produced zero tokens from {} (skipped_lines={skipped_lines}); refusing to create empty binary dataset",
                        in_ref.display()
                    ),
                ));
            }

            writer.flush()?;
            let handle = writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            handle.sync_all()?;
            progress(total_bytes, total_bytes);
            Ok((
                total_tokens,
                bytes_read,
                skipped_lines,
                format!("sha256:{:x}", bin_hasher.finalize()),
                reported_vocab,
                reported_identity,
                device_label,
            ))
        })();

        drop(req_tx);
        let _ = grpc_thread.join();

        let (
            total_tokens,
            bytes_read,
            skipped_lines,
            bin_sha256,
            reported_vocab,
            reported_identity,
            device_label,
        ) = match write_result {
            Ok(ok) => ok,
            Err(err) => {
                let _ = std::fs::remove_file(&temp_path);
                return Err(err);
            }
        };

        if let Err(err) = std::fs::rename(&temp_path, out_ref) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }
        if let Ok(dir) = std::fs::File::open(out_parent) {
            let _ = dir.sync_all();
        }
        let meta = BinaryDatasetMeta {
            version: 1,
            vocab_size: reported_vocab,
            tokenizer_id: if reported_identity.is_empty() {
                tokenizer_id
            } else {
                reported_identity
            },
            tokenizer_kind,
            token_count: total_tokens as u64,
            bin_sha256,
        };
        BinaryDatasetMeta::write_atomic(out_ref, &meta)?;

        let elapsed = start.elapsed();
        let duration_ms = elapsed.as_millis().max(1) as u64;
        let tok_per_sec = (total_tokens as f64) / (elapsed.as_secs_f64().max(0.001));

        Ok((
            TokenizeStats {
                total_tokens,
                total_bytes_read: bytes_read as u64,
                output_bytes: (total_tokens * 2) as u64,
                duration_ms,
                tok_per_sec,
                skipped_lines,
            },
            device_label,
        ))
    }

    /// Splits a text or JSONL dataset into disjoint, deduplicated train and validation sets.
    pub fn split_corpus<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        input_path: P1,
        train_path: P2,
        val_path: P3,
        train_ratio: f64,
    ) -> Result<SplitStats, std::io::Error> {
        let in_ref = input_path.as_ref();
        let train_ref = train_path.as_ref();
        let val_ref = val_path.as_ref();

        if in_ref == train_ref || in_ref == val_ref || train_ref == val_ref {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Input dataset, train split destination, and validation split destination must all be distinct paths",
            ));
        }

        let in_file = std::fs::File::open(in_ref)?;
        if in_file.metadata()?.len() == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Input dataset {} is empty (0 bytes); cannot split an empty file",
                    in_ref.display()
                ),
            ));
        }

        let is_jsonl = in_ref
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));

        let has_paragraph_breaks = if is_jsonl {
            false
        } else {
            let probe_file = std::fs::File::open(in_ref)?;
            let mut probe_reader = BufReader::with_capacity(64 * 1024, probe_file);
            let mut line = String::new();
            let mut saw_text = false;
            let mut saw_blank_after_text = false;
            let mut found = false;
            loop {
                line.clear();
                if probe_reader.read_line(&mut line)? == 0 {
                    break;
                }
                if line.trim().is_empty() {
                    if saw_text {
                        saw_blank_after_text = true;
                    }
                } else if saw_blank_after_text {
                    found = true;
                    break;
                } else {
                    saw_text = true;
                }
            }
            found
        };

        let train_parent = train_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let val_parent = val_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(train_parent)?;
        std::fs::create_dir_all(val_parent)?;

        let uid = uuid::Uuid::new_v4();
        let temp_train = train_parent.join(format!(
            ".{}.{uid}.tmp",
            train_ref
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("train.txt")
        ));
        let temp_val = val_parent.join(format!(
            ".{}.{uid}.tmp",
            val_ref
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("val.txt")
        ));

        let val_ratio = (1.0 - train_ratio).clamp(0.01, 0.50);
        let val_threshold = (val_ratio * 100.0).round() as u32;

        let split_res: Result<SplitStats, std::io::Error> = (|| {
            let in_file = std::fs::File::open(in_ref)?;
            let mut reader = BufReader::with_capacity(128 * 1024, in_file);

            let train_file = std::fs::File::create(&temp_train)?;
            let mut train_writer = BufWriter::with_capacity(256 * 1024, train_file);

            let val_file = std::fs::File::create(&temp_val)?;
            let mut val_writer = BufWriter::with_capacity(64 * 1024, val_file);

            let mut seen: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
            let mut train_records = 0usize;
            let mut val_records = 0usize;
            let mut train_bytes = 0u64;
            let mut val_bytes = 0u64;

            let sep_out = if has_paragraph_breaks { "\n\n" } else { "\n" };

            let mut route_record = |raw_record: &str| -> Result<(), std::io::Error> {
                let canonical = raw_record.trim();
                if canonical.is_empty() {
                    return Ok(());
                }
                let dedup_text = if is_jsonl {
                    let value: serde_json::Value =
                        serde_json::from_str(canonical).map_err(|err| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!("Malformed JSONL record in {}: {err}", in_ref.display()),
                            )
                        })?;
                    extract_text_from_json_value(&value)
                        .filter(|text| !text.trim().is_empty())
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "JSONL record in {} has no supported text fields",
                                    in_ref.display()
                                ),
                            )
                        })?
                } else {
                    canonical.to_string()
                };
                let digest: [u8; 32] = Sha256::digest(dedup_text.as_bytes()).into();
                if !seen.insert(digest) {
                    return Ok(());
                }
                let bucket = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 100;
                let suffix = sep_out.as_bytes();
                let body = canonical.as_bytes();
                if bucket < val_threshold {
                    val_writer.write_all(body)?;
                    val_writer.write_all(suffix)?;
                    val_records += 1;
                    val_bytes += (body.len() + suffix.len()) as u64;
                } else {
                    train_writer.write_all(body)?;
                    train_writer.write_all(suffix)?;
                    train_records += 1;
                    train_bytes += (body.len() + suffix.len()) as u64;
                }
                Ok(())
            };

            let mut line = String::new();
            if has_paragraph_breaks {
                let mut current_para = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line)?;
                    if n == 0 {
                        if !current_para.trim().is_empty() {
                            route_record(&current_para)?;
                        }
                        break;
                    }
                    if line.trim().is_empty() {
                        if !current_para.trim().is_empty() {
                            route_record(&current_para)?;
                            current_para.clear();
                        }
                    } else {
                        current_para.push_str(&line);
                    }
                }
            } else {
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line)?;
                    if n == 0 {
                        break;
                    }
                    route_record(&line)?;
                }
            }

            if train_records == 0 || val_records == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "Split produced an empty partition (train_records={train_records}, val_records={val_records}); provide more distinct records or adjust the ratio"
                    ),
                ));
            }

            train_writer.flush()?;
            val_writer.flush()?;
            train_writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?
                .sync_all()?;
            val_writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?
                .sync_all()?;

            Ok(SplitStats {
                train_records,
                val_records,
                train_bytes,
                val_bytes,
            })
        })();

        let stats = match split_res {
            Ok(stats) => stats,
            Err(err) => {
                let _ = std::fs::remove_file(&temp_train);
                let _ = std::fs::remove_file(&temp_val);
                return Err(err);
            }
        };

        if let Err(err) = std::fs::rename(&temp_train, train_ref) {
            let _ = std::fs::remove_file(&temp_train);
            let _ = std::fs::remove_file(&temp_val);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&temp_val, val_ref) {
            let _ = std::fs::remove_file(&temp_val);
            return Err(err);
        }
        Ok(stats)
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
        if raw_bytes.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Input corpus {} is empty (0 bytes); cannot split an empty file",
                    source_path.display()
                ),
            ));
        }

        if source_path == dest.join("train.txt") || source_path == dest.join("validation.txt") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Source corpus cannot be overwritten by split destination files in the same directory",
            ));
        }

        let mut hasher = Sha256::new();
        hasher.update(&raw_bytes);
        let source_sha256 = format!("{:x}", hasher.finalize());

        let text = std::str::from_utf8(&raw_bytes).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("UTF-8 decode error: {e}"),
            )
        })?;
        // Normalize line endings before identifying paragraph boundaries. A
        // corpus may contain both LF and CRLF separators; choosing one raw
        // separator would silently merge records from the other convention.
        let normalized_text = text.replace("\r\n", "\n").replace('\r', "\n");
        let normalized_sha256 = format!("{:x}", Sha256::digest(normalized_text.as_bytes()));

        let mut train: Vec<&str> = Vec::new();
        let mut validation: Vec<&str> = Vec::new();
        let mut seen: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
        let mut total_seen = 0usize;

        let val_ratio = val_ratio.clamp(0.01, 0.50);
        let val_threshold = (val_ratio * 100.0).round() as u32;

        for paragraph in normalized_text.split("\n\n") {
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

        let source_relative = std::env::current_dir()
            .ok()
            .and_then(|cwd| source_path.strip_prefix(cwd).ok())
            .and_then(|relative| relative.to_str())
            .map(str::to_string)
            .or_else(|| {
                source_path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "source".to_string());

        let manifest = serde_json::json!({
            "source": source_path.display().to_string(),
            "source_relative": source_relative,
            "source_sha256": source_sha256,
            "source_normalized_sha256": normalized_sha256,
            "normalization": "CRLF and CR converted to LF before splitting; outputs use LF",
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
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap_or_default(),
        )?;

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

    /// Extracts clean training text from a JSONL or JSON corpus (arrays, wrapped objects,
    /// instruction/response, chat, prompt/chosen, etc.).
    pub fn extract_jsonl_to_text<P1: AsRef<Path>, P2: AsRef<Path>>(
        jsonl_path: P1,
        txt_path: P2,
    ) -> Result<ExtractStats, std::io::Error> {
        Self::extract_jsonl_to_text_with_progress(jsonl_path, txt_path, |_, _| {})
    }

    /// Extracts clean training text from a JSONL or JSON corpus with progress reporting.
    pub fn extract_jsonl_to_text_with_progress<P1: AsRef<Path>, P2: AsRef<Path>, F>(
        jsonl_path: P1,
        txt_path: P2,
        mut progress: F,
    ) -> Result<ExtractStats, std::io::Error>
    where
        F: FnMut(usize, usize),
    {
        let in_ref = jsonl_path.as_ref();
        let out_ref = txt_path.as_ref();

        if in_ref == out_ref {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Source JSON/JSONL path and destination text path must be distinct",
            ));
        }

        let in_file = std::fs::File::open(in_ref)?;
        let total_bytes = in_file.metadata()?.len() as usize;
        if total_bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Input JSON/JSONL file {} is empty (0 bytes); cannot extract text",
                    in_ref.display()
                ),
            ));
        }

        let out_parent = out_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(out_parent)?;
        let out_name = out_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("extracted.txt");
        let temp_path = out_parent.join(format!(".{out_name}.{}.tmp", uuid::Uuid::new_v4()));

        let is_json_ext = in_ref
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

        let extract_res: Result<ExtractStats, std::io::Error> = (|| {
            let mut reader = BufReader::with_capacity(128 * 1024, in_file);
            let out_file = std::fs::File::create(&temp_path)?;
            let mut writer = BufWriter::with_capacity(256 * 1024, out_file);

            let mut records_extracted = 0usize;
            let mut lines_skipped = 0usize;
            let mut output_bytes = 0u64;

            let mut emit_value = |value: &serde_json::Value| -> Result<(), std::io::Error> {
                if let Some(clean_text) = extract_text_from_json_value(value) {
                    if clean_text.trim().len() >= 2 {
                        let formatted = format!("{}\n\n", clean_text);
                        let bytes = formatted.as_bytes();
                        writer.write_all(bytes)?;
                        output_bytes += bytes.len() as u64;
                        records_extracted += 1;
                        return Ok(());
                    }
                }
                lines_skipped += 1;
                Ok(())
            };

            // Peek first non-empty line to detect JSON arrays (`[...]`) or multi-line `.json` documents.
            let mut first_line = String::new();
            let mut first_line_number = 0usize;
            let mut bytes_read = 0usize;
            loop {
                first_line.clear();
                let n = reader.read_line(&mut first_line)?;
                if n == 0 {
                    break;
                }
                bytes_read += n;
                first_line_number += 1;
                let trimmed = first_line.trim_start_matches('\u{feff}').trim();
                if !trimmed.is_empty() {
                    break;
                }
            }

            let first_trimmed = first_line.trim_start_matches('\u{feff}').trim();
            let parse_whole_json_doc = first_trimmed.starts_with('[')
                || (first_trimmed.starts_with('{')
                    && (is_json_ext
                        || serde_json::from_str::<serde_json::Value>(first_trimmed).is_err()));

            if parse_whole_json_doc {
                // Reconstruct full JSON document from first line + remainder.
                let mut full_json = String::with_capacity(total_bytes);
                full_json.push_str(first_line.trim_start_matches('\u{feff}'));
                use std::io::Read;
                reader.read_to_string(&mut full_json)?;
                let root: serde_json::Value =
                    serde_json::from_str(full_json.trim()).map_err(|err| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("Failed to parse JSON document {}: {err}", in_ref.display()),
                        )
                    })?;

                let items_opt: Option<&[serde_json::Value]> = if let Some(arr) = root.as_array() {
                    Some(arr.as_slice())
                } else if let Some(obj) = root.as_object() {
                    [
                        "data", "records", "examples", "items", "rows", "samples", "train",
                        "dataset",
                    ]
                    .iter()
                    .find_map(|key| obj.get(*key).and_then(|v| v.as_array()).map(Vec::as_slice))
                } else {
                    None
                };

                if let Some(items) = items_opt {
                    let total_items = items.len().max(1);
                    for (idx, item) in items.iter().enumerate() {
                        emit_value(item)?;
                        if idx % 256 == 0 {
                            progress(idx + 1, total_items);
                        }
                    }
                    progress(total_items, total_items);
                } else {
                    emit_value(&root)?;
                    progress(total_bytes, total_bytes);
                }
            } else {
                // Standard line-delimited JSONL mode.
                let mut last_reported = 0usize;
                if !first_trimmed.is_empty() {
                    let value: serde_json::Value =
                        serde_json::from_str(first_trimmed).map_err(|err| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "Malformed JSONL record at line {first_line_number} in {}: {err}",
                                    in_ref.display()
                                ),
                            )
                        })?;
                    emit_value(&value)?;
                }

                let mut line = String::new();
                let mut line_number = first_line_number;
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line)?;
                    if n == 0 {
                        break;
                    }
                    bytes_read += n;
                    line_number += 1;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let value: serde_json::Value =
                        serde_json::from_str(trimmed).map_err(|err| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "Malformed JSONL record at line {line_number} in {}: {err}",
                                    in_ref.display()
                                ),
                            )
                        })?;
                    emit_value(&value)?;

                    if bytes_read.saturating_sub(last_reported) >= 512 * 1024 {
                        progress(bytes_read, total_bytes);
                        last_reported = bytes_read;
                    }
                }
                progress(total_bytes, total_bytes);
            }

            if records_extracted == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "JSON/JSONL extraction produced zero valid records from {} ({lines_skipped} skipped records); refusing to write empty document",
                        in_ref.display()
                    ),
                ));
            }

            writer.flush()?;
            let handle = writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            handle.sync_all()?;

            Ok(ExtractStats {
                records_extracted,
                lines_skipped,
                output_bytes,
            })
        })();

        let stats = match extract_res {
            Ok(s) => s,
            Err(err) => {
                let _ = std::fs::remove_file(&temp_path);
                return Err(err);
            }
        };

        if let Err(err) = std::fs::rename(&temp_path, out_ref) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }
        if let Ok(dir) = std::fs::File::open(out_parent) {
            let _ = dir.sync_all();
        }

        Ok(stats)
    }

    /// Validates a pre-tokenized binary dataset (.bin), ensuring alignment and checking bounds.
    pub fn validate_binary<P: AsRef<Path>>(
        path: P,
        vocab_size: usize,
    ) -> Result<BinValidationStats, std::io::Error> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Ok(BinValidationStats {
                total_tokens: 0,
                min_token: 0,
                max_token: 0,
                vocab_size,
                is_valid: false,
                error: Some("Invalid binary file: empty dataset".into()),
            });
        }
        if len % 2 != 0 {
            return Ok(BinValidationStats {
                total_tokens: 0,
                min_token: 0,
                max_token: 0,
                vocab_size,
                is_valid: false,
                error: Some(format!(
                    "Invalid binary file size ({len} bytes): odd byte count"
                )),
            });
        }

        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut buf = [0u8; 8192];
        let mut carry: Option<u8> = None;
        let mut total_tokens = 0usize;
        let mut min_token = u16::MAX;
        let mut max_token = 0u16;

        let mut push_pair = |b0: u8, b1: u8| -> Option<BinValidationStats> {
            let tok = u16::from_le_bytes([b0, b1]);
            if tok as usize >= vocab_size {
                return Some(BinValidationStats {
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
            None
        };

        loop {
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            let mut slice = &buf[..n];
            if let Some(prev) = carry.take() {
                if let Some(err_stats) = push_pair(prev, slice[0]) {
                    return Ok(err_stats);
                }
                slice = &slice[1..];
            }
            let (chunks, remainder) = slice.as_chunks::<2>();
            for &chunk in chunks {
                if let Some(err_stats) = push_pair(chunk[0], chunk[1]) {
                    return Ok(err_stats);
                }
            }
            if let Some(&rem) = remainder.first() {
                carry = Some(rem);
            }
        }
        if carry.is_some() {
            return Ok(BinValidationStats {
                total_tokens,
                min_token: if total_tokens > 0 { min_token } else { 0 },
                max_token,
                vocab_size,
                is_valid: false,
                error: Some("Invalid binary file size: trailing odd byte at EOF".into()),
            });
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
    extract_text_from_json_value(&val)
}

fn extract_text_from_json_value(val: &serde_json::Value) -> Option<String> {
    if let Some(obj) = val.as_object() {
        // DPO format: prompt + chosen
        if let (Some(p), Some(c)) = (obj.get("prompt"), obj.get("chosen")) {
            if let (Some(ps), Some(cs)) = (p.as_str(), c.as_str()) {
                let (pt, ct) = (ps.trim(), cs.trim());
                if !pt.is_empty() && !ct.is_empty() {
                    return Some(format!("User: {}\nAssistant: {}", pt, ct));
                }
            }
        }
        // Alpaca with optional input: instruction + (optional input) + output/response
        if let Some(inst) = obj.get("instruction").and_then(|v| v.as_str()) {
            let out = obj
                .get("output")
                .or_else(|| obj.get("response"))
                .and_then(|v| v.as_str());
            if let Some(out_str) = out {
                let inst_t = inst.trim();
                let out_t = out_str.trim();
                if !inst_t.is_empty() && !out_t.is_empty() {
                    if let Some(inp) = obj.get("input").and_then(|v| v.as_str()) {
                        let inp_t = inp.trim();
                        if !inp_t.is_empty() {
                            return Some(format!(
                                "### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}",
                                inst_t, inp_t, out_t
                            ));
                        }
                    }
                    return Some(format!(
                        "### Instruction:\n{}\n\n### Response:\n{}",
                        inst_t, out_t
                    ));
                }
            }
        }
        // Prompt + Completion / Response / Output
        if let Some(p) = obj.get("prompt").and_then(|v| v.as_str()) {
            let c = obj
                .get("completion")
                .or_else(|| obj.get("response"))
                .or_else(|| obj.get("output"))
                .and_then(|v| v.as_str());
            if let Some(cs) = c {
                let (pt, ct) = (p.trim(), cs.trim());
                if !pt.is_empty() && !ct.is_empty() {
                    return Some(format!("Prompt: {}\nCompletion: {}", pt, ct));
                }
            }
        }
        // User / Human + Assistant (with optional System)
        if let (Some(u), Some(a)) = (
            obj.get("user")
                .or_else(|| obj.get("human"))
                .and_then(|v| v.as_str()),
            obj.get("assistant").and_then(|v| v.as_str()),
        ) {
            let (ut, at) = (u.trim(), a.trim());
            if !ut.is_empty() && !at.is_empty() {
                if let Some(sys) = obj.get("system").and_then(|v| v.as_str()) {
                    let st = sys.trim();
                    if !st.is_empty() {
                        return Some(format!("System: {}\nUser: {}\nAssistant: {}", st, ut, at));
                    }
                }
                return Some(format!("User: {}\nAssistant: {}", ut, at));
            }
        }
        // Question / Query + Answer / Response
        if let Some(q) = obj
            .get("question")
            .or_else(|| obj.get("query"))
            .and_then(|v| v.as_str())
        {
            let a = obj
                .get("answer")
                .or_else(|| obj.get("response"))
                .and_then(|v| v.as_str());
            if let Some(as_) = a {
                let (qt, at) = (q.trim(), as_.trim());
                if !qt.is_empty() && !at.is_empty() {
                    return Some(format!("Question: {}\nAnswer: {}", qt, at));
                }
            }
        }
        // Input + Output
        if let (Some(i), Some(o)) = (obj.get("input"), obj.get("output")) {
            if let (Some(is), Some(os)) = (i.as_str(), o.as_str()) {
                let (it, ot) = (is.trim(), os.trim());
                if !it.is_empty() && !ot.is_empty() {
                    return Some(format!("Input: {}\nOutput: {}", it, ot));
                }
            }
        }
        // ChatML / OpenAI Messages array: [{"role": "...", "content": "..." | [{"type":"text","text":"..."}]}]
        if let Some(messages) = obj.get("messages").and_then(|v| v.as_array()) {
            let mut formatted = Vec::new();
            for m in messages {
                let Some(role) = m.get("role").and_then(|v| v.as_str()) else {
                    continue;
                };
                let content_str = if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
                    s.trim().to_string()
                } else if let Some(parts) = m.get("content").and_then(|v| v.as_array()) {
                    parts
                        .iter()
                        .filter_map(|p| {
                            p.get("text")
                                .and_then(|t| t.as_str())
                                .or_else(|| p.as_str())
                        })
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                };
                if !content_str.is_empty() {
                    formatted.push(format!("{}: {}", role.trim(), content_str));
                }
            }
            if !formatted.is_empty() {
                return Some(formatted.join("\n\n"));
            }
        }
        // ShareGPT Conversations array: [{"from": "...", "value": "..."}]
        if let Some(conversations) = obj.get("conversations").and_then(|v| v.as_array()) {
            let mut formatted = Vec::new();
            for c in conversations {
                if let (Some(from), Some(value)) = (
                    c.get("from").and_then(|v| v.as_str()),
                    c.get("value").and_then(|v| v.as_str()),
                ) {
                    let v_trim = value.trim();
                    if !v_trim.is_empty() {
                        formatted.push(format!("{}: {}", from.trim(), v_trim));
                    }
                }
            }
            if !formatted.is_empty() {
                return Some(formatted.join("\n\n"));
            }
        }
        // Raw string keys
        for key in &[
            "text",
            "content",
            "response",
            "caption",
            "body",
            "clean_text",
            "document",
            "article",
            "story",
            "code",
        ] {
            if let Some(v) = obj.get(*key).and_then(|v| v.as_str()) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    } else if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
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
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(paragraph_dest.join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["source"], para_src.display().to_string());
        assert_eq!(manifest["source_relative"], "para_corpus.txt");

        // Mixed LF/CRLF paragraph separators must not merge records.
        let mixed_dest = temp_dir.join("mixed_splits_out");
        let mixed_src = temp_dir.join("mixed_para_corpus.txt");
        let mut mixed_text = String::new();
        for i in 0..100 {
            mixed_text.push_str(&format!("Mixed paragraph #{i}."));
            mixed_text.push_str(if i % 2 == 0 { "\r\n\r\n" } else { "\n\n" });
        }
        std::fs::write(&mixed_src, mixed_text).expect("Write mixed para corpus");
        let mixed_stats = DatasetManager::split_corpus_paragraphs(&mixed_src, &mixed_dest, 0.20)
            .expect("Split mixed-newline paragraphs");
        assert_eq!(mixed_stats.total_paragraphs_seen, 100);
        assert_eq!(mixed_stats.unique_paragraphs, 100);
        assert_eq!(mixed_stats.duplicate_paragraphs, 0);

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
        assert!(scanned
            .iter()
            .any(|d| d.format == DatasetFormat::PretokenizedBin));
        assert!(scanned.iter().any(|d| d.format == DatasetFormat::RawText));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn typed_dataset_errors_preserve_exact_failure_causes() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_dataset_err_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        // 1. Misaligned binary file (odd byte count)
        let odd_bin = temp_dir.join("odd.bin");
        std::fs::write(&odd_bin, [1u8, 2, 3]).unwrap();
        assert!(matches!(
            BinaryTokenStream::open(&odd_bin, 256),
            Err(DatasetError::MisalignedBinary { .. })
        ));

        // 2. Out-of-range binary token ID with exact byte offset
        let oov_bin = temp_dir.join("oov.bin");
        let mut oov_bytes = Vec::new();
        for tok in [1u16, 2, 999, 4] {
            oov_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        std::fs::write(&oov_bin, oov_bytes).unwrap();
        let mut bin_stream = BinaryTokenStream::open(&oov_bin, 100).unwrap();
        match bin_stream.next_batch(3) {
            Err(DatasetError::TokenOutOfRange {
                token_id: 999,
                offset: 4,
                vocab_size: 100,
                ..
            }) => {}
            other => panic!("Expected TokenOutOfRange at offset 4, got {other:?}"),
        }
        assert_eq!(bin_stream.cursor(), 0, "cursor must not advance on error");

        // 3. Odd binary seek cursor
        assert!(matches!(
            bin_stream.seek(3),
            Err(DatasetError::InvalidCursor { cursor: 3, .. })
        ));

        // 4. Short file -> InsufficientData
        let short_txt = temp_dir.join("short.txt");
        std::fs::write(&short_txt, "hi").unwrap();
        let mut short_stream = FileTokenStream::open(&short_txt, 256).unwrap();
        assert!(matches!(
            short_stream.next_batch(8),
            Err(DatasetError::InsufficientData { .. })
        ));

        // 5. Invalid UTF-8 in TokenizedTextStream -> InvalidUtf8
        let bad_utf8 = temp_dir.join("bad.txt");
        std::fs::write(&bad_utf8, [b'a', b'b', 0xFF, 0xFE, b'c']).unwrap();
        let tok: Arc<dyn Tokenizer> = Arc::new(crate::training::tokenizer::ByteTokenizer);
        let mut tok_stream = TokenizedTextStream::open(&bad_utf8, tok, 256).unwrap();
        assert!(matches!(
            tok_stream.next_batch(2),
            Err(DatasetError::InvalidUtf8 { offset: 2, .. })
        ));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn tokenized_text_stream_applies_bpe_and_char_and_resumes_unicode_exactly() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_tok_stream_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let corpus_path = temp_dir.join("unicode.txt");
        let text = "Hello Zigma engine! λ -> 日本語 🦊.\n".repeat(40);
        std::fs::write(&corpus_path, &text).unwrap();

        // GPT-2 BPE stream
        let bpe: Arc<dyn Tokenizer> =
            Arc::new(crate::training::tokenizer::BpeTokenizer::new_gpt2().unwrap());
        let expected_ids = bpe.encode_checked(&text).unwrap();
        assert!(
            expected_ids.len() < text.len(),
            "BPE must compress text instead of mapping raw bytes 1:1"
        );

        let mut bpe_stream =
            TokenizedTextStream::open(&corpus_path, Arc::clone(&bpe), bpe.vocab_size()).unwrap();
        let (in1, tgt1) = bpe_stream.next_batch(12).unwrap();
        assert_eq!(in1, expected_ids[..12]);
        assert_eq!(tgt1, expected_ids[1..13]);
        assert_eq!(bpe_stream.cursor(), 12);
        let (in2, tgt2) = bpe_stream.next_batch(12).unwrap();
        assert_eq!(in2, expected_ids[12..24]);
        assert_eq!(tgt2, expected_ids[13..25]);

        // Exact seek/resume parity
        let mut resumed_stream =
            TokenizedTextStream::open(&corpus_path, Arc::clone(&bpe), bpe.vocab_size()).unwrap();
        resumed_stream.seek(12).unwrap();
        let (resumed_in2, resumed_tgt2) = resumed_stream.next_batch(12).unwrap();
        assert_eq!(resumed_in2, in2);
        assert_eq!(resumed_tgt2, tgt2);

        // Invalid cursor beyond total tokens
        assert!(matches!(
            resumed_stream.seek(1_000_000),
            Err(DatasetError::InvalidCursor { .. })
        ));

        // CharTokenizer stream + identity differentiation
        let mut unique_chars: Vec<char> = text.chars().collect();
        unique_chars.sort_unstable();
        unique_chars.dedup();
        let char_tok: Arc<dyn Tokenizer> = Arc::new(
            crate::training::tokenizer::CharTokenizer::from_chars(&unique_chars),
        );
        let char_stream =
            TokenizedTextStream::open(&corpus_path, Arc::clone(&char_tok), char_tok.vocab_size())
                .unwrap();
        assert_ne!(bpe_stream.identity(), char_stream.identity());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn tokenize_to_bin_writes_meta_sidecar_and_is_atomic_on_oov_failure() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_bin_atomic_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let src_ok = temp_dir.join("ok.txt");
        let bin_path = temp_dir.join("dataset.bin");
        let tok = crate::training::tokenizer::CharTokenizer::from_chars(&['a', 'b', 'c', '\n']);
        std::fs::write(&src_ok, "ab\nbc\n").unwrap();

        let stats = DatasetManager::tokenize_to_bin(&src_ok, &bin_path, &tok, |_, _| {}).unwrap();
        let meta = BinaryDatasetMeta::load_for(&bin_path)
            .unwrap()
            .expect("sidecar metadata should exist");
        assert_eq!(meta.vocab_size, tok.vocab_size());
        assert_eq!(meta.tokenizer_id, tok.identity());
        assert_eq!(meta.tokenizer_kind, tok.kind());
        assert_eq!(meta.token_count, stats.total_tokens as u64);

        let orig_bytes = std::fs::read(&bin_path).unwrap();

        // Attempt overwrite with an out-of-vocabulary character '!' on the second line:
        // must fail via encode_checked and preserve the existing intact bin file.
        let src_bad = temp_dir.join("bad.txt");
        std::fs::write(&src_bad, "ab\nc!\n").unwrap();
        let err = DatasetManager::tokenize_to_bin(&src_bad, &bin_path, &tok, |_, _| {})
            .expect_err("OOV character must abort tokenize_to_bin");
        assert!(err.to_string().contains("'!'"));
        assert_eq!(std::fs::read(&bin_path).unwrap(), orig_bytes);

        let leftover_tmps: Vec<_> = std::fs::read_dir(&temp_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "unexpected temporary files left behind: {leftover_tmps:?}"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn tokenize_to_bin_jsonl_skips_unextractable_adds_boundaries_and_fails_on_all_empty() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_jsonl_strict_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let tok = crate::training::tokenizer::ByteTokenizer;
        let jsonl_path = temp_dir.join("mixed.jsonl");
        let bin_path = temp_dir.join("mixed.bin");
        std::fs::write(
            &jsonl_path,
            "{\"text\":\"alpha\"}\n{\"id\":\"meta-only\",\"rejected\":\"bad\"}\n{\"text\":\"beta\"}\n",
        )
        .unwrap();

        let stats =
            DatasetManager::tokenize_to_bin(&jsonl_path, &bin_path, &tok, |_, _| {}).unwrap();
        assert_eq!(stats.skipped_lines, 1);

        let raw = std::fs::read(&bin_path).unwrap();
        assert_eq!(raw.len() % 2, 0);
        let ids: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let expected: Vec<u16> = b"alpha\n\nbeta\n\n".iter().map(|&b| u16::from(b)).collect();
        assert_eq!(ids, expected);

        // File whose lines have no extractable text must fail instead of falling back to raw JSON
        let empty_jsonl = temp_dir.join("unextractable.jsonl");
        let empty_bin = temp_dir.join("unextractable.bin");
        std::fs::write(&empty_jsonl, "{\"id\":\"only\"}\n{\"rejected\":\"bad\"}\n").unwrap();
        let err = DatasetManager::tokenize_to_bin(&empty_jsonl, &empty_bin, &tok, |_, _| {})
            .expect_err("all-unextractable jsonl should fail");
        assert!(err.to_string().contains("zero tokens"));
        assert!(!empty_bin.exists());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn split_corpus_rounds_validation_ratio_deduplicates_and_keeps_paragraphs_intact() {
        use sha2::{Digest, Sha256};
        use std::collections::HashSet;

        let temp_dir =
            std::env::temp_dir().join(format!("test_split_round_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        // Find a multi-line paragraph whose SHA-256 prefix u32 % 100 == 9.
        // Under truncating `(1.0 - 0.90) * 100.0` (= 9.999999999999998 -> 9),
        // bucket 9 was misclassified into training instead of 10% validation.
        let mut bucket9_para = None;
        for i in 0..2000usize {
            let candidate = format!("Paragraph {i} alpha\nParagraph {i} beta");
            let digest = Sha256::digest(candidate.as_bytes());
            let bucket = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 100;
            if bucket == 9 {
                bucket9_para = Some(candidate);
                break;
            }
        }
        let bucket9_para = bucket9_para.expect("should locate a bucket-9 paragraph");

        let mut train_para = None;
        for i in 0..2000usize {
            let candidate = format!("TrainPara {i} line1\nTrainPara {i} line2");
            let digest = Sha256::digest(candidate.as_bytes());
            let bucket = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 100;
            if bucket >= 50 {
                train_para = Some(candidate);
                break;
            }
        }
        let train_para = train_para.expect("should locate a train-bucket paragraph");

        let corpus = format!("{bucket9_para}\n\n{bucket9_para}\n\n{train_para}\n");
        let src = temp_dir.join("corpus.txt");
        let train_out = temp_dir.join("train.txt");
        let val_out = temp_dir.join("val.txt");
        std::fs::write(&src, &corpus).unwrap();

        let stats = DatasetManager::split_corpus(&src, &train_out, &val_out, 0.90).unwrap();
        assert_eq!(stats.train_records, 1);
        assert_eq!(stats.val_records, 1);

        let train_text = std::fs::read_to_string(&train_out).unwrap();
        let val_text = std::fs::read_to_string(&val_out).unwrap();
        assert!(val_text.contains(&bucket9_para));
        assert!(train_text.contains(&train_para));

        let train_lines: HashSet<&str> = train_text.lines().filter(|l| !l.is_empty()).collect();
        let val_lines: HashSet<&str> = val_text.lines().filter(|l| !l.is_empty()).collect();
        assert!(train_lines.is_disjoint(&val_lines));

        let para_out_dir = temp_dir.join("para_dir");
        let para_stats =
            DatasetManager::split_corpus_paragraphs(&src, &para_out_dir, 0.10).unwrap();
        assert_eq!(para_stats.unique_paragraphs, 2);
        assert_eq!(para_stats.duplicate_paragraphs, 1);
        assert_eq!(para_stats.val_paragraphs, 1);
        assert_eq!(para_stats.train_paragraphs, 1);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn file_identity_and_stream_open_propagate_io_errors_and_avoid_collision() {
        let missing_a =
            std::env::temp_dir().join(format!("missing_a_{}.txt", uuid::Uuid::new_v4()));
        let missing_b =
            std::env::temp_dir().join(format!("missing_b_{}.bin", uuid::Uuid::new_v4()));

        assert!(matches!(
            try_file_identity(&missing_a),
            Err(DatasetError::Io { .. })
        ));
        let id_a = file_identity(&missing_a);
        let id_b = file_identity(&missing_b);
        assert!(id_a.starts_with("unreadable:"));
        assert_ne!(id_a, id_b);

        assert!(matches!(
            FileTokenStream::open(&missing_a, 256),
            Err(DatasetError::Io { .. })
        ));
        assert!(matches!(
            BinaryTokenStream::open(&missing_b, 256),
            Err(DatasetError::Io { .. })
        ));
    }

    #[test]
    fn jsonl_preparation_rejects_malformed_records_and_deduplicates_semantic_text() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_jsonl_audit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let malformed = temp_dir.join("malformed.jsonl");
        std::fs::write(&malformed, "{\"text\":\"valid\"}\n{not-json}\n").unwrap();
        let bin_path = temp_dir.join("malformed.bin");
        let tok = crate::training::tokenizer::ByteTokenizer;
        let err = DatasetManager::tokenize_to_bin(&malformed, &bin_path, &tok, |_, _| {})
            .expect_err("malformed JSONL must fail conversion");
        assert!(err.to_string().contains("line 2"));
        assert!(!bin_path.exists());

        let extracted = temp_dir.join("extracted.txt");
        let err = DatasetManager::extract_jsonl_to_text(&malformed, &extracted)
            .expect_err("malformed JSONL must fail extraction");
        assert!(err.to_string().contains("line 2"));

        let corpus = temp_dir.join("corpus.jsonl");
        let train = temp_dir.join("train.jsonl");
        let val = temp_dir.join("val.jsonl");
        let mut records = String::new();
        for i in 0..200usize {
            records.push_str(&format!("{{\"text\":\"record-{i}\",\"id\":{i}}}\n"));
        }
        records.push_str("{\"text\":\"record-17\",\"id\":9999}\n");
        std::fs::write(&corpus, records).unwrap();

        let stats = DatasetManager::split_corpus(&corpus, &train, &val, 0.80).unwrap();
        assert_eq!(stats.train_records + stats.val_records, 200);
        assert!(stats.train_records > 0);
        assert!(stats.val_records > 0);

        let mut texts = std::collections::HashSet::new();
        for path in [&train, &val] {
            for line in std::fs::read_to_string(path).unwrap().lines() {
                let value: serde_json::Value = serde_json::from_str(line).unwrap();
                let text = value
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap()
                    .to_string();
                assert!(
                    texts.insert(text.clone()),
                    "duplicate semantic text: {text}"
                );
            }
        }
        assert_eq!(texts.len(), 200);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn binary_validation_and_sidecar_reject_empty_or_stale_data() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_binary_audit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let empty = temp_dir.join("empty.bin");
        std::fs::write(&empty, []).unwrap();
        let stats = DatasetManager::validate_binary(&empty, 256).unwrap();
        assert!(!stats.is_valid);
        assert!(stats.error.unwrap().contains("empty"));

        let bin = temp_dir.join("dataset.bin");
        std::fs::write(&bin, [1u8, 0, 2, 0]).unwrap();
        let meta = BinaryDatasetMeta {
            version: 1,
            vocab_size: 256,
            tokenizer_id: "test".into(),
            tokenizer_kind: "test".into(),
            token_count: 2,
            bin_sha256: try_file_identity(&bin).unwrap(),
        };
        BinaryDatasetMeta::write_atomic(&bin, &meta).unwrap();
        assert!(BinaryDatasetMeta::load_for(&bin).unwrap().is_some());

        let mut stale = meta;
        stale.bin_sha256 = "sha256:stale".into();
        BinaryDatasetMeta::write_atomic(&bin, &stale).unwrap();
        assert!(matches!(
            BinaryDatasetMeta::load_for(&bin),
            Err(DatasetError::MisalignedBinary { .. })
        ));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn extract_jsonl_to_text_rejects_empty_or_non_jsonl_without_leaving_files() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_extract_reject_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        // 1. Empty input
        let empty_input = temp_dir.join("empty.jsonl");
        std::fs::write(&empty_input, b"").unwrap();
        let out_txt = temp_dir.join("empty_out.txt");
        let err = DatasetManager::extract_jsonl_to_text(&empty_input, &out_txt)
            .expect_err("empty must fail");
        assert!(err.to_string().contains("empty"));
        assert!(!out_txt.exists(), "must not leave output file on disk");

        // 2. Non-JSON plain text
        let plain_input = temp_dir.join("plain.txt");
        std::fs::write(
            &plain_input,
            "This is regular text, not JSON Lines.\nSecond line.\n",
        )
        .unwrap();
        let plain_out = temp_dir.join("plain_out.txt");
        let err = DatasetManager::extract_jsonl_to_text(&plain_input, &plain_out)
            .expect_err("non-json must fail");
        assert!(
            err.to_string().contains("line 1") || err.to_string().contains("Failed to parse JSON")
        );
        assert!(!plain_out.exists(), "must not leave output file on disk");

        // 3. Self-overwrite
        let err = DatasetManager::extract_jsonl_to_text(&plain_input, &plain_input)
            .expect_err("self overwrite must fail");
        assert!(err.to_string().contains("distinct"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn extract_jsonl_supports_chatml_sharegpt_and_completions() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_extract_formats_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let jsonl_file = temp_dir.join("multi_format.jsonl");
        let lines = [
            // ChatML messages
            r#"{"messages": [{"role": "user", "content": "Hello world"}, {"role": "assistant", "content": "Greetings human"}]}"#,
            // ShareGPT conversations
            r#"{"conversations": [{"from": "human", "value": "Solve 2+2"}, {"from": "gpt", "value": "It is 4"}]}"#,
            // prompt + completion
            r#"{"prompt": "Write a poem", "completion": "The stars shine bright"}"#,
            // question + answer
            r#"{"question": "Capital of France?", "answer": "Paris"}"#,
            // standard text key
            r#"{"text": "Simple document entry"}"#,
        ];
        std::fs::write(&jsonl_file, lines.join("\n")).unwrap();

        let out_txt = temp_dir.join("clean.txt");
        let stats = DatasetManager::extract_jsonl_to_text(&jsonl_file, &out_txt).unwrap();
        assert_eq!(stats.records_extracted, 5);
        assert!(out_txt.exists());

        let content = std::fs::read_to_string(&out_txt).unwrap();
        assert!(content.contains("Hello world"));
        assert!(content.contains("Greetings human"));
        assert!(content.contains("Solve 2+2"));
        assert!(content.contains("It is 4"));
        assert!(content.contains("The stars shine bright"));
        assert!(content.contains("Paris"));
        assert!(content.contains("Simple document entry"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn extract_json_array_wrapped_object_and_multimodal_messages() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_extract_json_arr_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        // 1. Pretty-printed JSON array (.json)
        let arr_file = temp_dir.join("alpaca.json");
        let arr_json = r#"[
            {"instruction": "Summarize Rust", "output": "Memory-safe systems language"},
            {"user": "Hi", "assistant": "Hello there!"},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}]}, {"role": "assistant", "content": "Four."}]}
        ]"#;
        std::fs::write(&arr_file, arr_json).unwrap();
        let arr_out = temp_dir.join("alpaca_clean.txt");
        let stats = DatasetManager::extract_jsonl_to_text(&arr_file, &arr_out).unwrap();
        assert_eq!(stats.records_extracted, 3);
        let text = std::fs::read_to_string(&arr_out).unwrap();
        assert!(text.contains("Memory-safe systems language"));
        assert!(text.contains("Hello there!"));
        assert!(text.contains("What is 2+2?"));

        // 2. Wrapped object {"data": [...]}
        let wrapped_file = temp_dir.join("wrapped.json");
        let wrapped_json = r#"{"version": 1, "data": [{"query": "Sky color", "response": "Blue"}, {"prompt": "Ping", "response": "Pong"}]}"#;
        std::fs::write(&wrapped_file, wrapped_json).unwrap();
        let wrapped_out = temp_dir.join("wrapped_clean.txt");
        let stats2 = DatasetManager::extract_jsonl_to_text(&wrapped_file, &wrapped_out).unwrap();
        assert_eq!(stats2.records_extracted, 2);
        let text2 = std::fs::read_to_string(&wrapped_out).unwrap();
        assert!(text2.contains("Sky color"));
        assert!(text2.contains("Pong"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn tokenize_and_split_reject_empty_files_and_overlapping_paths() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_tok_split_reject_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let empty = temp_dir.join("empty.txt");
        std::fs::write(&empty, b"").unwrap();

        let out_bin = temp_dir.join("out.bin");
        let tok = crate::training::tokenizer::ByteTokenizer;

        // Tokenize empty file must fail
        let err = DatasetManager::tokenize_to_bin(&empty, &out_bin, &tok, |_, _| {})
            .expect_err("tokenize empty must fail");
        assert!(err.to_string().contains("empty"));
        assert!(!out_bin.exists());

        // Tokenize self-overwrite must fail
        let valid = temp_dir.join("valid.txt");
        std::fs::write(&valid, "Valid non-empty corpus text").unwrap();
        let err = DatasetManager::tokenize_to_bin(&valid, &valid, &tok, |_, _| {})
            .expect_err("self overwrite must fail");
        assert!(err.to_string().contains("distinct"));

        // Split empty file must fail
        let train_out = temp_dir.join("train.txt");
        let val_out = temp_dir.join("val.txt");
        let err = DatasetManager::split_corpus(&empty, &train_out, &val_out, 0.9)
            .expect_err("split empty must fail");
        assert!(err.to_string().contains("empty"));
        assert!(!train_out.exists());
        assert!(!val_out.exists());

        // Split overlapping paths must fail
        let err = DatasetManager::split_corpus(&valid, &valid, &val_out, 0.9)
            .expect_err("split overlap must fail");
        assert!(err.to_string().contains("distinct"));

        let err = DatasetManager::split_corpus(&valid, &train_out, &train_out, 0.9)
            .expect_err("split same train and val must fail");
        assert!(err.to_string().contains("distinct"));

        // Split paragraphs on empty file must fail
        let para_dest = temp_dir.join("paras");
        let err = DatasetManager::split_corpus_paragraphs(&empty, &para_dest, 0.1)
            .expect_err("para split empty must fail");
        assert!(err.to_string().contains("empty"));
        assert!(!para_dest.exists());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn one_click_import_verifies_copy_labels_outputs_and_refuses_collisions() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_dataset_import_{}", uuid::Uuid::new_v4()));
        let source_dir = temp_dir.join("incoming");
        let catalog_dir = temp_dir.join("catalog");
        std::fs::create_dir_all(&source_dir).unwrap();
        let source = source_dir.join("raw corpus.txt");
        let original = "First training record.\nSecond training record.\n";
        std::fs::write(&source, original).unwrap();

        let tokenizer = crate::training::tokenizer::ByteTokenizer;
        let result = DatasetManager::import_and_tokenize(
            &source,
            &catalog_dir,
            "My Clear Dataset 01",
            "byte",
            &tokenizer,
            None,
            |_, _| {},
        )
        .unwrap();

        assert_eq!(result.manifest.dataset_id, "my-clear-dataset-01");
        assert_eq!(result.manifest.label, "My Clear Dataset 01");
        assert_eq!(
            result.manifest.source_sha256,
            try_file_identity(&source).unwrap()
        );
        assert_eq!(
            result.manifest.tokenized_sha256,
            try_file_identity(&result.tokenized_path).unwrap()
        );
        assert_eq!(
            std::fs::read_to_string(&result.imported_source_path).unwrap(),
            original
        );
        assert_eq!(std::fs::read_to_string(&source).unwrap(), original);
        assert!(result.manifest_path.is_file());
        assert_eq!(
            DatasetManager::inspect_file(&result.manifest_path, false)
                .unwrap()
                .format,
            DatasetFormat::DatasetManifest
        );
        assert!(BinaryDatasetMeta::load_for(&result.tokenized_path)
            .unwrap()
            .is_some());

        let collision = DatasetManager::import_and_tokenize(
            &source,
            &catalog_dir,
            "My Clear Dataset 01",
            "byte",
            &tokenizer,
            None,
            |_, _| {},
        )
        .expect_err("an existing dataset label must not be overwritten");
        assert_eq!(collision.kind(), std::io::ErrorKind::AlreadyExists);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn one_click_import_copies_custom_tokenizer_artifact_portably() {
        let temp_dir = std::env::temp_dir().join(format!(
            "test_dataset_import_tokenizer_{}",
            uuid::Uuid::new_v4()
        ));
        let source_dir = temp_dir.join("incoming");
        let catalog_dir = temp_dir.join("catalog");
        std::fs::create_dir_all(&source_dir).unwrap();
        let source = source_dir.join("train.txt");
        std::fs::write(
            &source,
            "the quick brown fox jumps over the lazy dog. ".repeat(300),
        )
        .unwrap();
        let tokenizer_path = source_dir.join("custom-tokenizer.json");
        let tokenizer =
            crate::training::corpus_bpe::CorpusBpeTokenizer::train(&source, 512).unwrap();
        tokenizer.save(&tokenizer_path).unwrap();

        let result = DatasetManager::import_and_tokenize(
            &source,
            &catalog_dir,
            "Portable Tokenizer Dataset",
            "corpus-bpe",
            &tokenizer,
            Some(&tokenizer_path),
            |_, _| {},
        )
        .unwrap();

        assert_eq!(
            result.manifest.tokenizer_artifact,
            Some(PathBuf::from("custom-tokenizer.json"))
        );
        assert!(!result
            .manifest
            .tokenizer_artifact
            .as_ref()
            .unwrap()
            .is_absolute());
        let copied = result
            .dataset_dir
            .join(result.manifest.tokenizer_artifact.as_ref().unwrap());
        assert!(copied.is_file());
        assert_eq!(
            try_file_identity(&copied).unwrap(),
            result
                .manifest
                .tokenizer_artifact_sha256
                .as_deref()
                .unwrap()
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}

#[cfg(test)]
mod scan_ignore_tests {
    use super::*;

    #[test]
    fn scan_directory_ignores_repo_docs_and_sidecars() {
        let dir = std::env::temp_dir().join(format!("zigma_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap_or(());
        for f in [
            "AGENTS.md",
            "README.md",
            "Cargo.toml",
            "x.bin.meta.json",
            "a.rs",
        ] {
            std::fs::write(dir.join(f), "x").unwrap_or(());
        }
        std::fs::write(dir.join("corpus.txt"), "hello world").unwrap_or(());
        let names: Vec<String> = DatasetManager::scan_directory(&dir)
            .into_iter()
            .map(|m| m.file_name)
            .collect();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(names, vec!["corpus.txt".to_string()]);
    }
}

#[cfg(test)]
mod byte_patch_dataset_tests {
    use super::*;
    use crate::training::byte_patch::{ByteCodec, BYTE_PATCH_VOCAB_SIZE};

    #[test]
    fn file_stream_yields_contiguous_byte_windows_that_round_trip() {
        let dir = std::env::temp_dir().join(format!("zigma-bp-stream-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corpus.txt");
        let text = "ascii é日本語🦀 mixed corpus line.\n".repeat(8);
        std::fs::write(&path, &text).unwrap();

        let mut stream = FileTokenStream::open(&path, BYTE_PATCH_VOCAB_SIZE).unwrap();
        let mut rebuilt: Vec<u32> = Vec::new();
        for _ in 0..4 {
            let (inputs, targets) = stream.next_batch(16).unwrap();
            // Contiguity is what the denoising objectives rely on.
            assert_eq!(&targets[..15], &inputs[1..]);
            rebuilt.extend_from_slice(&inputs);
        }
        assert_eq!(
            rebuilt,
            ByteCodec.encode_with_specials(&text, false, false)[..rebuilt.len()]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_patch_sidecar_helpers_gate_incompatible_corpora() {
        let meta = BinaryDatasetMeta::for_byte_patch(10, "sha256:abc".into());
        assert!(meta.is_byte_patch());
        assert_eq!(meta.vocab_size, 261);
        assert!(meta.validate_for_byte_patch().is_ok());

        let legacy_byte = BinaryDatasetMeta {
            tokenizer_id: "byte:v1:256".into(),
            tokenizer_kind: "byte".into(),
            vocab_size: 256,
            ..meta.clone()
        };
        assert!(!legacy_byte.is_byte_patch());
        assert!(legacy_byte.validate_for_byte_patch().is_ok());

        let bpe = BinaryDatasetMeta {
            tokenizer_id: "gpt2-bpe:v1:50257".into(),
            tokenizer_kind: "gpt2-bpe".into(),
            vocab_size: 50257,
            ..meta
        };
        assert!(bpe
            .validate_for_byte_patch()
            .unwrap_err()
            .contains("raw-byte"));
    }
}
