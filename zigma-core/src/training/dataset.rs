use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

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

fn file_identity(path: &Path) -> String {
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
}
