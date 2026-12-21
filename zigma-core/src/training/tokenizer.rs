use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use tiktoken_rs::CoreBPE;

use super::byte_patch::{BYTE_PATCH_VOCAB_SIZE, ByteCodec};

/// Universal Tokenizer trait for text encoding and decoding.
pub trait Tokenizer: Send + Sync {
    /// Encodes a textual string into a sequence of token IDs.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Decodes a sequence of token IDs back into human-readable text.
    fn decode(&self, tokens: &[u32]) -> String;

    /// The vocabulary size of this tokenizer.
    fn vocab_size(&self) -> usize;

    /// Short strategy identifier (e.g. "byte", "char", "gpt2-bpe", "hf-bpe", "corpus-bpe").
    fn kind(&self) -> &'static str {
        "custom"
    }

    /// Stable cryptographic identity binding tokenizer strategy, vocabulary, and artifact hash.
    fn identity(&self) -> String {
        format!("{}:{}", self.kind(), self.vocab_size())
    }

    /// Fallible encoding that surfaces tokenizer errors instead of returning an empty vector.
    fn encode_checked(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.encode(text))
    }
}

/// Tokenizer strategies supported by every text-bearing Zigma workflow.
///
/// `Bpe` is the backward-compatible strategy: it selects GPT-2 BPE without an
/// artifact and a Hugging Face tokenizer when an artifact is supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TokenizerKind {
    Auto,
    Byte,
    Char,
    Bpe,
    Gpt2Bpe,
    HuggingFace,
    HfBpe,
    WordPiece,
    Unigram,
    WordLevel,
    CorpusBpe,
    /// Opt-in tokenizer-free raw-UTF-8 byte alphabet with PAD/BOS/EOS/MASK/CTRL ids.
    BytePatch,
}

impl TokenizerKind {
    pub const CLI_VALUES: &'static [&'static str] = &[
        "auto",
        "byte",
        "char",
        "bpe",
        "gpt2-bpe",
        "hf",
        "hf-bpe",
        "wordpiece",
        "unigram",
        "wordlevel",
        "corpus-bpe",
        "byte-patch",
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Byte => "byte",
            Self::Char => "char",
            Self::Bpe => "bpe",
            Self::Gpt2Bpe => "gpt2-bpe",
            Self::HuggingFace => "hf",
            Self::HfBpe => "hf-bpe",
            Self::WordPiece => "wordpiece",
            Self::Unigram => "unigram",
            Self::WordLevel => "wordlevel",
            Self::CorpusBpe => "corpus-bpe",
            Self::BytePatch => "byte-patch",
        }
    }
}

impl std::fmt::Display for TokenizerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TokenizerKind {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "byte" | "bytes" | "byte-level" => Ok(Self::Byte),
            "char" | "character" | "characters" => Ok(Self::Char),
            "bpe" => Ok(Self::Bpe),
            "gpt2" | "gpt-2" | "gpt2-bpe" | "r50k" | "r50k-base" => Ok(Self::Gpt2Bpe),
            "hf" | "huggingface" | "hugging-face" => Ok(Self::HuggingFace),
            "hf-bpe" | "huggingface-bpe" => Ok(Self::HfBpe),
            "wordpiece" | "word-piece" | "hf-wordpiece" => Ok(Self::WordPiece),
            "unigram" | "hf-unigram" | "sentencepiece" | "sentence-piece" => Ok(Self::Unigram),
            "wordlevel" | "word-level" | "hf-wordlevel" => Ok(Self::WordLevel),
            "corpus-bpe" | "custom-bpe" => Ok(Self::CorpusBpe),
            "byte-patch" | "bytepatch" | "byte_patch" => Ok(Self::BytePatch),
            other => Err(format!(
                "Unsupported tokenizer strategy '{other}'; expected one of: {}",
                Self::CLI_VALUES.join(", ")
            )),
        }
    }
}

/// Serializable tokenizer selection shared by training, vision captions,
/// dataset conversion, and inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfig {
    pub kind: TokenizerKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<PathBuf>,
}

impl TokenizerConfig {
    pub fn new(kind: TokenizerKind, artifact: Option<PathBuf>) -> Self {
        Self { kind, artifact }
    }

    pub fn from_legacy(strategy: &str, artifact: Option<&Path>) -> Result<Self, String> {
        Ok(Self {
            kind: TokenizerKind::from_str(strategy)?,
            artifact: artifact.map(Path::to_path_buf),
        })
    }
}

/// Hugging Face model family detected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfModelKind {
    Bpe,
    WordPiece,
    Unigram,
    WordLevel,
    Unknown,
}

impl HfModelKind {
    fn from_tokenizer_json(bytes: &[u8]) -> Self {
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
            return Self::Unknown;
        };
        match value
            .get("model")
            .and_then(|model| model.get("type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "bpe" => Self::Bpe,
            "wordpiece" => Self::WordPiece,
            "unigram" => Self::Unigram,
            "wordlevel" => Self::WordLevel,
            _ => Self::Unknown,
        }
    }

    fn tokenizer_kind(self) -> &'static str {
        match self {
            Self::Bpe => "hf-bpe",
            Self::WordPiece => "hf-wordpiece",
            Self::Unigram => "hf-unigram",
            Self::WordLevel => "hf-wordlevel",
            Self::Unknown => "hf",
        }
    }
}

/// Byte-level fallback tokenizer (vocab size: 256).
#[derive(Debug, Clone, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|&b| b as u32).collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().map(|&t| (t & 0xFF) as u8).collect();
        String::from_utf8_lossy(&bytes).to_string()
    }

    fn vocab_size(&self) -> usize {
        256
    }

    fn kind(&self) -> &'static str {
        "byte"
    }

    fn identity(&self) -> String {
        "byte:v1:256".into()
    }
}

/// Character-level tokenizer loaded from a `vocab.json` specification.
#[derive(Debug, Clone)]
pub struct CharTokenizer {
    char_to_id: HashMap<char, u32>,
    id_to_char: Vec<char>,
    vocab_size: usize,
    table_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct VocabJson {
    #[serde(rename = "type")]
    vocab_type: Option<String>,
    chars: Option<Vec<String>>,
    vocab_size: Option<usize>,
}

fn hash_char_table(id_to_char: &[char], vocab_size: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update((vocab_size as u64).to_le_bytes());
    for &ch in id_to_char {
        hasher.update(u32::from(ch).to_le_bytes());
    }
    format!("sha256:{:x}", hasher.finalize())
}

impl CharTokenizer {
    /// Loads a character tokenizer from a vocab.json file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, std::io::Error> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;

        let parsed: VocabJson = serde_json::from_str(&contents)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        if let Some(char_strings) = parsed.chars {
            if char_strings.is_empty() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "vocab.json 'chars' array cannot be empty",
                ));
            }
            let mut char_to_id = HashMap::with_capacity(char_strings.len());
            let mut id_to_char = Vec::with_capacity(char_strings.len());

            for (id, s) in char_strings.into_iter().enumerate() {
                let ch = s.chars().next().unwrap_or(' ');
                char_to_id.insert(ch, id as u32);
                id_to_char.push(ch);
            }

            let vocab_size = parsed.vocab_size.unwrap_or(id_to_char.len());
            if vocab_size < id_to_char.len() || vocab_size == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "vocab.json vocab_size ({vocab_size}) is smaller than character table ({})",
                        id_to_char.len()
                    ),
                ));
            }
            let table_sha256 = hash_char_table(&id_to_char, vocab_size);
            Ok(Self {
                char_to_id,
                id_to_char,
                vocab_size,
                table_sha256,
            })
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "vocab.json does not contain a 'chars' array",
            ))
        }
    }

    /// Constructs a character tokenizer from a predefined slice of characters.
    pub fn from_chars(chars: &[char]) -> Self {
        let mut char_to_id = HashMap::with_capacity(chars.len());
        let mut id_to_char = Vec::with_capacity(chars.len());

        for (id, &ch) in chars.iter().enumerate() {
            char_to_id.insert(ch, id as u32);
            id_to_char.push(ch);
        }

        let vocab_size = chars.len();
        let table_sha256 = hash_char_table(&id_to_char, vocab_size);
        Self {
            char_to_id,
            id_to_char,
            vocab_size,
            table_sha256,
        }
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.chars()
            .map(|c| *self.char_to_id.get(&c).unwrap_or(&0))
            .collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let mut out = String::with_capacity(tokens.len());
        for &t in tokens {
            if let Some(&ch) = self.id_to_char.get(t as usize) {
                out.push(ch);
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn kind(&self) -> &'static str {
        "char"
    }

    fn identity(&self) -> String {
        format!("char:v1:{}:{}", self.vocab_size, self.table_sha256)
    }

    fn encode_checked(&self, text: &str) -> Result<Vec<u32>, String> {
        if self.vocab_size == 0 || self.id_to_char.is_empty() {
            return Err("Character tokenizer vocabulary is empty".into());
        }
        let mut out = Vec::with_capacity(text.chars().count());
        for (byte_offset, ch) in text.char_indices() {
            let Some(&id) = self.char_to_id.get(&ch) else {
                return Err(format!(
                    "Character {ch:?} at byte offset {byte_offset} is not in character tokenizer vocabulary"
                ));
            };
            out.push(id);
        }
        Ok(out)
    }
}

/// GPT-2 Byte Pair Encoding (BPE) subword tokenizer powered by `tiktoken-rs`.
pub struct BpeTokenizer {
    bpe: CoreBPE,
}

impl BpeTokenizer {
    /// Initializes standard GPT-2 BPE tokenizer (vocab size: 50,257).
    pub fn new_gpt2() -> anyhow::Result<Self> {
        let bpe = tiktoken_rs::r50k_base()?;
        Ok(Self { bpe })
    }

    /// Loads a BPE tokenizer from a `tokenizer.json` file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<HfTokenizer, std::io::Error> {
        HfTokenizer::from_file(path)
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe
            .encode_with_special_tokens(text)
            .into_iter()
            .collect()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.bpe.decode(tokens).unwrap_or_else(|_| String::new())
    }

    fn vocab_size(&self) -> usize {
        50257
    }

    fn kind(&self) -> &'static str {
        "gpt2-bpe"
    }

    fn identity(&self) -> String {
        "gpt2-bpe:r50k_base:50257".into()
    }
}

/// HuggingFace BPE/subword tokenizer loaded from a `tokenizer.json` file.
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    artifact_sha256: String,
    model_kind: HfModelKind,
}

impl HfTokenizer {
    /// Loads a tokenizer directly from in-memory `tokenizer.json` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, std::io::Error> {
        let artifact_sha256 = format!("sha256:{:x}", Sha256::digest(bytes));
        let model_kind = HfModelKind::from_tokenizer_json(bytes);
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(Self {
            inner,
            artifact_sha256,
            model_kind,
        })
    }

    /// Loads a tokenizer from a HuggingFace `tokenizer.json` file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, std::io::Error> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    pub fn model_kind(&self) -> HfModelKind {
        self.model_kind
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_checked(text).unwrap_or_default()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner.decode(tokens, true).unwrap_or_default()
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn kind(&self) -> &'static str {
        self.model_kind.tokenizer_kind()
    }

    fn identity(&self) -> String {
        format!("hf:{}:{}", self.artifact_sha256, self.vocab_size())
    }

    fn encode_checked(&self, text: &str) -> Result<Vec<u32>, String> {
        self.inner
            .encode(text, false)
            .map(|enc| enc.get_ids().to_vec())
            .map_err(|e| format!("HuggingFace tokenizer encode failed: {e}"))
    }
}

/// Concrete facade used when callers want one tokenizer type while retaining
/// pluggable implementations underneath.
#[derive(Clone)]
pub struct ModularTokenizer {
    config: TokenizerConfig,
    inner: Arc<dyn Tokenizer>,
}

impl ModularTokenizer {
    pub fn load(config: TokenizerConfig) -> Result<Self, String> {
        TokenizerRegistry::resolve(config)
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }
}

impl Tokenizer for ModularTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner.decode(tokens)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn kind(&self) -> &'static str {
        self.inner.kind()
    }

    fn identity(&self) -> String {
        self.inner.identity()
    }

    fn encode_checked(&self, text: &str) -> Result<Vec<u32>, String> {
        self.inner.encode_checked(text)
    }
}

/// Central tokenizer registry. New tokenization strategies are added here once
/// and immediately become available to text training, VLM captions, conversion,
/// checkpoint resume, and inference.
pub struct TokenizerRegistry;

impl TokenizerRegistry {
    pub fn resolve(config: TokenizerConfig) -> Result<ModularTokenizer, String> {
        let inner = Self::resolve_inner(&config)?;
        Ok(ModularTokenizer { config, inner })
    }

    fn artifact(config: &TokenizerConfig) -> Result<&Path, String> {
        let path = config.artifact.as_deref().ok_or_else(|| {
            format!(
                "Tokenizer strategy '{}' requires --tokenizer-path FILE",
                config.kind
            )
        })?;
        if !path.is_file() {
            return Err(format!("Tokenizer artifact not found: {}", path.display()));
        }
        Ok(path)
    }

    fn load_hf(
        config: &TokenizerConfig,
        expected: Option<HfModelKind>,
    ) -> Result<Arc<dyn Tokenizer>, String> {
        let path = Self::artifact(config)?;
        let tokenizer = HfTokenizer::from_file(path).map_err(|e| {
            format!(
                "Failed to load Hugging Face tokenizer {}: {e}",
                path.display()
            )
        })?;
        if let Some(expected) = expected {
            if tokenizer.model_kind() != expected {
                return Err(format!(
                    "Tokenizer {} contains {:?}, but strategy '{}' requires {:?}",
                    path.display(),
                    tokenizer.model_kind(),
                    config.kind,
                    expected
                ));
            }
        }
        Ok(Arc::new(tokenizer))
    }

    fn resolve_inner(config: &TokenizerConfig) -> Result<Arc<dyn Tokenizer>, String> {
        match config.kind {
            TokenizerKind::Auto => {
                let Some(path) = config.artifact.as_deref() else {
                    return Ok(Arc::new(ByteTokenizer));
                };
                if !path.is_file() {
                    return Err(format!("Tokenizer artifact not found: {}", path.display()));
                }
                let bytes = std::fs::read(path)
                    .map_err(|e| format!("Failed to read tokenizer {}: {e}", path.display()))?;
                let is_char_vocab = serde_json::from_slice::<serde_json::Value>(&bytes)
                    .ok()
                    .and_then(|value| value.get("chars").cloned())
                    .is_some_and(|chars| chars.is_array());
                if is_char_vocab {
                    return CharTokenizer::from_file(path)
                        .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn Tokenizer>)
                        .map_err(|e| {
                            format!("Failed to load character tokenizer {}: {e}", path.display())
                        });
                }
                Self::load_hf(config, None)
            }
            TokenizerKind::Byte => {
                if config.artifact.is_some() {
                    return Err(
                        "Cannot combine byte tokenization with --tokenizer-path; use --tokenizer auto to detect the artifact"
                            .into(),
                    );
                }
                Ok(Arc::new(ByteTokenizer))
            }
            TokenizerKind::BytePatch => {
                if config.artifact.is_some() {
                    return Err(
                        "The byte-patch codec is tokenizer-free and does not accept --tokenizer-path"
                            .into(),
                    );
                }
                Ok(Arc::new(ByteCodec))
            }
            TokenizerKind::Char => {
                let path = Self::artifact(config)?;
                CharTokenizer::from_file(path)
                    .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn Tokenizer>)
                    .map_err(|e| {
                        format!("Failed to load character tokenizer {}: {e}", path.display())
                    })
            }
            TokenizerKind::Bpe => {
                if config.artifact.is_some() {
                    Self::load_hf(config, None)
                } else {
                    BpeTokenizer::new_gpt2()
                        .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn Tokenizer>)
                        .map_err(|e| format!("Failed to initialize GPT-2 BPE tokenizer: {e}"))
                }
            }
            TokenizerKind::Gpt2Bpe => {
                if config.artifact.is_some() {
                    return Err(
                        "GPT-2 BPE is built in and does not accept --tokenizer-path; use --tokenizer hf or auto for an artifact"
                            .into(),
                    );
                }
                BpeTokenizer::new_gpt2()
                    .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn Tokenizer>)
                    .map_err(|e| format!("Failed to initialize GPT-2 BPE tokenizer: {e}"))
            }
            TokenizerKind::HuggingFace => Self::load_hf(config, None),
            TokenizerKind::HfBpe | TokenizerKind::CorpusBpe => {
                Self::load_hf(config, Some(HfModelKind::Bpe))
            }
            TokenizerKind::WordPiece => Self::load_hf(config, Some(HfModelKind::WordPiece)),
            TokenizerKind::Unigram => Self::load_hf(config, Some(HfModelKind::Unigram)),
            TokenizerKind::WordLevel => Self::load_hf(config, Some(HfModelKind::WordLevel)),
        }
    }
}

/// Resolves the training tokenizer strictly from CLI/UI strategy and artifact path,
/// failing loudly rather than silently falling back to byte-level tokenization.
pub fn resolve_training_tokenizer(
    strategy: &str,
    explicit_path: Option<&Path>,
    explicit_strategy_from_cli: bool,
) -> Result<Arc<dyn Tokenizer>, String> {
    let mut config = TokenizerConfig::from_legacy(strategy, explicit_path)?;
    // Preserve the historical behavior where an artifact path without an
    // explicitly selected strategy was auto-detected instead of rejected by
    // the default `byte` strategy.
    if explicit_path.is_some() && !explicit_strategy_from_cli && config.kind == TokenizerKind::Byte
    {
        config.kind = TokenizerKind::Auto;
    }
    ModularTokenizer::load(config).map(|tokenizer| Arc::new(tokenizer) as Arc<dyn Tokenizer>)
}

/// Resolves the tokenizer for dataset pre-tokenization (`.bin` conversion) strictly
/// without falling back to unrelated tokenizers when a path or custom vocab is given.
pub fn resolve_converter_tokenizer(
    explicit_path: Option<&Path>,
    explicit_strategy: Option<&str>,
    vocab_size: Option<usize>,
) -> Result<Arc<dyn Tokenizer>, String> {
    if let Some(path) = explicit_path {
        return resolve_training_tokenizer(
            explicit_strategy.unwrap_or("byte"),
            Some(path),
            explicit_strategy.is_some(),
        );
    }
    if let Some(strategy) = explicit_strategy {
        return resolve_training_tokenizer(strategy, None, true);
    }
    match vocab_size {
        Some(256) => Ok(Arc::new(ByteTokenizer)),
        None | Some(50257) => BpeTokenizer::new_gpt2()
            .map(|t| Arc::new(t) as Arc<dyn Tokenizer>)
            .map_err(|e| format!("Failed to initialize GPT-2 BPE tokenizer: {e}")),
        Some(other) => Err(format!(
            "Cannot pre-tokenize for vocab_size={other} without --tokenizer-path (train a tokenizer first or pass --tokenizer-path)"
        )),
    }
}

/// Checkpoint and caller hints required to select and verify an inference tokenizer.
#[derive(Debug, Clone, Copy)]
pub struct InferenceTokenizerSpec<'a> {
    pub explicit_path: Option<&'a Path>,
    pub explicit_strategy: Option<&'a str>,
    pub checkpoint_path: Option<&'a Path>,
    pub model_vocab_size: usize,
    pub checkpoint_tokenizer_id: Option<&'a str>,
    pub checkpoint_tokenizer_sha256: Option<&'a str>,
}

fn sha256_file_digest(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read tokenizer {}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", Sha256::digest(bytes)))
}

fn find_adjacent_inference_artifact(
    spec: &InferenceTokenizerSpec<'_>,
) -> Option<(Arc<dyn Tokenizer>, String)> {
    let ckpt = spec.checkpoint_path?;
    let mut current = if ckpt.is_dir() {
        Some(ckpt)
    } else {
        ckpt.parent()
    };
    for _ in 0..3 {
        let Some(dir) = current else {
            break;
        };
        for (file_name, is_hf) in [("tokenizer.json", true), ("vocab.json", false)] {
            let candidate = dir.join(file_name);
            if !candidate.is_file() {
                continue;
            }
            let Ok(sha) = sha256_file_digest(&candidate) else {
                continue;
            };
            let loaded: Option<Arc<dyn Tokenizer>> = if is_hf {
                HfTokenizer::from_file(&candidate)
                    .ok()
                    .map(|t| Arc::new(t) as Arc<dyn Tokenizer>)
            } else {
                CharTokenizer::from_file(&candidate)
                    .ok()
                    .map(|t| Arc::new(t) as Arc<dyn Tokenizer>)
            };
            let Some(tok) = loaded else {
                continue;
            };
            if let Some(expected_sha) = spec.checkpoint_tokenizer_sha256 {
                if sha != expected_sha {
                    continue;
                }
            }
            if let Some(expected_id) = spec.checkpoint_tokenizer_id {
                if tok.identity() != expected_id {
                    continue;
                }
            } else if spec.checkpoint_tokenizer_sha256.is_none()
                && tok.vocab_size() != spec.model_vocab_size
            {
                continue;
            }
            return Some((tok, sha));
        }
        current = dir.parent();
    }
    None
}

/// Resolves the inference tokenizer and verifies it matches checkpoint metadata
/// and model vocabulary size without falling back to 256-byte wrapping.
pub fn resolve_inference_tokenizer(
    spec: &InferenceTokenizerSpec<'_>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let (tok, loaded_sha): (Arc<dyn Tokenizer>, Option<String>) = if let Some(path) =
        spec.explicit_path
    {
        if !path.is_file() {
            return Err(format!("Tokenizer artifact not found: {}", path.display()));
        }
        let sha = sha256_file_digest(path)?;
        let tok = resolve_training_tokenizer(
            spec.explicit_strategy.unwrap_or("byte"),
            Some(path),
            spec.explicit_strategy.is_some(),
        )?;
        (tok, Some(sha))
    } else if let Some(strategy) = spec.explicit_strategy {
        (resolve_training_tokenizer(strategy, None, true)?, None)
    } else if let Some(expected_id) = spec.checkpoint_tokenizer_id {
        if expected_id.starts_with("byte:") {
            (Arc::new(ByteTokenizer) as Arc<dyn Tokenizer>, None)
        } else if expected_id.starts_with("byte-patch:") {
            (Arc::new(ByteCodec) as Arc<dyn Tokenizer>, None)
        } else if expected_id.starts_with("gpt2-bpe:") {
            let bpe = BpeTokenizer::new_gpt2()
                .map_err(|e| format!("Failed to initialize GPT-2 BPE tokenizer: {e}"))?;
            (Arc::new(bpe) as Arc<dyn Tokenizer>, None)
        } else if expected_id.starts_with("hf:") || expected_id.starts_with("char:") {
            if let Some((tok, sha)) = find_adjacent_inference_artifact(spec) {
                (tok, Some(sha))
            } else {
                return Err(format!(
                    "Checkpoint requires tokenizer '{expected_id}'; pass --tokenizer-path FILE"
                ));
            }
        } else {
            return Err(format!(
                "Unsupported checkpoint tokenizer identity '{expected_id}'; pass --tokenizer-path FILE"
            ));
        }
    } else if let Some((tok, sha)) = find_adjacent_inference_artifact(spec) {
        (tok, Some(sha))
    } else if let Some(expected_sha) = spec.checkpoint_tokenizer_sha256 {
        return Err(format!(
            "Checkpoint requires tokenizer artifact matching {expected_sha}; pass --tokenizer-path FILE"
        ));
    } else if spec.model_vocab_size == 50257 {
        let bpe = BpeTokenizer::new_gpt2()
            .map_err(|e| format!("Failed to initialize GPT-2 BPE tokenizer: {e}"))?;
        (Arc::new(bpe) as Arc<dyn Tokenizer>, None)
    } else if spec.model_vocab_size == 256 {
        (Arc::new(ByteTokenizer) as Arc<dyn Tokenizer>, None)
    } else if spec.model_vocab_size == BYTE_PATCH_VOCAB_SIZE {
        (Arc::new(ByteCodec) as Arc<dyn Tokenizer>, None)
    } else {
        return Err(format!(
            "Cannot infer tokenizer for model with vocab_size={}; place tokenizer.json/vocab.json beside the checkpoint or pass --tokenizer-path FILE",
            spec.model_vocab_size
        ));
    };

    if let Some(expected_sha) = spec.checkpoint_tokenizer_sha256 {
        if loaded_sha.as_deref() != Some(expected_sha) {
            return Err(format!(
                "Tokenizer artifact hash mismatch: checkpoint expects {expected_sha}, got {}",
                loaded_sha
                    .as_deref()
                    .unwrap_or("builtin tokenizer without artifact file")
            ));
        }
    }
    if let Some(expected_id) = spec.checkpoint_tokenizer_id {
        let actual_id = tok.identity();
        if actual_id != expected_id {
            return Err(format!(
                "Tokenizer mismatch: checkpoint requires '{expected_id}', resolved '{actual_id}'"
            ));
        }
    }
    if tok.vocab_size() > spec.model_vocab_size {
        return Err(format!(
            "Tokenizer '{}' (vocab_size={}) exceeds model vocab_size ({})",
            tok.identity(),
            tok.vocab_size(),
            spec.model_vocab_size
        ));
    }
    if tok.kind() == "byte"
        && spec.model_vocab_size > 256
        && spec.checkpoint_tokenizer_id != Some("byte:v1:256")
        && spec.explicit_strategy != Some("byte")
    {
        return Err(format!(
            "Refusing byte tokenizer fallback for model with vocab_size={}; pass matching --tokenizer / --tokenizer-path",
            spec.model_vocab_size
        ));
    }
    Ok(tok)
}

/// Automatically detects and loads the best matching tokenizer:
/// 1. If explicit `explicit_path` exists and is a file:
///    - First attempts `HfTokenizer::from_file`.
///    - If that fails, attempts `CharTokenizer::from_file`.
/// 2. If `checkpoint_path` is provided, checks for `tokenizer.json` in:
///    - `checkpoint_dir/tokenizer.json`
///    - `checkpoint_dir/../tokenizer.json`
///    - `checkpoint_dir/../../tokenizer.json`
/// 3. If `vocab_size == 50257`: loads standard GPT-2 BPE (`BpeTokenizer::new_gpt2()`).
/// 4. Otherwise falls back to `ByteTokenizer`.
pub fn load_auto_tokenizer(
    explicit_path: Option<&Path>,
    checkpoint_path: Option<&Path>,
    vocab_size: usize,
) -> Box<dyn Tokenizer> {
    if let Some(path) = explicit_path {
        if path.is_file() {
            if let Ok(tok) = HfTokenizer::from_file(path) {
                return Box::new(tok);
            }
            if let Ok(tok) = CharTokenizer::from_file(path) {
                return Box::new(tok);
            }
        }
    }
    if let Some(ckpt) = checkpoint_path {
        if let Some(dir) = ckpt.parent() {
            let cand1 = dir.join("tokenizer.json");
            if cand1.is_file() {
                if let Ok(tok) = HfTokenizer::from_file(&cand1) {
                    return Box::new(tok);
                }
            }
            if let Some(p2) = dir.parent() {
                let cand2 = p2.join("tokenizer.json");
                if cand2.is_file() {
                    if let Ok(tok) = HfTokenizer::from_file(&cand2) {
                        return Box::new(tok);
                    }
                }
                if let Some(p3) = p2.parent() {
                    let cand3 = p3.join("tokenizer.json");
                    if cand3.is_file() {
                        if let Ok(tok) = HfTokenizer::from_file(&cand3) {
                            return Box::new(tok);
                        }
                    }
                }
            }
        }
    }
    if vocab_size == 50257 {
        if let Ok(bpe) = BpeTokenizer::new_gpt2() {
            return Box::new(bpe);
        }
    }
    Box::new(ByteTokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_tokenizer_roundtrip() {
        let tok = ByteTokenizer;
        assert_eq!(tok.vocab_size(), 256);

        let input = "Hello, Zigma Neural Engine!";
        let encoded = tok.encode(input);
        assert_eq!(encoded.len(), input.len());

        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_char_tokenizer_roundtrip() {
        let chars = vec!['H', 'e', 'l', 'o', ' ', 'Z', 'i', 'g', 'm', 'a', '!'];
        let tok = CharTokenizer::from_chars(&chars);
        assert_eq!(tok.vocab_size(), chars.len());

        let input = "Hello Zigma!";
        let encoded = tok.encode(input);
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_bpe_tokenizer_gpt2_encode_decode() {
        let tok = BpeTokenizer::new_gpt2().expect("Failed to initialize GPT-2 BPE");
        assert_eq!(tok.vocab_size(), 50257);

        let prompt = "The quick brown fox jumps over the lazy dog.";
        let tokens = tok.encode(prompt);
        // In BPE, multiple characters are fused into single subwords:
        assert!(tokens.len() < prompt.len());

        let decoded = tok.decode(&tokens);
        assert_eq!(decoded, prompt);
    }

    #[test]
    fn test_load_auto_tokenizer_fallback_order() {
        // Without path or 50257 vocab size, falls back to ByteTokenizer
        let tok = load_auto_tokenizer(None, None, 128);
        assert_eq!(tok.vocab_size(), 256);
        let encoded = tok.encode("hello");
        assert_eq!(encoded, vec![104, 101, 108, 108, 111]);

        // With 50257 vocab size, loads standard GPT-2 BPE
        let tok_gpt2 = load_auto_tokenizer(None, None, 50257);
        assert_eq!(tok_gpt2.vocab_size(), 50257);

        // Verify custom HuggingFace BPE tokenizer loading via a deterministic temp fixture
        let unique_id = format!(
            "zigma-test-tok-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        );
        let tmp_tok_path = std::env::temp_dir().join(unique_id);
        let minimal_hf_bpe = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": null,
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "vocab": {
      "<unk>": 0,
      "z": 1,
      "i": 2,
      "g": 3,
      "m": 4,
      "a": 5,
      "zi": 6,
      "zig": 7,
      "zigm": 8,
      "zigma": 9
    },
    "merges": [
      "z i",
      "zi g",
      "zig m",
      "zigm a"
    ]
  }
}"#;
        std::fs::write(&tmp_tok_path, minimal_hf_bpe).expect("write temp BPE tokenizer.json");
        let tok_custom_fixture = load_auto_tokenizer(Some(&tmp_tok_path), None, 8192);
        let _ = std::fs::remove_file(&tmp_tok_path);

        assert_eq!(tok_custom_fixture.vocab_size(), 10);
        let fixture_encoded = tok_custom_fixture.encode("zigma");
        assert_eq!(fixture_encoded, vec![9]);
        assert_eq!(tok_custom_fixture.decode(&fixture_encoded), "zigma");

        // If a local BPE tokenizer exists (via ZIGMA_TEST_TOKENIZER_PATH,
        // ZIGMA_TEST_BPE_TOKENIZER, or ./data), test loading it.
        let custom_path = std::env::var_os("ZIGMA_TEST_TOKENIZER_PATH")
            .or_else(|| std::env::var_os("ZIGMA_TEST_BPE_TOKENIZER"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("data/bpe8k-canonical/tokenizer.json"));
        if custom_path.is_file() {
            let tok_custom = load_auto_tokenizer(Some(&custom_path), None, 8192);
            assert!(tok_custom.vocab_size() > 256);
            let encoded = tok_custom.encode("18 female neon green hair");
            // Should be BPE subwords, not 25 individual characters:
            assert!(encoded.len() < 25);
            let decoded = tok_custom.decode(&encoded);
            assert_eq!(decoded.trim(), "18 female neon green hair");
        }
    }

    #[test]
    fn byte_patch_tokenizer_resolves_without_artifact_and_roundtrips_utf8() {
        let tok = resolve_training_tokenizer("byte-patch", None, true)
            .expect("resolve byte-patch tokenizer");
        assert_eq!(tok.kind(), "byte-patch");
        assert_eq!(tok.identity(), crate::training::BYTE_PATCH_IDENTITY);
        assert_eq!(tok.vocab_size(), crate::training::BYTE_PATCH_VOCAB_SIZE);
        let text = "Zigma café 日本語 🦀";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text);
        assert!(resolve_training_tokenizer(
            "byte-patch",
            Some(std::path::Path::new("tokenizer.json")),
            true
        )
        .is_err());

        let inferred = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: None,
            explicit_strategy: None,
            checkpoint_path: None,
            model_vocab_size: crate::training::BYTE_PATCH_VOCAB_SIZE,
            checkpoint_tokenizer_id: Some(crate::training::BYTE_PATCH_IDENTITY),
            checkpoint_tokenizer_sha256: None,
        })
        .expect("infer byte-patch tokenizer");
        assert_eq!(inferred.identity(), crate::training::BYTE_PATCH_IDENTITY);
        assert_eq!(inferred.decode(&inferred.encode(text)), text);
    }

    #[test]
    fn char_tokenizer_encode_checked_rejects_unknown_char() {
        let tok = CharTokenizer::from_chars(&['a', 'b', 'c']);
        assert_eq!(tok.encode_checked("cab").unwrap(), vec![2, 0, 1]);
        let err = tok.encode_checked("ca!b").unwrap_err();
        assert!(err.contains("not in character tokenizer vocabulary"));
    }

    #[test]
    fn tokenizer_kind_aliases_and_hf_models_are_detected() {
        assert_eq!(
            TokenizerKind::from_str("bytes").unwrap(),
            TokenizerKind::Byte
        );
        assert_eq!(
            TokenizerKind::from_str("sentencepiece").unwrap(),
            TokenizerKind::Unigram
        );
        assert_eq!(
            TokenizerKind::from_str("gpt-2").unwrap(),
            TokenizerKind::Gpt2Bpe
        );
        assert!(TokenizerKind::from_str("not-a-tokenizer").is_err());

        for (model, expected) in [
            ("BPE", HfModelKind::Bpe),
            ("WordPiece", HfModelKind::WordPiece),
            ("Unigram", HfModelKind::Unigram),
            ("WordLevel", HfModelKind::WordLevel),
        ] {
            let json = format!(r#"{{"model":{{"type":"{model}"}}}}"#);
            assert_eq!(HfModelKind::from_tokenizer_json(json.as_bytes()), expected);
        }
    }

    #[test]
    fn modular_registry_auto_detects_character_vocab_and_preserves_identity() {
        let dir = std::env::temp_dir().join(format!("zigma-modular-tok-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let vocab_path = dir.join("vocab.json");
        std::fs::write(
            &vocab_path,
            r#"{"type":"char","chars":["a","b"," "],"vocab_size":3}"#,
        )
        .unwrap();

        let tokenizer =
            ModularTokenizer::load(TokenizerConfig::new(TokenizerKind::Auto, Some(vocab_path)))
                .unwrap();
        assert_eq!(tokenizer.kind(), "char");
        assert_eq!(
            tokenizer.encode_checked("ab ba").unwrap(),
            vec![0, 1, 2, 1, 0]
        );
        assert!(tokenizer.identity().starts_with("char:v1:3:sha256:"));

        let byte = ModularTokenizer::load(TokenizerConfig::new(TokenizerKind::Auto, None)).unwrap();
        assert_eq!(byte.kind(), "byte");
        assert!(
            ModularTokenizer::load(TokenizerConfig::new(
                TokenizerKind::Gpt2Bpe,
                Some(dir.join("tokenizer.json")),
            ))
            .is_err()
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn resolve_converter_tokenizer_rejects_bad_paths_and_custom_vocab_without_artifact() {
        let missing = Path::new("/nonexistent/zigma_missing_tokenizer.json");
        assert!(resolve_converter_tokenizer(Some(missing), None, Some(50257)).is_err());
        assert!(resolve_converter_tokenizer(None, None, Some(8192)).is_err());
        assert_eq!(
            resolve_converter_tokenizer(None, None, Some(256))
                .unwrap()
                .kind(),
            "byte"
        );
        assert_eq!(
            resolve_converter_tokenizer(None, None, Some(50257))
                .unwrap()
                .vocab_size(),
            50257
        );
    }

    #[test]
    fn resolve_inference_tokenizer_enforces_metadata_and_refuses_byte_fallback() {
        use crate::training::corpus_bpe::CorpusBpeTokenizer;

        let dir = std::env::temp_dir().join(format!("zigma-inf-tok-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = dir.join("corpus.txt");
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
        std::fs::write(&corpus, &text).unwrap();

        let bpe = CorpusBpeTokenizer::train(&corpus, 512).unwrap();
        let ckpt_dir = dir.join("ckpts/step_00000010");
        std::fs::create_dir_all(&ckpt_dir).unwrap();
        let ckpt_file = ckpt_dir.join("checkpoint.json");
        std::fs::write(&ckpt_file, b"{}").unwrap();

        // No tokenizer.json beside checkpoint & vocab=512 -> refuses silent byte fallback.
        let err_missing = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: None,
            explicit_strategy: None,
            checkpoint_path: Some(&ckpt_file),
            model_vocab_size: bpe.vocab_size(),
            checkpoint_tokenizer_id: Some(&bpe.identity()),
            checkpoint_tokenizer_sha256: None,
        })
        .err()
        .expect("must refuse missing 512-vocab tokenizer");
        assert!(err_missing.contains("tokenizer"));

        // Write adjacent tokenizer.json -> discovers and verifies identity & hash.
        let tok_path = dir.join("ckpts/tokenizer.json");
        bpe.save(&tok_path).unwrap();
        let raw_bytes = std::fs::read(&tok_path).unwrap();
        let tok_sha = format!("sha256:{:x}", Sha256::digest(&raw_bytes));

        let resolved = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: None,
            explicit_strategy: None,
            checkpoint_path: Some(&ckpt_file),
            model_vocab_size: bpe.vocab_size(),
            checkpoint_tokenizer_id: Some(&bpe.identity()),
            checkpoint_tokenizer_sha256: Some(&tok_sha),
        })
        .expect("adjacent matching tokenizer.json must resolve");
        assert_eq!(resolved.identity(), bpe.identity());

        // Mismatched hash or explicit wrong strategy is rejected.
        assert!(
            resolve_inference_tokenizer(&InferenceTokenizerSpec {
                explicit_path: Some(&tok_path),
                explicit_strategy: None,
                checkpoint_path: Some(&ckpt_file),
                model_vocab_size: bpe.vocab_size(),
                checkpoint_tokenizer_id: None,
                checkpoint_tokenizer_sha256: Some("sha256:deadbeef"),
            })
            .is_err()
        );

        assert!(
            resolve_inference_tokenizer(&InferenceTokenizerSpec {
                explicit_path: None,
                explicit_strategy: Some("bpe"),
                checkpoint_path: Some(&ckpt_file),
                model_vocab_size: bpe.vocab_size(),
                checkpoint_tokenizer_id: Some(&bpe.identity()),
                checkpoint_tokenizer_sha256: None,
            })
            .is_err()
        );

        // 256-vocab byte model works out of the box.
        let byte_tok = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: None,
            explicit_strategy: None,
            checkpoint_path: None,
            model_vocab_size: 256,
            checkpoint_tokenizer_id: None,
            checkpoint_tokenizer_sha256: None,
        })
        .expect("256-vocab byte model");
        assert_eq!(byte_tok.kind(), "byte");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
