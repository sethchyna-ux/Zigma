use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use tiktoken_rs::CoreBPE;

/// Universal Tokenizer trait for text encoding and decoding.
pub trait Tokenizer: Send + Sync {
    /// Encodes a textual string into a sequence of token IDs.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Decodes a sequence of token IDs back into human-readable text.
    fn decode(&self, tokens: &[u32]) -> String;

    /// The vocabulary size of this tokenizer.
    fn vocab_size(&self) -> usize;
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
}

/// Character-level tokenizer loaded from a `vocab.json` specification.
#[derive(Debug, Clone)]
pub struct CharTokenizer {
    char_to_id: HashMap<char, u32>,
    id_to_char: Vec<char>,
    vocab_size: usize,
}

#[derive(Debug, Deserialize, Serialize)]
struct VocabJson {
    #[serde(rename = "type")]
    vocab_type: Option<String>,
    chars: Option<Vec<String>>,
    vocab_size: Option<usize>,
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
            let mut char_to_id = HashMap::with_capacity(char_strings.len());
            let mut id_to_char = Vec::with_capacity(char_strings.len());

            for (id, s) in char_strings.into_iter().enumerate() {
                let ch = s.chars().next().unwrap_or(' ');
                char_to_id.insert(ch, id as u32);
                id_to_char.push(ch);
            }

            let vocab_size = parsed.vocab_size.unwrap_or(id_to_char.len());
            Ok(Self {
                char_to_id,
                id_to_char,
                vocab_size,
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

        Self {
            char_to_id,
            id_to_char,
            vocab_size: chars.len(),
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
}

/// HuggingFace BPE/subword tokenizer loaded from a `tokenizer.json` file.
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
}

impl HfTokenizer {
    /// Loads a tokenizer from a HuggingFace `tokenizer.json` file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, std::io::Error> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(Self { inner })
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, false)
            .map(|enc| enc.get_ids().to_vec())
            .unwrap_or_default()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.inner
            .decode(tokens, true)
            .unwrap_or_default()
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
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

        // If tokenizer.json exists at data/bpe8k-heldout/tokenizer.json, test loading it
        let custom_path = Path::new("/Users/yocan/Zigma/data/bpe8k-heldout/tokenizer.json");
        if custom_path.is_file() {
            let tok_custom = load_auto_tokenizer(Some(custom_path), None, 8192);
            assert!(tok_custom.vocab_size() > 256);
            let encoded = tok_custom.encode("18 female neon green hair");
            // Should be BPE subwords, not 25 individual characters:
            assert!(encoded.len() < 25);
            let decoded = tok_custom.decode(&encoded);
            assert_eq!(decoded.trim(), "18 female neon green hair");
        }
    }
}
