//! Opt-in tokenizer-free **byte-patch** input path.
//!
//! The default Zigma input path (`InputCodec::Bpe`) is untouched: BPE, CLIP, GGUF,
//! char and byte tokenizers keep working exactly as before. `InputCodec::BytePatch`
//! trains and decodes directly on raw UTF-8 bytes using a 261-symbol alphabet:
//! bytes `0..=255` plus explicit `PAD`/`BOS`/`EOS`/`MASK`/`CTRL` ids.
//!
//! The byte-patch pipeline has three stages:
//!
//! 1. [`LocalByteEncoder`] – maps the bytes of one patch to a patch state vector.
//! 2. [`PatchBoundaryPolicy`] – decides where patches start. A deterministic
//!    [`FixedStridePatcher`] ships today; [`EntropyThresholdPatcher`] is the hook for
//!    entropy- or learned-boundary dynamic patching (it consumes per-byte scores).
//! 3. [`LocalByteDecoder`] – reconstructs the bytes of a patch from its state.
//!
//! The reference encoder/decoder ([`ReferencePackEncoder`] / [`ReferencePackDecoder`])
//! are lossless, non-learned implementations that fix the shape contract and make the
//! stage plumbing testable; learned local encoders/decoders implement the same traits.
//!
//! All segmentation is UTF-8 aware: a *segment* is one codepoint (lead byte plus its
//! continuation bytes) or one special token, and masking/corruption never splits one.

use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::str::FromStr;
use thiserror::Error;

use super::tokenizer::Tokenizer;

/// Number of raw byte symbols (`0..=255`).
pub const BYTE_ALPHABET: u32 = 256;
pub const PAD_ID: u32 = 256;
pub const BOS_ID: u32 = 257;
pub const EOS_ID: u32 = 258;
pub const MASK_ID: u32 = 259;
pub const CTRL_ID: u32 = 260;
/// Total vocabulary: 256 bytes + PAD/BOS/EOS/MASK/CTRL.
pub const BYTE_PATCH_VOCAB_SIZE: usize = 261;
/// Stable tokenizer identity recorded in checkpoints and dataset sidecars.
pub const BYTE_PATCH_IDENTITY: &str = "byte-patch:v1:261";
/// Largest patch the default configuration may request.
pub const MAX_PATCH_STRIDE: usize = 4096;

#[derive(Debug, Error, PartialEq)]
pub enum ByteCodecError {
    #[error("invalid UTF-8 in decoded byte stream: {0}")]
    InvalidUtf8(String),
    #[error("token id {0} is outside the byte-patch vocabulary (0..261)")]
    TokenOutOfRange(u32),
    #[error("patch of {len} tokens exceeds encoder capacity {capacity}")]
    PatchTooLong { len: usize, capacity: usize },
    #[error("patch state has dimension {got}, expected {expected}")]
    StateDimMismatch { got: usize, expected: usize },
    #[error("corrupt patch state: {0}")]
    CorruptState(String),
    #[error("invalid byte-patch configuration: {0}")]
    InvalidConfig(String),
}

/// Input representation selected for a training run. `Bpe` is the legacy default
/// and covers every existing tokenizer strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InputCodec {
    #[default]
    Bpe,
    BytePatch,
}

impl InputCodec {
    pub const CLI_VALUES: &'static [&'static str] = &["bpe", "byte-patch"];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bpe => "bpe",
            Self::BytePatch => "byte-patch",
        }
    }
}

impl std::fmt::Display for InputCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for InputCodec {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bpe" | "tokenizer" | "default" => Ok(Self::Bpe),
            "byte-patch" | "bytepatch" | "byte_patch" => Ok(Self::BytePatch),
            other => Err(format!(
                "Unsupported input codec '{other}'; expected one of: {}",
                Self::CLI_VALUES.join(", ")
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Byte codec (Tokenizer implementation)
// ---------------------------------------------------------------------------

/// Raw-UTF-8 byte codec with explicit special ids.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteCodec;

impl ByteCodec {
    /// Encodes `text`, optionally wrapped in BOS/EOS.
    pub fn encode_with_specials(&self, text: &str, bos: bool, eos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() + 2);
        if bos {
            out.push(BOS_ID);
        }
        out.extend(text.as_bytes().iter().map(|&b| u32::from(b)));
        if eos {
            out.push(EOS_ID);
        }
        out
    }

    /// True for PAD/BOS/EOS/MASK/CTRL.
    pub fn is_special(token: u32) -> bool {
        (BYTE_ALPHABET..BYTE_PATCH_VOCAB_SIZE as u32).contains(&token)
    }

    /// Strict decode: special ids are skipped, any id beyond the vocabulary or any
    /// invalid UTF-8 is an error. `decode_strict(encode(s)) == s` for every `&str`.
    pub fn decode_strict(&self, tokens: &[u32]) -> Result<String, ByteCodecError> {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &t in tokens {
            if t < BYTE_ALPHABET {
                bytes.push(t as u8);
            } else if !Self::is_special(t) {
                return Err(ByteCodecError::TokenOutOfRange(t));
            }
        }
        String::from_utf8(bytes).map_err(|e| ByteCodecError::InvalidUtf8(e.to_string()))
    }

    /// Collects the byte payload (specials and out-of-range ids dropped).
    pub fn payload_bytes(tokens: &[u32]) -> Vec<u8> {
        tokens
            .iter()
            .filter(|&&t| t < BYTE_ALPHABET)
            .map(|&t| t as u8)
            .collect()
    }
}

impl Tokenizer for ByteCodec {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_specials(text, false, false)
    }

    fn decode(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&Self::payload_bytes(tokens)).into_owned()
    }

    fn vocab_size(&self) -> usize {
        BYTE_PATCH_VOCAB_SIZE
    }

    fn kind(&self) -> &'static str {
        "byte-patch"
    }

    fn identity(&self) -> String {
        BYTE_PATCH_IDENTITY.into()
    }
}

// ---------------------------------------------------------------------------
// UTF-8 segmentation
// ---------------------------------------------------------------------------

/// True when `token` is a UTF-8 continuation byte (`10xxxxxx`).
#[inline]
pub fn is_continuation(token: u32) -> bool {
    token < BYTE_ALPHABET && (token as u8 & 0xC0) == 0x80
}

/// Atomic segments of a token window: one per codepoint or special token.
///
/// A window cut mid-codepoint begins with orphan continuation bytes; they form
/// segment 0 and `orphan_head` is `true` so callers can protect them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segmentation {
    pub segments: Vec<Range<usize>>,
    pub orphan_head: bool,
}

pub fn segment_tokens(tokens: &[u32]) -> Segmentation {
    let mut segments = Vec::new();
    if tokens.is_empty() {
        return Segmentation {
            segments,
            orphan_head: false,
        };
    }
    let mut start = 0usize;
    for (i, &t) in tokens.iter().enumerate().skip(1) {
        if !is_continuation(t) || ByteCodec::is_special(tokens[start]) {
            segments.push(start..i);
            start = i;
        }
    }
    segments.push(start..tokens.len());
    Segmentation {
        segments,
        orphan_head: is_continuation(tokens[0]),
    }
}

/// Expands `mask` in place so every segment is either fully masked or fully clear.
pub fn snap_mask_to_segments(mask: &mut [bool], segments: &[Range<usize>]) {
    for seg in segments {
        if mask[seg.clone()].iter().any(|&m| m) {
            mask[seg.clone()].fill(true);
        }
    }
}

// ---------------------------------------------------------------------------
// Patch boundary policies
// ---------------------------------------------------------------------------

/// Stage-2 hook deciding where patches start.
///
/// Implementations return strictly increasing start offsets beginning with `0`
/// (empty for an empty window). `scores` carries optional per-token signals (for
/// example next-byte entropy from a small byte LM) that dynamic policies may use.
pub trait PatchBoundaryPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn boundaries(&self, tokens: &[u32], scores: Option<&[f32]>) -> Vec<usize>;
}

/// Converts boundary offsets into contiguous patch ranges covering `len` tokens.
pub fn patch_spans(boundaries: &[usize], len: usize) -> Vec<Range<usize>> {
    let mut spans = Vec::with_capacity(boundaries.len());
    for (i, &start) in boundaries.iter().enumerate() {
        let end = boundaries.get(i + 1).copied().unwrap_or(len);
        if start < end {
            spans.push(start..end);
        }
    }
    spans
}

fn snap_forward(tokens: &[u32], mut pos: usize) -> usize {
    while pos < tokens.len() && is_continuation(tokens[pos]) {
        pos += 1;
    }
    pos
}

/// Deterministic fixed-stride patcher. With `utf8_safe`, a boundary that would fall
/// inside a codepoint is moved forward to the next codepoint start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedStridePatcher {
    pub stride: usize,
    pub utf8_safe: bool,
}

impl FixedStridePatcher {
    pub fn new(stride: usize, utf8_safe: bool) -> Result<Self, ByteCodecError> {
        if stride == 0 || stride > MAX_PATCH_STRIDE {
            return Err(ByteCodecError::InvalidConfig(format!(
                "patch stride must be in 1..={MAX_PATCH_STRIDE}, got {stride}"
            )));
        }
        Ok(Self { stride, utf8_safe })
    }
}

impl PatchBoundaryPolicy for FixedStridePatcher {
    fn name(&self) -> &'static str {
        "fixed-stride"
    }

    fn boundaries(&self, tokens: &[u32], _scores: Option<&[f32]>) -> Vec<usize> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0usize];
        let mut candidate = self.stride;
        while candidate < tokens.len() {
            let pos = if self.utf8_safe {
                snap_forward(tokens, candidate)
            } else {
                candidate
            };
            if pos < tokens.len() && out.last().is_some_and(|&last| pos > last) {
                out.push(pos);
            }
            candidate += self.stride;
        }
        out
    }
}

/// Dynamic patcher hook: starts a new patch where the supplied score exceeds
/// `threshold` (after `min_patch` tokens) or when `max_patch` is reached. Without
/// scores it degrades to a fixed stride of `max_patch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntropyThresholdPatcher {
    pub threshold: f32,
    pub min_patch: usize,
    pub max_patch: usize,
    pub utf8_safe: bool,
}

impl PatchBoundaryPolicy for EntropyThresholdPatcher {
    fn name(&self) -> &'static str {
        "entropy-threshold"
    }

    fn boundaries(&self, tokens: &[u32], scores: Option<&[f32]>) -> Vec<usize> {
        let max_patch = self.max_patch.max(1);
        let min_patch = self.min_patch.clamp(1, max_patch);
        let Some(scores) = scores.filter(|s| s.len() == tokens.len()) else {
            return FixedStridePatcher {
                stride: max_patch,
                utf8_safe: self.utf8_safe,
            }
            .boundaries(tokens, None);
        };
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0usize];
        let mut last = 0usize;
        for i in 1..tokens.len() {
            let since = i - last;
            let wants = (scores[i] > self.threshold && since >= min_patch) || since >= max_patch;
            if !wants {
                continue;
            }
            let pos = if self.utf8_safe {
                snap_forward(tokens, i)
            } else {
                i
            };
            if pos < tokens.len() && pos > last {
                out.push(pos);
                last = pos;
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PatcherKind {
    #[default]
    FixedStride,
}

/// Serializable patcher selection recorded in checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PatcherConfig {
    pub kind: PatcherKind,
    pub stride: usize,
    pub utf8_safe: bool,
}

impl Default for PatcherConfig {
    fn default() -> Self {
        Self {
            kind: PatcherKind::FixedStride,
            stride: 4,
            utf8_safe: true,
        }
    }
}

impl PatcherConfig {
    pub fn validate(&self) -> Result<(), ByteCodecError> {
        FixedStridePatcher::new(self.stride, self.utf8_safe).map(|_| ())
    }

    pub fn build(&self) -> Result<Box<dyn PatchBoundaryPolicy>, ByteCodecError> {
        match self.kind {
            PatcherKind::FixedStride => Ok(Box::new(FixedStridePatcher::new(
                self.stride,
                self.utf8_safe,
            )?)),
        }
    }

    /// Longest patch this configuration can produce (stride plus a UTF-8 tail).
    pub fn max_patch_len(&self) -> usize {
        if self.utf8_safe {
            self.stride.saturating_add(3)
        } else {
            self.stride
        }
    }
}

// ---------------------------------------------------------------------------
// Three-stage pipeline
// ---------------------------------------------------------------------------

/// Stage 1: local byte encoder over one patch span.
pub trait LocalByteEncoder: Send + Sync {
    fn state_dim(&self) -> usize;
    fn encode_span(&self, span: &[u32], out: &mut [f32]) -> Result<(), ByteCodecError>;
}

/// Stage 3: local byte decoder reconstructing one patch from its state.
pub trait LocalByteDecoder: Send + Sync {
    fn state_dim(&self) -> usize;
    fn decode_span(&self, state: &[f32]) -> Result<Vec<u32>, ByteCodecError>;
}

/// Pooled patch representations plus the spans they cover.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchStates {
    pub dim: usize,
    pub spans: Vec<Range<usize>>,
    /// Row-major `[spans.len(), dim]`.
    pub data: Vec<f32>,
}

impl PatchStates {
    pub fn row(&self, idx: usize) -> &[f32] {
        &self.data[idx * self.dim..(idx + 1) * self.dim]
    }

    pub fn row_mut(&mut self, idx: usize) -> &mut [f32] {
        &mut self.data[idx * self.dim..(idx + 1) * self.dim]
    }
}

/// Lossless, non-learned reference stage-1 encoder: `[len, tok_0, .., tok_{cap-1}]`.
#[derive(Debug, Clone, Copy)]
pub struct ReferencePackEncoder {
    pub capacity: usize,
}

impl LocalByteEncoder for ReferencePackEncoder {
    fn state_dim(&self) -> usize {
        self.capacity + 1
    }

    fn encode_span(&self, span: &[u32], out: &mut [f32]) -> Result<(), ByteCodecError> {
        if span.len() > self.capacity {
            return Err(ByteCodecError::PatchTooLong {
                len: span.len(),
                capacity: self.capacity,
            });
        }
        if out.len() != self.state_dim() {
            return Err(ByteCodecError::StateDimMismatch {
                got: out.len(),
                expected: self.state_dim(),
            });
        }
        out.fill(0.0);
        out[0] = span.len() as f32;
        for (slot, &t) in out[1..].iter_mut().zip(span) {
            if t >= BYTE_PATCH_VOCAB_SIZE as u32 {
                return Err(ByteCodecError::TokenOutOfRange(t));
            }
            *slot = t as f32;
        }
        Ok(())
    }
}

/// Inverse of [`ReferencePackEncoder`]; rounds so sub-0.5 latent noise decodes exactly.
#[derive(Debug, Clone, Copy)]
pub struct ReferencePackDecoder {
    pub capacity: usize,
}

impl LocalByteDecoder for ReferencePackDecoder {
    fn state_dim(&self) -> usize {
        self.capacity + 1
    }

    fn decode_span(&self, state: &[f32]) -> Result<Vec<u32>, ByteCodecError> {
        if state.len() != self.state_dim() {
            return Err(ByteCodecError::StateDimMismatch {
                got: state.len(),
                expected: self.state_dim(),
            });
        }
        if !state.iter().all(|v| v.is_finite()) {
            return Err(ByteCodecError::CorruptState(
                "non-finite patch state".into(),
            ));
        }
        let len = state[0].round();
        if len < 0.0 || len as usize > self.capacity {
            return Err(ByteCodecError::CorruptState(format!(
                "patch length {len} outside 0..={}",
                self.capacity
            )));
        }
        let mut out = Vec::with_capacity(len as usize);
        for &v in &state[1..=len as usize] {
            let id = v.round();
            if id < 0.0 || id >= BYTE_PATCH_VOCAB_SIZE as f32 {
                return Err(ByteCodecError::CorruptState(format!(
                    "token id {id} outside vocabulary"
                )));
            }
            out.push(id as u32);
        }
        Ok(out)
    }
}

/// Encoder → patch boundary/pooling → decoder.
pub struct BytePatchPipeline<'a> {
    pub patcher: &'a dyn PatchBoundaryPolicy,
    pub encoder: &'a dyn LocalByteEncoder,
    pub decoder: &'a dyn LocalByteDecoder,
}

impl BytePatchPipeline<'_> {
    pub fn encode(
        &self,
        tokens: &[u32],
        scores: Option<&[f32]>,
    ) -> Result<PatchStates, ByteCodecError> {
        let spans = patch_spans(&self.patcher.boundaries(tokens, scores), tokens.len());
        let dim = self.encoder.state_dim();
        let mut data = vec![0.0f32; spans.len() * dim];
        for (i, span) in spans.iter().enumerate() {
            self.encoder
                .encode_span(&tokens[span.clone()], &mut data[i * dim..(i + 1) * dim])?;
        }
        Ok(PatchStates { dim, spans, data })
    }

    pub fn decode(&self, states: &PatchStates) -> Result<Vec<u32>, ByteCodecError> {
        if states.dim != self.decoder.state_dim() {
            return Err(ByteCodecError::StateDimMismatch {
                got: states.dim,
                expected: self.decoder.state_dim(),
            });
        }
        let mut out = Vec::new();
        for i in 0..states.spans.len() {
            out.extend(self.decoder.decode_span(states.row(i))?);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Aggregate run configuration
// ---------------------------------------------------------------------------

/// Codec, patcher and denoising settings. Recorded in `TrainerConfig`/checkpoints;
/// the default (legacy BPE path) is skipped on serialization so existing checkpoint
/// JSON and worker-snapshot hashes are byte-identical.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ByteModeConfig {
    pub codec: InputCodec,
    pub patcher: PatcherConfig,
    pub denoise: super::denoise::DenoiseConfig,
}

impl ByteModeConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn is_byte_patch(&self) -> bool {
        self.codec == InputCodec::BytePatch
    }

    /// Validates internal consistency and compatibility with the model vocabulary.
    pub fn validate(&self, model_vocab_size: usize) -> Result<(), String> {
        self.patcher.validate().map_err(|e| e.to_string())?;
        self.denoise.validate()?;
        if self.denoise.is_active() && !self.is_byte_patch() {
            return Err(format!(
                "--denoise {} requires --codec byte-patch (BPE/CLIP/GGUF tokenizers are unaffected)",
                self.denoise.mode
            ));
        }
        if self.is_byte_patch() && model_vocab_size < BYTE_PATCH_VOCAB_SIZE {
            return Err(format!(
                "codec byte-patch needs model vocab_size >= {BYTE_PATCH_VOCAB_SIZE} (256 bytes + PAD/BOS/EOS/MASK/CTRL), got {model_vocab_size}"
            ));
        }
        Ok(())
    }

    /// One-line description for logs, run manifests and the UI.
    pub fn summary(&self) -> String {
        if self.is_default() {
            return "bpe".into();
        }
        format!(
            "{} patcher=fixed-x{}{} denoise={}",
            self.codec,
            self.patcher.stride,
            if self.patcher.utf8_safe { "+utf8" } else { "" },
            self.denoise.mode
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_text() -> &'static str {
        "Zigma é日本語🦀 byte-patch ñ ok"
    }

    #[test]
    fn codec_round_trips_utf8_and_specials() {
        let codec = ByteCodec;
        for s in ["", "ascii", all_text(), "🦀🦀🦀"] {
            let ids = codec.encode(s);
            assert_eq!(ids.len(), s.len());
            assert_eq!(codec.decode_strict(&ids).unwrap(), s);
            assert_eq!(codec.decode(&ids), s);
        }
        let ids = codec.encode_with_specials("é", true, true);
        assert_eq!(ids.first(), Some(&BOS_ID));
        assert_eq!(ids.last(), Some(&EOS_ID));
        assert_eq!(codec.decode_strict(&ids).unwrap(), "é");
        assert_eq!(codec.vocab_size(), 261);
        assert_eq!(codec.identity(), BYTE_PATCH_IDENTITY);
        assert_eq!(codec.kind(), "byte-patch");
    }

    #[test]
    fn strict_decode_rejects_bad_utf8_and_out_of_range() {
        let codec = ByteCodec;
        assert!(matches!(
            codec.decode_strict(&[0xC3]),
            Err(ByteCodecError::InvalidUtf8(_))
        ));
        assert_eq!(
            codec.decode_strict(&[400]),
            Err(ByteCodecError::TokenOutOfRange(400))
        );
        // Lossy trait decode never panics.
        assert_eq!(codec.decode(&[0xC3, 65]), "\u{FFFD}A");
    }

    #[test]
    fn segmentation_never_splits_codepoints() {
        let ids = ByteCodec.encode("a é日🦀");
        let seg = segment_tokens(&ids);
        assert!(!seg.orphan_head);
        let lens: Vec<usize> = seg.segments.iter().map(|r| r.len()).collect();
        assert_eq!(lens, vec![1, 1, 2, 3, 4]);
        // Window cut mid-codepoint starts with orphan continuation bytes.
        let cut = &ids[3..];
        let seg = segment_tokens(cut);
        assert!(seg.orphan_head);
        assert_eq!(seg.segments[0], 0..1);
        // Specials are their own segments.
        let ids = vec![BOS_ID, 0xC3, 0xA9, EOS_ID];
        assert_eq!(segment_tokens(&ids).segments, vec![0..1, 1..3, 3..4]);
    }

    #[test]
    fn fixed_stride_patcher_is_deterministic_and_utf8_safe() {
        let ids = ByteCodec.encode("日本語日本語"); // 18 bytes, 3-byte chars
        let safe = FixedStridePatcher::new(4, true).unwrap();
        let b = safe.boundaries(&ids, None);
        assert_eq!(b, safe.boundaries(&ids, None));
        assert_eq!(b[0], 0);
        assert!(b.windows(2).all(|w| w[0] < w[1]));
        for &pos in &b {
            assert!(
                !is_continuation(ids[pos]),
                "boundary {pos} splits a codepoint"
            );
        }
        let raw = FixedStridePatcher::new(4, false).unwrap();
        assert_eq!(raw.boundaries(&ids, None), vec![0, 4, 8, 12, 16]);
        assert!(
            raw.boundaries(&ids, None)
                .iter()
                .any(|&p| is_continuation(ids[p]))
        );
        assert!(FixedStridePatcher::new(0, true).is_err());
        assert!(safe.boundaries(&[], None).is_empty());
    }

    #[test]
    fn entropy_hook_uses_scores_and_falls_back_without_them() {
        let ids = ByteCodec.encode("abcdefghij");
        let p = EntropyThresholdPatcher {
            threshold: 0.5,
            min_patch: 2,
            max_patch: 6,
            utf8_safe: true,
        };
        let mut scores = vec![0.0f32; ids.len()];
        scores[3] = 1.0;
        assert_eq!(p.boundaries(&ids, Some(&scores)), vec![0, 3, 9]);
        assert_eq!(p.boundaries(&ids, None), vec![0, 6]);
        assert_eq!(p.boundaries(&ids, Some(&[0.0])), vec![0, 6]);
    }

    #[test]
    fn three_stage_pipeline_round_trips_bytes() {
        let cfg = PatcherConfig::default();
        let patcher = cfg.build().unwrap();
        let enc = ReferencePackEncoder {
            capacity: cfg.max_patch_len(),
        };
        let dec = ReferencePackDecoder {
            capacity: cfg.max_patch_len(),
        };
        let pipe = BytePatchPipeline {
            patcher: patcher.as_ref(),
            encoder: &enc,
            decoder: &dec,
        };
        let ids = ByteCodec.encode(all_text());
        let states = pipe.encode(&ids, None).unwrap();
        assert!(states.spans.len() < ids.len());
        assert_eq!(states.dim, cfg.max_patch_len() + 1);
        assert_eq!(pipe.decode(&states).unwrap(), ids);
        assert_eq!(
            ByteCodec
                .decode_strict(&pipe.decode(&states).unwrap())
                .unwrap(),
            all_text()
        );

        let mut bad = states.clone();
        bad.row_mut(0)[0] = 99.0;
        assert!(matches!(
            pipe.decode(&bad),
            Err(ByteCodecError::CorruptState(_))
        ));
        let tiny = ReferencePackEncoder { capacity: 1 };
        assert!(matches!(
            tiny.encode_span(&[1, 2], &mut [0.0, 0.0]),
            Err(ByteCodecError::PatchTooLong { .. })
        ));
    }

    #[test]
    fn config_defaults_validate_and_summarize() {
        let cfg = ByteModeConfig::default();
        assert!(cfg.is_default());
        assert!(cfg.validate(50257).is_ok());
        assert_eq!(cfg.summary(), "bpe");
        let bp = ByteModeConfig {
            codec: InputCodec::BytePatch,
            ..Default::default()
        };
        assert!(!bp.is_default());
        assert!(bp.validate(128).is_err());
        assert!(bp.validate(261).is_ok());
        assert_eq!(
            InputCodec::from_str("byte-patch").unwrap(),
            InputCodec::BytePatch
        );
        assert!(InputCodec::from_str("nope").is_err());
        // Denoising without byte-patch is rejected.
        let mut bad = ByteModeConfig::default();
        bad.denoise.mode = super::super::denoise::DenoiseMode::PatchSpan;
        assert!(bad.validate(261).is_err());
    }
}
