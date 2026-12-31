//! Denoising objectives for the opt-in byte-patch text path.
//!
//! Everything here is off by default (`DenoiseMode::Off`) and only reachable with
//! `InputCodec::BytePatch`. Corruption is *UTF-8 safe*: masks, placeholder drops,
//! swaps and substitutions act on whole codepoint segments (see [`segment_tokens`]),
//! so a continuation byte is never left orphaned by the corruption itself. A window
//! that was cut mid-codepoint by the dataset stream keeps its orphan head untouched.
//!
//! Denoising v1 is sequence-length preserving: substitutions, adjacent codepoint
//! swaps, and `MASK_ID` placeholder drops. True length-changing drops are deferred.
//! Objectives (all operate on a contiguous LM window `inputs`/`targets` with
//! `targets[i] == inputs[i + 1]`):
//!
//! * `patch-span`  – mask whole patches; supervise reconstruction of masked bytes.
//! * `block-byte`  – inside every patch, mask a random subset of codepoints.
//! * `noisy-byte`  – same-length substitutions / swaps, and whole-codepoint
//!   `MASK_ID` placeholder drops; sequence length and positional clean next-byte
//!   targets are preserved.
//! * `latent-patch`– add noise / dropout to the embeddings of each patch (shared
//!   across the patch), leaving tokens and clean next-byte targets unchanged.
//!
//! Masked objectives are *left-context* reconstruction: the backbone is causal, so a
//! masked byte is predicted from its (possibly masked) prefix, not bidirectionally.

use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::str::FromStr;
use thiserror::Error;

use super::autodiff::IGNORE_INDEX;
use super::byte_patch::{
    patch_spans, segment_tokens, snap_mask_to_segments, ByteCodec, ByteModeConfig,
    PatchBoundaryPolicy, PatchStates, Segmentation, BYTE_PATCH_VOCAB_SIZE, MASK_ID,
};

#[derive(Debug, Error, PartialEq)]
pub enum DenoiseError {
    #[error(
        "denoising needs a non-empty window with equal input/target lengths (got {inputs} inputs, {targets} targets)"
    )]
    BadWindow { inputs: usize, targets: usize },
    #[error(
        "denoising requires a contiguous LM window (targets[i] == inputs[i + 1]); this stream yields other targets"
    )]
    NonContiguousWindow,
    #[error("token id {0} is outside the byte-patch vocabulary")]
    TokenOutOfRange(u32),
    #[error("window of {0} tokens has no maskable codepoint (all protected)")]
    NothingMaskable(usize),
}

// ---------------------------------------------------------------------------
// Deterministic RNG (no extra dependency; reproducible across resume)
// ---------------------------------------------------------------------------

/// SplitMix64: tiny, fast, and fully deterministic.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Stream keyed by run seed, dataset cursor, optimizer step and sequence slot so a
    /// resumed run re-derives exactly the corruption it would have produced.
    pub fn from_parts(seed: u64, cursor: u64, step: u64, index: u64) -> Self {
        let mut rng = Self::new(seed);
        for part in [cursor, step, index] {
            rng.state ^= part.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let _ = rng.next_u64();
        }
        rng
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `0..n` (`n > 0`; returns 0 for `n == 0`).
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }

    pub fn chance(&mut self, p: f32) -> bool {
        p > 0.0 && self.next_f32() < p
    }

    /// Standard normal via Box–Muller.
    pub fn gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DenoiseMode {
    #[default]
    Off,
    PatchSpan,
    BlockByte,
    NoisyByte,
    LatentPatch,
}

impl DenoiseMode {
    pub const CLI_VALUES: &'static [&'static str] = &[
        "off",
        "patch-span",
        "block-byte",
        "noisy-byte",
        "latent-patch",
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::PatchSpan => "patch-span",
            Self::BlockByte => "block-byte",
            Self::NoisyByte => "noisy-byte",
            Self::LatentPatch => "latent-patch",
        }
    }
}

impl std::fmt::Display for DenoiseMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DenoiseMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "patch-span" | "span" | "patch_span" => Ok(Self::PatchSpan),
            "block-byte" | "block" | "block_byte" => Ok(Self::BlockByte),
            "noisy-byte" | "noisy" | "noisy_byte" => Ok(Self::NoisyByte),
            "latent-patch" | "latent" | "latent_patch" => Ok(Self::LatentPatch),
            other => Err(format!(
                "Unsupported denoise mode '{other}'; expected one of: {}",
                Self::CLI_VALUES.join(", ")
            )),
        }
    }
}

/// Denoising settings (all inert while `mode == Off`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DenoiseConfig {
    pub mode: DenoiseMode,
    /// patch-span: probability a patch is masked. block-byte: expected fraction of
    /// codepoints masked inside every patch.
    pub mask_ratio: f32,
    /// noisy-byte: per-codepoint probabilities (applied typo → swap → MASK drop).
    /// `drop_prob` replaces a whole codepoint with `MASK_ID` placeholders at the same
    /// positions; it does not shorten or re-align the sequence.
    pub swap_prob: f32,
    pub drop_prob: f32,
    pub typo_prob: f32,
    /// latent-patch: Gaussian sigma and whole-patch dropout probability.
    pub latent_sigma: f32,
    pub latent_dropout: f32,
    /// Masked modes: supervise only masked positions (`true`) or keep clean
    /// next-byte supervision on unmasked positions as well.
    pub masked_loss_only: bool,
    pub seed: u64,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            mode: DenoiseMode::Off,
            mask_ratio: 0.15,
            swap_prob: 0.05,
            drop_prob: 0.05,
            typo_prob: 0.05,
            latent_sigma: 0.1,
            latent_dropout: 0.0,
            masked_loss_only: true,
            seed: 1337,
        }
    }
}

impl DenoiseConfig {
    pub fn is_active(&self) -> bool {
        self.mode != DenoiseMode::Off
    }

    pub fn validate(&self) -> Result<(), String> {
        let prob = |name: &str, v: f32| -> Result<(), String> {
            if v.is_finite() && (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(format!(
                    "{name} must be a finite probability in [0, 1], got {v}"
                ))
            }
        };
        prob("--denoise-mask-ratio", self.mask_ratio)?;
        prob("--denoise-swap-prob", self.swap_prob)?;
        prob("--denoise-drop-prob", self.drop_prob)?;
        prob("--denoise-typo-prob", self.typo_prob)?;
        prob("--denoise-latent-dropout", self.latent_dropout)?;
        if !self.latent_sigma.is_finite() || self.latent_sigma < 0.0 {
            return Err(format!(
                "--denoise-latent-sigma must be finite and non-negative, got {}",
                self.latent_sigma
            ));
        }
        match self.mode {
            DenoiseMode::PatchSpan | DenoiseMode::BlockByte if self.mask_ratio <= 0.0 => {
                Err(format!(
                    "--denoise {} needs --denoise-mask-ratio > 0",
                    self.mode
                ))
            }
            DenoiseMode::NoisyByte
                if self.swap_prob + self.drop_prob + self.typo_prob <= 0.0 =>
            {
                Err("--denoise noisy-byte needs at least one of swap/drop/typo probability > 0"
                    .into())
            }
            DenoiseMode::LatentPatch if self.latent_sigma <= 0.0 && self.latent_dropout <= 0.0 => {
                Err("--denoise latent-patch needs --denoise-latent-sigma or --denoise-latent-dropout > 0"
                    .into())
            }
            _ => Ok(()),
        }
    }
}

// ---------------------------------------------------------------------------
// Sequence-level corruption
// ---------------------------------------------------------------------------

/// One corrupted LM window ready for the loss.
#[derive(Debug, Clone, PartialEq)]
pub struct DenoisedSequence {
    pub inputs: Vec<u32>,
    /// Targets with `IGNORE_INDEX` where there is no supervision.
    pub targets: Vec<i64>,
    /// Positions whose input differs from the clean input.
    pub corrupted: Vec<bool>,
    /// Patch spans over the (pre-corruption) window.
    pub patch_spans: Vec<Range<usize>>,
}

/// Per-sequence embedding perturbation: `emb * scale + add` (both `[len, d_model]`).
#[derive(Debug, Clone, PartialEq)]
pub struct LatentPerturbation {
    pub scale: Vec<f32>,
    pub add: Vec<f32>,
}

struct Window {
    n: usize,
    /// `clean[i]` for `i in 0..=n` (inputs plus the final target).
    clean: Vec<u32>,
    seg: Segmentation,
    /// Segment protected from corruption (orphan head or special token).
    protected: Vec<bool>,
}

fn build_window(inputs: &[u32], targets: &[u32]) -> Result<Window, DenoiseError> {
    if inputs.is_empty() || inputs.len() != targets.len() {
        return Err(DenoiseError::BadWindow {
            inputs: inputs.len(),
            targets: targets.len(),
        });
    }
    if let Some(&bad) = inputs
        .iter()
        .chain(targets)
        .find(|&&t| t >= BYTE_PATCH_VOCAB_SIZE as u32)
    {
        return Err(DenoiseError::TokenOutOfRange(bad));
    }
    let n = inputs.len();
    if targets[..n - 1] != inputs[1..] {
        return Err(DenoiseError::NonContiguousWindow);
    }
    let mut clean = inputs.to_vec();
    clean.push(targets[n - 1]);
    let seg = segment_tokens(inputs);
    let protected = seg
        .segments
        .iter()
        .enumerate()
        .map(|(i, r)| (i == 0 && seg.orphan_head) || ByteCodec::is_special(inputs[r.start]))
        .collect();
    Ok(Window {
        n,
        clean,
        seg,
        protected,
    })
}

fn apply_mask(cfg: &DenoiseConfig, w: &Window, inputs: &[u32], mask: &[bool]) -> DenoisedSequence {
    let mut x = Vec::with_capacity(w.n);
    let mut t = Vec::with_capacity(w.n);
    for i in 0..w.n {
        if mask[i] {
            x.push(MASK_ID);
            t.push(i64::from(w.clean[i]));
        } else {
            x.push(inputs[i]);
            t.push(if cfg.masked_loss_only {
                IGNORE_INDEX
            } else {
                i64::from(w.clean[i + 1])
            });
        }
    }
    DenoisedSequence {
        inputs: x,
        targets: t,
        corrupted: mask.to_vec(),
        patch_spans: Vec::new(),
    }
}

/// Re-applies protection after snapping and guarantees at least one masked codepoint.
fn finalize_mask(
    mask: &mut [bool],
    w: &Window,
    spans: &[Range<usize>],
    rng: &mut SplitMix64,
) -> Result<(), DenoiseError> {
    let settle = |mask: &mut [bool]| {
        snap_mask_to_segments(mask, &w.seg.segments);
        for (seg, &prot) in w.seg.segments.iter().zip(&w.protected) {
            if prot {
                mask[seg.clone()].fill(false);
            }
        }
    };
    settle(mask);
    if mask.iter().any(|&m| m) {
        return Ok(());
    }
    if !spans.is_empty() {
        let span = spans[rng.below(spans.len())].clone();
        mask[span].fill(true);
        settle(mask);
        if mask.iter().any(|&m| m) {
            return Ok(());
        }
    }
    let free: Vec<&Range<usize>> = w
        .seg
        .segments
        .iter()
        .zip(&w.protected)
        .filter(|(_, p)| !**p)
        .map(|(s, _)| s)
        .collect();
    if free.is_empty() {
        return Err(DenoiseError::NothingMaskable(w.n));
    }
    let pick = free[rng.below(free.len())].clone();
    mask[pick].fill(true);
    Ok(())
}

fn block_byte_mask(
    cfg: &DenoiseConfig,
    w: &Window,
    spans: &[Range<usize>],
    rng: &mut SplitMix64,
) -> Vec<bool> {
    let mut mask = vec![false; w.n];
    for span in spans {
        let mut free: Vec<&Range<usize>> = w
            .seg
            .segments
            .iter()
            .zip(&w.protected)
            .filter(|(s, p)| !**p && span.contains(&s.start))
            .map(|(s, _)| s)
            .collect();
        let expected = cfg.mask_ratio * free.len() as f32;
        let mut k = expected.floor() as usize;
        if rng.chance(expected - expected.floor()) {
            k += 1;
        }
        k = k.min(free.len());
        // Partial Fisher–Yates: choose k distinct codepoints in this block.
        for i in 0..k {
            let j = i + rng.below(free.len() - i);
            free.swap(i, j);
            mask[free[i].clone()].fill(true);
        }
    }
    mask
}

fn random_same_len_codepoint(
    len: usize,
    original: &[u8],
    rng: &mut SplitMix64,
) -> Option<Vec<u32>> {
    let (lo, hi) = match len {
        1 => (0x20u32, 0x7E),
        2 => (0x80, 0x7FF),
        3 => (0x800, 0xFFFF),
        4 => (0x1_0000, 0x10_FFFF),
        _ => return None,
    };
    for _ in 0..8 {
        let cp = lo + rng.below((hi - lo + 1) as usize) as u32;
        let Some(ch) = char::from_u32(cp) else {
            continue; // surrogate range
        };
        let mut buf = [0u8; 4];
        let enc = ch.encode_utf8(&mut buf).as_bytes();
        if enc != original {
            return Some(enc.iter().map(|&b| u32::from(b)).collect());
        }
    }
    None
}

fn segment_is_valid_utf8(tokens: &[u32]) -> bool {
    tokens.iter().all(|&t| t < 256)
        && std::str::from_utf8(&tokens.iter().map(|&t| t as u8).collect::<Vec<_>>()).is_ok()
}

fn noisy_sequence(
    cfg: &DenoiseConfig,
    w: &Window,
    inputs: &[u32],
    rng: &mut SplitMix64,
) -> DenoisedSequence {
    let n = w.n;
    let mut x = inputs.to_vec();
    // Position-aligned clean next-byte targets.
    let t0: Vec<i64> = (0..n).map(|i| i64::from(w.clean[i + 1])).collect();

    // 1. typo: same-length valid codepoint replacement.
    for (seg, &prot) in w.seg.segments.iter().zip(&w.protected) {
        if prot || !rng.chance(cfg.typo_prob) || !segment_is_valid_utf8(&x[seg.clone()]) {
            continue;
        }
        let original: Vec<u8> = x[seg.clone()].iter().map(|&t| t as u8).collect();
        if let Some(rep) = random_same_len_codepoint(seg.len(), &original, rng) {
            x[seg.clone()].copy_from_slice(&rep);
        }
    }

    // 2. swap adjacent codepoints (whole segments, so lengths are preserved).
    let segs = &w.seg.segments;
    let mut si = 0;
    while si + 1 < segs.len() {
        let (a, b) = (segs[si].clone(), segs[si + 1].clone());
        let ok = !w.protected[si]
            && !w.protected[si + 1]
            && segment_is_valid_utf8(&x[a.clone()])
            && segment_is_valid_utf8(&x[b.clone()]);
        if ok && rng.chance(cfg.swap_prob) {
            let mut merged = x[b.clone()].to_vec();
            merged.extend_from_slice(&x[a.clone()]);
            x[a.start..b.end].copy_from_slice(&merged);
            si += 2;
        } else {
            si += 1;
        }
    }

    // 3. MASK-placeholder drop: replace whole codepoints with MASK_ID at their
    //    original positions. Length and positional clean next-byte targets stay intact;
    //    true length-changing deletions are deliberately out of scope for v1.
    let cur = segment_tokens(&x);
    let mut masked_any = false;
    let mut placeholder_count = 0usize;
    for (i, seg) in cur.segments.iter().enumerate() {
        let protected = (i == 0 && cur.orphan_head) || ByteCodec::is_special(x[seg.start]);
        if !protected && segment_is_valid_utf8(&x[seg.clone()]) && rng.chance(cfg.drop_prob) {
            x[seg.clone()].fill(MASK_ID);
            masked_any = true;
            placeholder_count += seg.len();
        }
    }
    if masked_any && placeholder_count == n {
        // Keep at least one byte token as input; targets stay clean.
        let first = cur
            .segments
            .iter()
            .find(|seg| {
                !ByteCodec::is_special(inputs[seg.start])
                    && inputs[seg.start..seg.end].iter().all(|&t| t < 256)
            })
            .cloned();
        if let Some(seg) = first {
            x[seg.clone()].copy_from_slice(&inputs[seg]);
        }
    }
    let corrupted = x.iter().zip(inputs).map(|(a, b)| a != b).collect();
    DenoisedSequence {
        inputs: x,
        targets: t0,
        corrupted,
        patch_spans: Vec::new(),
    }
}

/// Applies the configured token-level objective to one LM window.
///
/// `Off` and `LatentPatch` leave tokens and clean next-byte targets untouched (latent
/// noise acts on embeddings; see [`latent_perturbation`]).
pub fn denoise_sequence(
    cfg: &DenoiseConfig,
    patcher: &dyn PatchBoundaryPolicy,
    inputs: &[u32],
    targets: &[u32],
    rng: &mut SplitMix64,
) -> Result<DenoisedSequence, DenoiseError> {
    let w = build_window(inputs, targets)?;
    let spans = patch_spans(&patcher.boundaries(inputs, None), w.n);
    let mut out = match cfg.mode {
        DenoiseMode::Off | DenoiseMode::LatentPatch => DenoisedSequence {
            inputs: inputs.to_vec(),
            targets: targets.iter().map(|&t| i64::from(t)).collect(),
            corrupted: vec![false; w.n],
            patch_spans: Vec::new(),
        },
        DenoiseMode::PatchSpan => {
            let mut mask = vec![false; w.n];
            for span in &spans {
                if rng.chance(cfg.mask_ratio) {
                    mask[span.clone()].fill(true);
                }
            }
            finalize_mask(&mut mask, &w, &spans, rng)?;
            apply_mask(cfg, &w, inputs, &mask)
        }
        DenoiseMode::BlockByte => {
            let mut mask = block_byte_mask(cfg, &w, &spans, rng);
            finalize_mask(&mut mask, &w, &spans, rng)?;
            apply_mask(cfg, &w, inputs, &mask)
        }
        DenoiseMode::NoisyByte => noisy_sequence(cfg, &w, inputs, rng),
    };
    out.patch_spans = spans;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Latent / patch-embedding denoising
// ---------------------------------------------------------------------------

/// Builds `emb * scale + add` for one window: Gaussian noise drawn once per patch and
/// shared by all of its bytes, plus optional whole-patch dropout (`scale == 0`).
pub fn latent_perturbation(
    cfg: &DenoiseConfig,
    spans: &[Range<usize>],
    len: usize,
    d_model: usize,
    rng: &mut SplitMix64,
) -> LatentPerturbation {
    let mut scale = vec![1.0f32; len * d_model];
    let mut add = vec![0.0f32; len * d_model];
    for span in spans {
        let dropped = rng.chance(cfg.latent_dropout);
        let noise: Vec<f32> = (0..d_model)
            .map(|_| {
                if cfg.latent_sigma > 0.0 {
                    cfg.latent_sigma * rng.gaussian()
                } else {
                    0.0
                }
            })
            .collect();
        for row in span.clone().filter(|&r| r < len) {
            let base = row * d_model;
            if dropped {
                scale[base..base + d_model].fill(0.0);
            }
            add[base..base + d_model].copy_from_slice(&noise);
        }
    }
    LatentPerturbation { scale, add }
}

/// Same objective applied to pooled [`PatchStates`] (reference pipeline / decoders).
pub fn denoise_patch_states(cfg: &DenoiseConfig, states: &mut PatchStates, rng: &mut SplitMix64) {
    for i in 0..states.spans.len() {
        let dropped = rng.chance(cfg.latent_dropout);
        let row = states.row_mut(i);
        for v in row.iter_mut() {
            if dropped {
                *v = 0.0;
            } else if cfg.latent_sigma > 0.0 {
                *v += cfg.latent_sigma * rng.gaussian();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Trainer glue
// ---------------------------------------------------------------------------

/// One prepared sequence for the training loop.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSequence {
    pub inputs: Vec<u32>,
    pub targets: Vec<i64>,
    pub latent: Option<LatentPerturbation>,
}

/// Active denoising plan bound to a validated [`ByteModeConfig`].
pub struct ByteBatchPlan {
    cfg: ByteModeConfig,
    patcher: Box<dyn PatchBoundaryPolicy>,
}

impl ByteBatchPlan {
    /// Validates `cfg` against the model vocabulary. Returns `None` when no denoising
    /// objective is active (the legacy training path then runs unchanged).
    pub fn new(cfg: &ByteModeConfig, model_vocab_size: usize) -> Result<Option<Self>, String> {
        cfg.validate(model_vocab_size)?;
        cfg.validate_active_layout()?;
        if !cfg.denoise.is_active() {
            return Ok(None);
        }
        let patcher = cfg.patcher.build().map_err(|e| e.to_string())?;
        Ok(Some(Self {
            cfg: cfg.clone(),
            patcher,
        }))
    }

    pub fn mode(&self) -> DenoiseMode {
        self.cfg.denoise.mode
    }

    /// Native Metal/CUDA stages keep embeddings device-resident and cannot be perturbed.
    pub fn supports_native_backend(&self) -> bool {
        self.mode() != DenoiseMode::LatentPatch
    }

    pub fn prepare_sequence(
        &self,
        cursor: u64,
        step: u64,
        seq_index: u64,
        inputs: &[u32],
        targets: &[u32],
        d_model: usize,
    ) -> Result<PreparedSequence, String> {
        let mut rng = SplitMix64::from_parts(self.cfg.denoise.seed, cursor, step, seq_index);
        let out = denoise_sequence(
            &self.cfg.denoise,
            self.patcher.as_ref(),
            inputs,
            targets,
            &mut rng,
        )
        .map_err(|e| e.to_string())?;
        let latent = (self.mode() == DenoiseMode::LatentPatch).then(|| {
            latent_perturbation(
                &self.cfg.denoise,
                &out.patch_spans,
                out.inputs.len(),
                d_model,
                &mut rng,
            )
        });
        Ok(PreparedSequence {
            inputs: out.inputs,
            targets: out.targets,
            latent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::byte_patch::PAD_ID;
    use crate::training::byte_patch::{
        BytePatchPipeline, FixedStridePatcher, PatcherConfig, ReferencePackDecoder,
        ReferencePackEncoder,
    };
    use crate::training::tokenizer::Tokenizer;

    const SAMPLES: &[&str] = &[
        "Zigma trains on raw bytes without a tokenizer.",
        "café déjà vu — naïve résumé, ünïcödé 日本語のテキスト 🦀🚀",
        "ascii only line with several words to patch and mask around",
        "😀😃😄😁😆😅🤣😂🙂🙃😉😊",
    ];

    fn window(text: &str) -> (Vec<u32>, Vec<u32>) {
        let ids = ByteCodec.encode(text);
        (ids[..ids.len() - 1].to_vec(), ids[1..].to_vec())
    }

    fn cfg(mode: DenoiseMode) -> DenoiseConfig {
        DenoiseConfig {
            mode,
            mask_ratio: 0.4,
            swap_prob: 0.3,
            drop_prob: 0.2,
            typo_prob: 0.3,
            ..Default::default()
        }
    }

    fn patcher(stride: usize) -> FixedStridePatcher {
        FixedStridePatcher::new(stride, true).unwrap()
    }

    fn assert_segment_uniform(mask: &[bool], inputs: &[u32]) {
        let seg = segment_tokens(inputs);
        for (i, r) in seg.segments.iter().enumerate() {
            if i == 0 && seg.orphan_head {
                assert!(
                    mask[r.clone()].iter().all(|&m| !m),
                    "orphan head was masked"
                );
                continue;
            }
            let first = mask[r.start];
            assert!(
                mask[r.clone()].iter().all(|&m| m == first),
                "segment {r:?} partially masked"
            );
        }
    }

    #[test]
    fn rng_is_deterministic_and_keyed() {
        let mut a = SplitMix64::from_parts(1, 2, 3, 4);
        let mut b = SplitMix64::from_parts(1, 2, 3, 4);
        let mut c = SplitMix64::from_parts(1, 2, 3, 5);
        let sa: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        assert_eq!(sa, (0..8).map(|_| b.next_u64()).collect::<Vec<_>>());
        assert_ne!(sa, (0..8).map(|_| c.next_u64()).collect::<Vec<_>>());
        let f = SplitMix64::new(9).next_f32();
        assert!((0.0..1.0).contains(&f));
    }

    #[test]
    fn patch_span_masks_whole_codepoints_and_supervises_reconstruction() {
        for (si, text) in SAMPLES.iter().enumerate() {
            let (x, t) = window(text);
            for seed in 0..40u64 {
                let mut rng = SplitMix64::from_parts(7, seed, si as u64, 0);
                let out =
                    denoise_sequence(&cfg(DenoiseMode::PatchSpan), &patcher(4), &x, &t, &mut rng)
                        .unwrap();
                assert!(out.corrupted.iter().any(|&m| m), "nothing masked");
                assert_segment_uniform(&out.corrupted, &x);
                let mut clean = x.clone();
                clean.push(*t.last().unwrap());
                for i in 0..x.len() {
                    if out.corrupted[i] {
                        assert_eq!(out.inputs[i], MASK_ID);
                        assert_eq!(out.targets[i], i64::from(clean[i]));
                    } else {
                        assert_eq!(out.inputs[i], x[i]);
                        assert_eq!(out.targets[i], IGNORE_INDEX);
                    }
                }
            }
        }
    }

    #[test]
    fn masked_loss_only_false_keeps_next_byte_supervision() {
        let (x, t) = window(SAMPLES[0]);
        let mut c = cfg(DenoiseMode::PatchSpan);
        c.masked_loss_only = false;
        let mut rng = SplitMix64::new(3);
        let out = denoise_sequence(&c, &patcher(4), &x, &t, &mut rng).unwrap();
        for i in 0..x.len() {
            if !out.corrupted[i] {
                assert_eq!(out.targets[i], i64::from(t[i]));
            }
        }
    }

    #[test]
    fn block_byte_masks_subset_inside_blocks() {
        let text = "abcdefgh".repeat(16);
        let (x, t) = window(&text);
        let mut c = cfg(DenoiseMode::BlockByte);
        c.mask_ratio = 0.5;
        let mut rng = SplitMix64::new(11);
        let out = denoise_sequence(&c, &patcher(8), &x, &t, &mut rng).unwrap();
        for span in &out.patch_spans {
            if span.len() == 8 {
                let masked = out.corrupted[span.clone()].iter().filter(|&&m| m).count();
                assert_eq!(masked, 4, "block {span:?} should mask exactly half");
            }
        }
        // Utf-8 invariants on multi-byte text.
        for (si, text) in SAMPLES.iter().enumerate() {
            let (x, t) = window(text);
            for seed in 0..40u64 {
                let mut rng = SplitMix64::from_parts(5, seed, si as u64, 1);
                let out =
                    denoise_sequence(&cfg(DenoiseMode::BlockByte), &patcher(4), &x, &t, &mut rng)
                        .unwrap();
                assert!(out.corrupted.iter().any(|&m| m));
                assert_segment_uniform(&out.corrupted, &x);
            }
        }
    }

    #[test]
    fn orphan_head_from_mid_codepoint_window_is_protected() {
        let ids = ByteCodec.encode("日本語日本語日本語");
        let cut = &ids[1..]; // starts on a continuation byte
        let (x, t) = (cut[..cut.len() - 1].to_vec(), cut[1..].to_vec());
        assert!(segment_tokens(&x).orphan_head);
        for mode in [
            DenoiseMode::PatchSpan,
            DenoiseMode::BlockByte,
            DenoiseMode::NoisyByte,
        ] {
            for seed in 0..50u64 {
                let mut rng = SplitMix64::new(seed);
                let out = denoise_sequence(&cfg(mode), &patcher(4), &x, &t, &mut rng).unwrap();
                assert_eq!(out.inputs[0], x[0], "{mode}: orphan head altered");
            }
        }
    }

    #[test]
    fn noisy_byte_keeps_inputs_valid_utf8_and_targets_clean() {
        for (si, text) in SAMPLES.iter().enumerate() {
            let (x, t) = window(text);
            let mut changed_any = false;
            for seed in 0..60u64 {
                let mut rng = SplitMix64::from_parts(9, seed, si as u64, 2);
                let out =
                    denoise_sequence(&cfg(DenoiseMode::NoisyByte), &patcher(4), &x, &t, &mut rng)
                        .unwrap();
                assert_eq!(out.inputs.len(), x.len(), "noisy-byte must preserve length");
                assert_eq!(out.targets.len(), x.len());
                changed_any |= out.inputs != x;
                assert!(
                    !out.inputs.contains(&PAD_ID),
                    "no true length-changing drops"
                );
                // MASK placeholders are skipped by byte decoding; the surviving
                // original codepoints plus substitutions/swaps remain valid UTF-8.
                // The window cuts the last byte of the text, so a truncated trailing
                // codepoint (and only that) is allowed.
                let payload: Vec<u8> = out
                    .inputs
                    .iter()
                    .filter(|&&t| t < crate::training::byte_patch::BYTE_ALPHABET)
                    .map(|&t| t as u8)
                    .collect();
                if let Err(err) = std::str::from_utf8(&payload) {
                    assert!(
                        err.error_len().is_none(),
                        "noisy input is not UTF-8-safe: {text:?} seed={seed} payload={payload:?}"
                    );
                }
                // Positional clean next-byte targets never move.
                assert_eq!(
                    out.targets,
                    t.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
                );
            }
            assert!(changed_any, "noisy-byte never changed {text:?}");
        }
    }

    #[test]
    fn noisy_drop_uses_mask_placeholder_not_deletion() {
        let (x, t) = window("café déjà vu 日本語 🦀 end");
        let c = DenoiseConfig {
            mode: DenoiseMode::NoisyByte,
            typo_prob: 0.0,
            swap_prob: 0.0,
            drop_prob: 1.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(17);
        let out = denoise_sequence(&c, &patcher(4), &x, &t, &mut rng).unwrap();
        assert_eq!(out.inputs.len(), x.len());
        assert!(!out.inputs.contains(&PAD_ID));
        assert_eq!(
            out.targets,
            t.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
        );
        assert!(out.corrupted.iter().any(|&b| b));
        // Dropped codepoints are fully MASK-placed (never a partial continuation).
        assert_segment_uniform(&out.corrupted, &x);
        for (i, &tok) in out.inputs.iter().enumerate() {
            if out.corrupted[i] {
                assert_eq!(tok, MASK_ID);
            }
        }
        assert!(ByteCodec.decode_strict(&out.inputs).is_ok());
    }

    #[test]
    fn noisy_typo_only_preserves_positions_and_lengths() {
        let (x, t) = window("café déjà vu ünïcödé 日本語 — end.");
        let c = DenoiseConfig {
            mode: DenoiseMode::NoisyByte,
            typo_prob: 1.0,
            swap_prob: 0.0,
            drop_prob: 0.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(21);
        let out = denoise_sequence(&c, &patcher(4), &x, &t, &mut rng).unwrap();
        assert_eq!(out.inputs.len(), x.len());
        assert!(!out.inputs.contains(&PAD_ID));
        assert!(out.corrupted.iter().any(|&b| b));
        for (p, tgt) in out.targets.iter().enumerate() {
            assert_eq!(
                *tgt,
                i64::from(t[p]),
                "typo mode must keep positional clean targets"
            );
        }
        // Segment lengths survive typos, so the result is still valid UTF-8.
        assert!(ByteCodec.decode_strict(&out.inputs).is_ok());
    }

    #[test]
    fn determinism_off_and_latent_are_identity_on_tokens() {
        let (x, t) = window(SAMPLES[1]);
        let c = cfg(DenoiseMode::PatchSpan);
        let a = denoise_sequence(&c, &patcher(4), &x, &t, &mut SplitMix64::new(5)).unwrap();
        let b = denoise_sequence(&c, &patcher(4), &x, &t, &mut SplitMix64::new(5)).unwrap();
        let d = denoise_sequence(&c, &patcher(4), &x, &t, &mut SplitMix64::new(6)).unwrap();
        assert_eq!(a, b);
        assert_ne!(a.inputs, d.inputs);
        for mode in [DenoiseMode::Off, DenoiseMode::LatentPatch] {
            let out =
                denoise_sequence(&cfg(mode), &patcher(4), &x, &t, &mut SplitMix64::new(1)).unwrap();
            assert_eq!(out.inputs, x);
            assert_eq!(
                out.targets,
                t.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn rejects_bad_windows() {
        let c = cfg(DenoiseMode::PatchSpan);
        let p = patcher(4);
        let mut rng = SplitMix64::new(1);
        assert!(matches!(
            denoise_sequence(&c, &p, &[], &[], &mut rng),
            Err(DenoiseError::BadWindow { .. })
        ));
        assert_eq!(
            denoise_sequence(&c, &p, &[1, 2, 3], &[9, 9, 9], &mut rng),
            Err(DenoiseError::NonContiguousWindow)
        );
        assert_eq!(
            denoise_sequence(&c, &p, &[1, 999], &[999, 1], &mut rng),
            Err(DenoiseError::TokenOutOfRange(999))
        );
        // All-protected window (single orphan continuation byte).
        assert!(matches!(
            denoise_sequence(&c, &p, &[0x80], &[0x41], &mut rng),
            Err(DenoiseError::NothingMaskable(1))
        ));
    }

    #[test]
    fn latent_perturbation_is_shared_per_patch_and_dropout_zeroes_patches() {
        let spans = vec![0..3, 3..5];
        let c = DenoiseConfig {
            mode: DenoiseMode::LatentPatch,
            latent_sigma: 0.5,
            latent_dropout: 0.0,
            ..Default::default()
        };
        let lp = latent_perturbation(&c, &spans, 5, 4, &mut SplitMix64::new(2));
        assert_eq!(lp.scale.len(), 20);
        assert!(lp.scale.iter().all(|&s| s == 1.0));
        assert_eq!(lp.add[0..4], lp.add[4..8]);
        assert_eq!(lp.add[0..4], lp.add[8..12]);
        assert_ne!(lp.add[0..4], lp.add[12..16]);
        let drop_all = DenoiseConfig {
            latent_dropout: 1.0,
            latent_sigma: 0.0,
            ..c
        };
        let lp = latent_perturbation(&drop_all, &spans, 5, 4, &mut SplitMix64::new(2));
        assert!(lp.scale.iter().all(|&s| s == 0.0));
        assert!(lp.add.iter().all(|&a| a == 0.0));
    }

    #[test]
    fn latent_noise_on_pooled_states_is_decodable_for_small_sigma() {
        let pc = PatcherConfig::default();
        let p = pc.build().unwrap();
        let enc = ReferencePackEncoder {
            capacity: pc.max_patch_len(),
        };
        let dec = ReferencePackDecoder {
            capacity: pc.max_patch_len(),
        };
        let pipe = BytePatchPipeline {
            patcher: p.as_ref(),
            encoder: &enc,
            decoder: &dec,
        };
        let ids = ByteCodec.encode(SAMPLES[1]);
        let mut states = pipe.encode(&ids, None).unwrap();
        let c = DenoiseConfig {
            mode: DenoiseMode::LatentPatch,
            latent_sigma: 0.05,
            latent_dropout: 0.0,
            ..Default::default()
        };
        denoise_patch_states(&c, &mut states, &mut SplitMix64::new(4));
        assert_eq!(pipe.decode(&states).unwrap(), ids);

        let mut dropped = pipe.encode(&ids, None).unwrap();
        let all = DenoiseConfig {
            latent_dropout: 1.0,
            latent_sigma: 0.0,
            ..c
        };
        denoise_patch_states(&all, &mut dropped, &mut SplitMix64::new(4));
        assert!(pipe.decode(&dropped).unwrap().is_empty());
    }

    #[test]
    fn config_validation_and_plan_construction() {
        assert!(DenoiseConfig::default().validate().is_ok());
        let mut c = cfg(DenoiseMode::PatchSpan);
        c.mask_ratio = 1.5;
        assert!(c.validate().is_err());
        c.mask_ratio = 0.0;
        assert!(c.validate().is_err());
        let mut n = cfg(DenoiseMode::NoisyByte);
        (n.swap_prob, n.drop_prob, n.typo_prob) = (0.0, 0.0, 0.0);
        assert!(n.validate().is_err());
        let mut l = cfg(DenoiseMode::LatentPatch);
        (l.latent_sigma, l.latent_dropout) = (0.0, 0.0);
        assert!(l.validate().is_err());
        assert_eq!(
            DenoiseMode::from_str("span").unwrap(),
            DenoiseMode::PatchSpan
        );
        assert!(DenoiseMode::from_str("x").is_err());

        let mode = ByteModeConfig {
            codec: crate::training::byte_patch::InputCodec::BytePatch,
            layout: Some(crate::training::byte_patch::SequenceLayout::ByteGrid),
            denoise: cfg(DenoiseMode::PatchSpan),
            ..Default::default()
        };
        assert!(ByteBatchPlan::new(&mode, 128).is_err());
        let plan = ByteBatchPlan::new(&mode, 261).unwrap().unwrap();
        assert!(plan.supports_native_backend());
        assert!(ByteBatchPlan::new(&ByteModeConfig::default(), 50257)
            .unwrap()
            .is_none());
        let (x, t) = window(SAMPLES[0]);
        let a = plan.prepare_sequence(10, 2, 0, &x, &t, 8).unwrap();
        let b = plan.prepare_sequence(10, 2, 0, &x, &t, 8).unwrap();
        let c2 = plan.prepare_sequence(11, 2, 0, &x, &t, 8).unwrap();
        assert_eq!(a, b);
        assert_ne!(a.inputs, c2.inputs);
        assert!(a.latent.is_none());

        let latent = ByteModeConfig {
            denoise: cfg(DenoiseMode::LatentPatch),
            ..mode
        };
        let plan = ByteBatchPlan::new(&latent, 261).unwrap().unwrap();
        assert!(!plan.supports_native_backend());
        let p = plan.prepare_sequence(0, 0, 0, &x, &t, 8).unwrap();
        assert_eq!(p.latent.as_ref().map(|l| l.scale.len()), Some(x.len() * 8));
    }
}
