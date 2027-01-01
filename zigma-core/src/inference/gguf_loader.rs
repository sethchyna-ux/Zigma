//! Native GGUF v2/v3 model inspection, quantized inference, and export for Zigma.
//!
//! Supports Llama/Mistral/DeepSeek, Qwen2/Qwen2.5, Qwen3, Phi-3, and Gemma/Gemma2/Gemma3
//! quantized `.gguf` checkpoints on Apple Metal, NVIDIA CUDA, and CPU via Candle's
//! `quantized::gguf_file` runtime, including embedded-vocabulary tokenization fallback.

use crate::inference::model_loader::{LlmTokenSample, SafetensorsLlmOutcome, SafetensorsLlmParams};
use crate::inference::sd_pipeline::select_candle_device;
use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{DType, Device, IndexOp, Tensor};
use candle_transformers::models::{
    quantized_gemma3, quantized_llama, quantized_phi3, quantized_qwen2, quantized_qwen3,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Header-level summary parsed from a `.gguf` file without reading tensor payloads.
#[derive(Debug, Clone)]
pub struct GgufMetadataSummary {
    pub architecture: String,
    pub name: Option<String>,
    pub tensor_count: usize,
    pub metadata_kv_count: usize,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub block_count: Option<u32>,
    pub head_count: Option<u32>,
    pub vocab_size: Option<usize>,
    pub quantization_types: Vec<String>,
    pub has_embedded_tokenizer: bool,
}

/// Returns `true` if `path` has a `.gguf` extension or begins with the 4-byte `GGUF` magic header.
pub fn is_gguf_file<P: AsRef<Path>>(path: P) -> bool {
    let path = path.as_ref();
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return true;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn md_str(md: &HashMap<String, gguf_file::Value>, key: &str) -> Option<String> {
    md.get(key).and_then(|v| v.to_string().ok()).cloned()
}

fn md_u32(md: &HashMap<String, gguf_file::Value>, key: &str) -> Option<u32> {
    let v = md.get(key)?;
    v.to_u32()
        .ok()
        .or_else(|| v.to_u64().ok().and_then(|n| u32::try_from(n).ok()))
        .or_else(|| v.to_i32().ok().and_then(|n| u32::try_from(n).ok()))
}

/// Parses a `.gguf` header and returns architecture, dimensions, and quantization summary.
pub fn inspect_gguf_metadata<P: AsRef<Path>>(path: P) -> Result<GgufMetadataSummary, String> {
    let path = path.as_ref();
    let file = File::open(path)
        .map_err(|e| format!("Failed opening GGUF file {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let content = gguf_file::Content::read(&mut reader)
        .map_err(|e| format!("Failed parsing GGUF header {}: {e}", path.display()))?;

    let arch =
        md_str(&content.metadata, "general.architecture").unwrap_or_else(|| "unknown".to_string());
    let name = md_str(&content.metadata, "general.name");
    let context_length = md_u32(&content.metadata, &format!("{arch}.context_length"));
    let embedding_length = md_u32(&content.metadata, &format!("{arch}.embedding_length"));
    let block_count = md_u32(&content.metadata, &format!("{arch}.block_count"));
    let head_count = md_u32(&content.metadata, &format!("{arch}.attention.head_count"));

    let embedded_tokens = content
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.to_vec().ok());
    let vocab_size = embedded_tokens.map(|v| v.len());

    let mut qtypes = BTreeSet::new();
    for info in content.tensor_infos.values() {
        qtypes.insert(format!("{:?}", info.ggml_dtype));
    }

    Ok(GgufMetadataSummary {
        architecture: arch,
        name,
        tensor_count: content.tensor_infos.len(),
        metadata_kv_count: content.metadata.len(),
        context_length,
        embedding_length,
        block_count,
        head_count,
        vocab_size,
        quantization_types: qtypes.into_iter().collect(),
        has_embedded_tokenizer: vocab_size.is_some_and(|n| n > 0),
    })
}

enum GgufModelBackend {
    Llama(quantized_llama::ModelWeights),
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
    Phi3(quantized_phi3::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
}

impl GgufModelBackend {
    fn forward(&mut self, xs: &Tensor, index_pos: usize) -> candle::Result<Tensor> {
        match self {
            Self::Llama(m) => m.forward(xs, index_pos),
            Self::Qwen2(m) => m.forward(xs, index_pos),
            Self::Qwen3(m) => m.forward(xs, index_pos),
            Self::Phi3(m) => m.forward(xs, index_pos),
            Self::Gemma3(m) => m.forward(xs, index_pos),
        }
    }

    fn supports_kv_reset(&self) -> bool {
        matches!(self, Self::Qwen2(_))
    }

    fn clear_kv_cache(&mut self) {
        if let Self::Qwen2(m) = self {
            m.clear_kv_cache();
        }
    }
}

struct CachedGgufModel {
    model_path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    modified_ns: u128,
    device_label: String,
    arch: String,
    model_name: String,
    max_ctx_len: Option<usize>,
    eos_id: Option<u32>,
    tokenizer: GgufTokenizer,
    model: GgufModelBackend,
    device: Device,
}

static GGUF_MODEL_CACHE: OnceLock<Mutex<Option<CachedGgufModel>>> = OnceLock::new();

/// Drops any cached GGUF LLM weights from RAM/VRAM.
/// Uses `try_lock()` so eviction never stalls the UI bridge thread while generation is active.
pub fn clear_gguf_model_cache() -> bool {
    if let Some(lock) = GGUF_MODEL_CACHE.get() {
        if let Ok(mut guard) = lock.try_lock() {
            return guard.take().is_some();
        }
    }
    false
}

/// Returns true if a GGUF LLM is currently cached in memory.
pub fn is_gguf_model_cached() -> bool {
    GGUF_MODEL_CACHE
        .get()
        .and_then(|lock| lock.try_lock().ok())
        .is_some_and(|guard| guard.is_some())
}

enum GgufTokenizer {
    Hf(Box<tokenizers::Tokenizer>),
    Embedded {
        id_to_piece: Vec<String>,
        piece_to_id: HashMap<String, u32>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    },
}

impl GgufTokenizer {
    fn resolve(
        model_path: &Path,
        explicit_tokenizer: Option<&Path>,
        metadata: &HashMap<String, gguf_file::Value>,
    ) -> Result<Self, String> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = explicit_tokenizer {
            candidates.push(p.to_path_buf());
        }
        if let Some(parent) = model_path.parent() {
            if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
                candidates.push(parent.join(format!("{stem}_tokenizer.json")));
                if stem.to_ascii_lowercase().contains("cora")
                    || stem.to_ascii_lowercase().contains("qwen")
                {
                    candidates.push(parent.join("cora_qwen_tokenizer.json"));
                }
            }
            candidates.push(parent.join("tokenizer.json"));
        }
        for cand in candidates {
            if cand.is_file() {
                if let Ok(tok) = tokenizers::Tokenizer::from_file(&cand) {
                    return Ok(Self::Hf(Box::new(tok)));
                }
            }
        }

        // Fall back to embedded GGUF vocabulary (`tokenizer.ggml.tokens`).
        let raw_tokens = metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.to_vec().ok())
            .ok_or_else(|| {
                "No external tokenizer.json found and GGUF lacks embedded tokenizer.ggml.tokens"
                    .to_string()
            })?;
        let mut id_to_piece = Vec::with_capacity(raw_tokens.len());
        let mut piece_to_id = HashMap::with_capacity(raw_tokens.len());
        for (idx, val) in raw_tokens.iter().enumerate() {
            let piece = val.to_string().map(String::from).unwrap_or_default();
            if !piece.is_empty() {
                piece_to_id.entry(piece.clone()).or_insert(idx as u32);
            }
            id_to_piece.push(piece);
        }
        let bos_id = md_u32(metadata, "tokenizer.ggml.bos_token_id");
        let eos_id = md_u32(metadata, "tokenizer.ggml.eos_token_id");
        Ok(Self::Embedded {
            id_to_piece,
            piece_to_id,
            bos_id,
            eos_id,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::Hf(tok) => tok
                .encode(text, true)
                .map(|enc| enc.get_ids().to_vec())
                .map_err(|e| format!("HF tokenizer encode failed: {e}")),
            Self::Embedded {
                piece_to_id,
                bos_id,
                ..
            } => {
                let mut ids = Vec::new();
                if let Some(bos) = bos_id {
                    ids.push(*bos);
                }
                // Greedy longest-match over SentencePiece (▁) and GPT-2 BPE (Ġ) forms.
                let sp_text = text.replace(' ', "\u{2581}");
                let bytes = sp_text.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    let mut matched = None;
                    let max_end = (i + 32).min(bytes.len());
                    for end in (i + 1..=max_end).rev() {
                        if let Ok(slice) = std::str::from_utf8(&bytes[i..end]) {
                            if let Some(&id) = piece_to_id.get(slice) {
                                matched = Some((id, end));
                                break;
                            }
                            let gpt2 = slice.replace('\u{2581}', "\u{0120}");
                            if let Some(&id) = piece_to_id.get(&gpt2) {
                                matched = Some((id, end));
                                break;
                            }
                        }
                    }
                    if let Some((id, next_i)) = matched {
                        ids.push(id);
                        i = next_i;
                    } else {
                        let byte_tok = format!("<0x{:02X}>", bytes[i]);
                        if let Some(&id) = piece_to_id.get(&byte_tok) {
                            ids.push(id);
                        }
                        i += 1;
                    }
                }
                if ids.is_empty() {
                    ids.push(0);
                }
                Ok(ids)
            }
        }
    }

    fn decode_token(&self, token_id: u32) -> String {
        match self {
            Self::Hf(tok) => tok.decode(&[token_id], false).unwrap_or_default(),
            Self::Embedded { id_to_piece, .. } => id_to_piece
                .get(token_id as usize)
                .map(|p| {
                    p.replace(['\u{2581}', '\u{0120}'], " ")
                        .replace('\u{010A}', "\n")
                })
                .unwrap_or_default(),
        }
    }

    fn eos_token_id(&self, metadata: &HashMap<String, gguf_file::Value>) -> Option<u32> {
        match self {
            Self::Embedded { eos_id, .. } => *eos_id,
            Self::Hf(tok) => md_u32(metadata, "tokenizer.ggml.eos_token_id")
                .or_else(|| tok.token_to_id("<|im_end|>"))
                .or_else(|| tok.token_to_id("<|eot_id|>"))
                .or_else(|| tok.token_to_id("</s>"))
                .or_else(|| tok.token_to_id("<|endoftext|>")),
        }
    }
}

fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut StdRng,
) -> (u32, f32, f32, Vec<(u32, f32)>) {
    if logits.is_empty() {
        return (0, 1.0, 0.0, Vec::new());
    }
    let inv_t = if temperature > 1e-5 {
        1.0 / temperature
    } else {
        1.0
    };
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let scaled = if v.is_finite() {
                ((v - max_v) * inv_t).exp()
            } else {
                0.0
            };
            (i as u32, scaled)
        })
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum;
    }

    let entropy: f32 = probs
        .iter()
        .filter(|(_, p)| *p > 1e-12)
        .map(|(_, p)| -p * p.ln())
        .sum();

    if temperature <= 1e-5 {
        let mut best_id = 0u32;
        let mut best_p = -1.0f32;
        for &(id, p) in &probs {
            if p > best_p {
                best_p = p;
                best_id = id;
            }
        }
        let top5_k = 5.min(probs.len());
        if top5_k < probs.len() {
            probs.select_nth_unstable_by(top5_k - 1, |a, b| b.1.total_cmp(&a.1));
            probs.truncate(top5_k);
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        return (best_id, best_p.max(0.0), entropy, probs);
    }

    let k = if top_k == 0 {
        probs.len()
    } else {
        top_k.min(probs.len())
    };
    let keep = k.max(5).min(probs.len());
    if keep < probs.len() {
        probs.select_nth_unstable_by(keep - 1, |a, b| b.1.total_cmp(&a.1));
        probs.truncate(keep);
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top5: Vec<(u32, f32)> = probs.iter().take(5).copied().collect();

    let mut pool = &probs[..k.min(probs.len())];
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cutoff = pool.len();
        for (idx, (_, p)) in pool.iter().enumerate() {
            cum += *p;
            if cum >= top_p {
                cutoff = idx + 1;
                break;
            }
        }
        pool = &pool[..cutoff.max(1)];
    }

    let pool_sum: f32 = pool.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    let draw: f32 = rng.random::<f32>() * pool_sum;
    let mut acc = 0.0f32;
    for &(id, p) in pool {
        acc += p;
        if acc >= draw {
            return (id, p, entropy, top5);
        }
    }
    let (id, p) = pool[0];
    (id, p, entropy, top5)
}

fn ensure_llama_gguf_defaults(metadata: &mut HashMap<String, gguf_file::Value>, arch: &str) {
    let is_llama_family = !matches!(
        arch,
        "qwen2" | "qwen2.5" | "qwen3" | "phi3" | "gemma" | "gemma2" | "gemma3"
    );
    if !is_llama_family {
        return;
    }
    if !metadata.contains_key("llama.rope.dimension_count") {
        if let (Some(emb), Some(heads)) = (
            md_u32(metadata, "llama.embedding_length"),
            md_u32(metadata, "llama.attention.head_count"),
        ) {
            if heads > 0 && emb >= heads {
                metadata.insert(
                    "llama.rope.dimension_count".to_string(),
                    gguf_file::Value::U32(emb / heads),
                );
            }
        }
    }
    if !metadata.contains_key("llama.attention.head_count_kv") {
        if let Some(heads) = md_u32(metadata, "llama.attention.head_count") {
            metadata.insert(
                "llama.attention.head_count_kv".to_string(),
                gguf_file::Value::U32(heads),
            );
        }
    }
    if !metadata.contains_key("llama.attention.layer_norm_rms_epsilon") {
        metadata.insert(
            "llama.attention.layer_norm_rms_epsilon".to_string(),
            gguf_file::Value::F32(1e-5),
        );
    }
}

/// Runs autoregressive LLM generation directly from a quantized `.gguf` checkpoint.
///
/// Uses chunked prefill (`64` tokens per forward pass) to keep Metal/CUDA scratch
/// memory bounded, and automatically falls back to CPU if Metal reports `Insufficient Memory`.
pub fn run_gguf_llm_generation(
    params: &SafetensorsLlmParams,
) -> Result<SafetensorsLlmOutcome, String> {
    run_gguf_llm_generation_streaming(params, |_| true)
}

/// Runs autoregressive LLM generation directly from a quantized `.gguf` checkpoint,
/// invoking `on_chunk(piece)` live for every decoded token. Returning `false` from
/// `on_chunk` cancels generation immediately.
pub fn run_gguf_llm_generation_streaming<F>(
    params: &SafetensorsLlmParams,
    mut on_chunk: F,
) -> Result<SafetensorsLlmOutcome, String>
where
    F: FnMut(&str) -> bool,
{
    if !params.model_path.is_file() {
        return Err(format!(
            "GGUF model file not found: {}",
            params.model_path.display()
        ));
    }

    let (device, _dtype, device_label) = select_candle_device();
    match run_gguf_llm_generation_on_device(params, device.clone(), device_label, &mut on_chunk) {
        Ok(outcome) => Ok(outcome),
        Err(err) if !device.is_cpu() && is_gpu_oom_error(&err) => {
            eprintln!("[ZIGMA GGUF] GPU OOM ({err}); retrying cleanly on CPU…");
            run_gguf_llm_generation_on_device(
                params,
                Device::Cpu,
                "CPU (Metal OOM fallback)",
                &mut on_chunk,
            )
        }
        Err(err) => Err(err),
    }
}

fn is_gpu_oom_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("insufficient memory")
        || lower.contains("outofmemory")
        || lower.contains("out of memory")
        || lower.contains("kiogpucommandbuffercallbackerroroutofmemory")
}

fn run_gguf_llm_generation_on_device<F>(
    params: &SafetensorsLlmParams,
    device: Device,
    device_label: &str,
    on_chunk: &mut F,
) -> Result<SafetensorsLlmOutcome, String>
where
    F: FnMut(&str) -> bool,
{
    let modified_ns = std::fs::metadata(&params.model_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let cache_mutex = GGUF_MODEL_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache_mutex
        .lock()
        .map_err(|_| "GGUF model cache lock poisoned".to_string())?;

    let needs_reload = guard.as_ref().is_none_or(|c| {
        c.model_path != params.model_path
            || c.tokenizer_path != params.tokenizer_path
            || c.modified_ns != modified_ns
            || c.device_label != device_label
            || !c.model.supports_kv_reset()
    });

    if needs_reload {
        *guard = None;
        // Reclaim other resident diffusion/LLM caches before loading a new GGUF model.
        let _ = crate::inference::sd_pipeline::clear_sd_model_cache();
        let _ = crate::inference::model_loader::clear_qwen2_model_cache();
        let file = File::open(&params.model_path)
            .map_err(|e| format!("Failed opening GGUF {}: {e}", params.model_path.display()))?;
        let mut reader = BufReader::new(file);
        let mut content = gguf_file::Content::read(&mut reader)
            .map_err(|e| format!("Failed reading GGUF header: {e}"))?;

        let arch = md_str(&content.metadata, "general.architecture")
            .unwrap_or_else(|| "llama".to_string())
            .to_ascii_lowercase();
        ensure_llama_gguf_defaults(&mut content.metadata, &arch);
        let max_ctx_len = md_u32(&content.metadata, &format!("{arch}.context_length"))
            .map(|n| n as usize)
            .filter(|&n| n >= 16);
        let model_name = md_str(&content.metadata, "general.name").unwrap_or_else(|| {
            params
                .model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.gguf")
                .to_string()
        });

        let tokenizer = GgufTokenizer::resolve(
            &params.model_path,
            params.tokenizer_path.as_deref(),
            &content.metadata,
        )?;
        let eos_id = tokenizer.eos_token_id(&content.metadata);

        let model = match arch.as_str() {
            "qwen2" | "qwen2.5" => GgufModelBackend::Qwen2(
                quantized_qwen2::ModelWeights::from_gguf(content, &mut reader, &device)
                    .map_err(|e| format!("Failed loading Qwen2 GGUF weights: {e}"))?,
            ),
            "qwen3" => GgufModelBackend::Qwen3(
                quantized_qwen3::ModelWeights::from_gguf(content, &mut reader, &device)
                    .map_err(|e| format!("Failed loading Qwen3 GGUF weights: {e}"))?,
            ),
            "phi3" => GgufModelBackend::Phi3(
                quantized_phi3::ModelWeights::from_gguf(false, content, &mut reader, &device)
                    .map_err(|e| format!("Failed loading Phi-3 GGUF weights: {e}"))?,
            ),
            "gemma3" => GgufModelBackend::Gemma3(
                quantized_gemma3::ModelWeights::from_gguf(content, &mut reader, &device)
                    .map_err(|e| format!("Failed loading Gemma 3 GGUF weights: {e}"))?,
            ),
            "gemma" | "gemma2" => {
                return Err(format!(
                    "GGUF architecture '{arch}' is not supported by Candle's Gemma 3 quantized loader; \
                     use a Gemma 3, Qwen2/2.5/3, Llama, or Phi-3 GGUF checkpoint."
                ));
            }
            _ => GgufModelBackend::Llama(
                quantized_llama::ModelWeights::from_gguf(content, &mut reader, &device).map_err(
                    |e| format!("Failed loading Llama-family ({arch}) GGUF weights: {e}"),
                )?,
            ),
        };

        *guard = Some(CachedGgufModel {
            model_path: params.model_path.clone(),
            tokenizer_path: params.tokenizer_path.clone(),
            modified_ns,
            device_label: device_label.to_string(),
            arch,
            model_name,
            max_ctx_len,
            eos_id,
            tokenizer,
            model,
            device,
        });
    }

    let cached = guard.as_mut().ok_or("GGUF cache missing after load")?;
    cached.model.clear_kv_cache();
    let arch = cached.arch.clone();
    let model_name = cached.model_name.clone();
    let max_ctx_len = cached.max_ctx_len;
    let eos_id = cached.eos_id;
    let device = cached.device.clone();
    let tokenizer = &cached.tokenizer;
    let model = &mut cached.model;

    let full_prompt = if params.prompt.contains("<|im_start|>") {
        match params.system_prompt.as_deref() {
            Some(sys)
                if !sys.trim().is_empty() && !params.prompt.contains("<|im_start|>system") =>
            {
                format!(
                    "<|im_start|>system\n{}<|im_end|>\n{}",
                    sys.trim(),
                    params.prompt
                )
            }
            _ => params.prompt.clone(),
        }
    } else if arch.starts_with("qwen") {
        match params.system_prompt.as_deref() {
            Some(sys) if !sys.trim().is_empty() => format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                sys.trim(),
                params.prompt.trim()
            ),
            _ => format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                params.prompt.trim()
            ),
        }
    } else {
        match params.system_prompt.as_deref() {
            Some(sys) if !sys.trim().is_empty() => {
                format!("{}\n\nUser: {}\nAssistant:", sys.trim(), params.prompt)
            }
            _ => params.prompt.clone(),
        }
    };
    let mut prompt_ids = tokenizer.encode(&full_prompt)?;
    if prompt_ids.is_empty() {
        return Err("GGUF prompt encoded to zero tokens".into());
    }
    if let Some(ctx_limit) = max_ctx_len {
        let max_prompt = ctx_limit
            .saturating_sub(params.max_new_tokens.min(ctx_limit / 2))
            .max(16);
        if prompt_ids.len() > max_prompt {
            let start = prompt_ids.len().saturating_sub(max_prompt);
            prompt_ids = prompt_ids[start..].to_vec();
        }
    }

    // Chunked prefill keeps peak Metal/CUDA attention scratch memory small even on long prompts.
    const PREFILL_CHUNK_SIZE: usize = 64;
    let t_prefill = Instant::now();
    let mut prefill_out_opt: Option<Tensor> = None;
    let mut offset = 0usize;
    while offset < prompt_ids.len() {
        let end = (offset + PREFILL_CHUNK_SIZE).min(prompt_ids.len());
        let chunk = &prompt_ids[offset..end];
        let input = Tensor::new(chunk, &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("GGUF prompt tensor creation failed: {e}"))?;
        let out = model
            .forward(&input, offset)
            .map_err(|e| format!("GGUF prefill forward failed at pos {offset}: {e}"))?;
        prefill_out_opt = Some(out);
        offset = end;
    }
    let prefill_out =
        prefill_out_opt.ok_or_else(|| "GGUF prefill produced no output tensor".to_string())?;
    let last_logits_t = match prefill_out.rank() {
        3 => {
            let seq = prefill_out.dim(1).map_err(|e| e.to_string())?;
            prefill_out
                .i((0, seq.saturating_sub(1)))
                .map_err(|e| e.to_string())?
        }
        2 => prefill_out.i(0).map_err(|e| e.to_string())?,
        _ => prefill_out.squeeze(0).map_err(|e| e.to_string())?,
    };
    let mut logits_vec = last_logits_t
        .to_dtype(DType::F32)
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| format!("GGUF prefill logits readback failed: {e}"))?;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_per_sec = if ttft_ms > 0.0 {
        (prompt_ids.len() as f64) / (ttft_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_logits = logits_vec.clone();

    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut generated_ids = Vec::with_capacity(params.max_new_tokens);
    let mut generated_text = String::new();
    let mut samples = Vec::with_capacity(params.max_new_tokens);
    let mut stop_reason: Option<String> = None;
    let t_decode = Instant::now();
    let mut recent_window: Vec<u32> = Vec::with_capacity(64);
    for pos in prompt_ids.len()..(prompt_ids.len() + params.max_new_tokens) {
        if params.repeat_penalty.is_finite() && params.repeat_penalty > 1.0 {
            recent_window.clear();
            let gen_take = generated_ids.len().min(64);
            let prompt_take = 64usize.saturating_sub(gen_take).min(prompt_ids.len());
            recent_window.extend_from_slice(&prompt_ids[prompt_ids.len() - prompt_take..]);
            recent_window.extend_from_slice(&generated_ids[generated_ids.len() - gen_take..]);
            crate::training::generator::TextGenerator::apply_repetition_penalty(
                &mut logits_vec,
                &recent_window,
                params.repeat_penalty,
                64,
            );
        }
        let (next_id, prob, entropy, top5) = sample_from_logits(
            &logits_vec,
            params.temperature,
            params.top_k,
            params.top_p,
            &mut rng,
        );
        if eos_id == Some(next_id) {
            stop_reason = Some("eos_token".into());
            break;
        }
        let piece = tokenizer.decode_token(next_id);
        generated_ids.push(next_id);
        generated_text.push_str(&piece);
        let mut matched_stop: Option<&str> = params
            .stop_sequence
            .as_deref()
            .filter(|s| !s.is_empty() && generated_text.contains(*s));
        if matched_stop.is_none() {
            for builtin_stop in ["<|im_end|>", "<|endoftext|>", "\nUser:", "\nHuman:"] {
                if generated_text.contains(builtin_stop) {
                    matched_stop = Some(builtin_stop);
                    break;
                }
            }
        }
        let hit_stop = matched_stop.is_some();
        if !hit_stop && !piece.is_empty() && !on_chunk(&piece) {
            stop_reason = Some("cancelled".into());
            break;
        }
        samples.push(LlmTokenSample {
            token_id: next_id,
            text: piece,
            probability: prob,
            entropy,
            top_candidates: top5
                .into_iter()
                .map(|(id, p)| (tokenizer.decode_token(id), p))
                .collect(),
        });

        if let Some(stop) = matched_stop {
            if let Some(idx) = generated_text.find(stop) {
                generated_text.truncate(idx);
            }
            stop_reason = Some(format!("stop_sequence:{stop}"));
            break;
        }

        let next_input = Tensor::new(&[next_id], &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("GGUF decode tensor failed: {e}"))?;
        let out = model
            .forward(&next_input, pos)
            .map_err(|e| format!("GGUF decode forward failed at pos {pos}: {e}"))?;
        let next_logits_t = match out.rank() {
            3 => {
                let seq = out.dim(1).map_err(|e| e.to_string())?;
                out.i((0, seq.saturating_sub(1)))
                    .map_err(|e| e.to_string())?
            }
            2 => out.i(0).map_err(|e| e.to_string())?,
            _ => out.squeeze(0).map_err(|e| e.to_string())?,
        };
        logits_vec = next_logits_t
            .to_dtype(DType::F32)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("GGUF decode logits readback failed: {e}"))?;
    }

    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let decoded_n = generated_ids.len().max(1) as f64;
    let tpot_ms = decode_ms / decoded_n;
    let tok_per_sec = if decode_ms > 0.0 {
        (generated_ids.len() as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };

    Ok(SafetensorsLlmOutcome {
        text: generated_text,
        token_ids: generated_ids,
        prefill_logits,
        ttft_ms,
        prefill_tok_per_sec,
        tpot_ms,
        tok_per_sec,
        stop_reason,
        samples,
        device_label: format!("{device_label} (GGUF {arch})"),
        model_label: format!("{model_name} [GGUF:{arch}]"),
    })
}

/// Exports named FP32 tensors + metadata to a GGUF v3 file (optionally quantized to `Q8_0`).
pub fn export_f32_tensors_to_gguf(
    path: &Path,
    metadata: &[(&str, gguf_file::Value)],
    tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    quantize_q8_0: bool,
) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating parent dir {}: {e}", parent.display()))?;
        }
    }
    let mut owned_qtensors: Vec<(String, QTensor)> = Vec::with_capacity(tensors.len());
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();
    for name in keys {
        let (dims, data) = &tensors[name];
        let tensor = Tensor::from_slice(data, dims.as_slice(), &Device::Cpu)
            .map_err(|e| format!("Failed building CPU tensor {name}: {e}"))?;
        let last_dim = dims.last().copied().unwrap_or(0);
        // Keep 1D norm tensors in F32 for RMSNorm precision & llama.cpp compatibility.
        let dtype =
            if quantize_q8_0 && dims.len() >= 2 && last_dim.is_multiple_of(32) && last_dim > 0 {
                GgmlDType::Q8_0
            } else {
                GgmlDType::F32
            };
        let qt = QTensor::quantize(&tensor, dtype)
            .map_err(|e| format!("Failed quantizing {name} as {dtype:?}: {e}"))?;
        owned_qtensors.push((name.clone(), qt));
    }
    let refs: Vec<(&str, &QTensor)> = owned_qtensors
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let md_refs: Vec<(&str, &gguf_file::Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let mut file =
        File::create(path).map_err(|e| format!("Failed creating GGUF {}: {e}", path.display()))?;
    gguf_file::write(&mut file, &md_refs, &refs)
        .map_err(|e| format!("Failed writing GGUF {}: {e}", path.display()))?;
    Ok(owned_qtensors.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_export_and_metadata_inspection_roundtrip() {
        let dir = std::env::temp_dir().join(format!("zigma_gguf_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tiny_llama.gguf");

        let mut tensors = HashMap::new();
        tensors.insert(
            "token_embd.weight".to_string(),
            (vec![4, 32], vec![0.125f32; 4 * 32]),
        );
        tensors.insert(
            "output_norm.weight".to_string(),
            (vec![32], vec![1.0f32; 32]),
        );

        let metadata = vec![
            (
                "general.architecture",
                gguf_file::Value::String("llama".into()),
            ),
            (
                "general.name",
                gguf_file::Value::String("Zigma-Tiny-Test".into()),
            ),
            ("llama.context_length", gguf_file::Value::U32(2048)),
            ("llama.embedding_length", gguf_file::Value::U32(32)),
            ("llama.block_count", gguf_file::Value::U32(2)),
            ("llama.attention.head_count", gguf_file::Value::U32(4)),
            (
                "tokenizer.ggml.tokens",
                gguf_file::Value::Array(vec![
                    gguf_file::Value::String("<s>".into()),
                    gguf_file::Value::String("</s>".into()),
                    gguf_file::Value::String("hello".into()),
                    gguf_file::Value::String("world".into()),
                ]),
            ),
        ];

        let count =
            export_f32_tensors_to_gguf(&path, &metadata, &tensors, true).expect("export gguf");
        assert_eq!(count, 2);
        assert!(is_gguf_file(&path));

        let summary = inspect_gguf_metadata(&path).expect("inspect gguf");
        assert_eq!(summary.architecture, "llama");
        assert_eq!(summary.name.as_deref(), Some("Zigma-Tiny-Test"));
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.context_length, Some(2048));
        assert_eq!(summary.embedding_length, Some(32));
        assert_eq!(summary.block_count, Some(2));
        assert_eq!(summary.head_count, Some(4));
        assert_eq!(summary.vocab_size, Some(4));
        assert!(summary.has_embedded_tokenizer);
        assert!(summary.quantization_types.iter().any(|t| t == "Q8_0"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn smoke_test_cora_qwen_q4_k_m() {
        let model_path = PathBuf::from("../models/cora_qwen_q4_k_m.gguf");
        if !model_path.is_file() {
            println!("Skipping: {} not found", model_path.display());
            return;
        }
        let params = SafetensorsLlmParams {
            model_path,
            tokenizer_path: Some(PathBuf::from("../models/cora_qwen_tokenizer.json")),
            prompt: "<|im_start|>system\nYou are Cora, a friendly assistant.<|im_end|>\n<|im_start|>user\nSay hello in one sentence.<|im_end|>\n<|im_start|>assistant\n".into(),
            system_prompt: None,
            max_new_tokens: 24,
            temperature: 0.2,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
            stop_sequence: Some("<|im_end|>".into()),
            repeat_penalty: 1.12,
        };
        let out = run_gguf_llm_generation(&params).expect("cora gguf should run");
        println!("CORA_OUT: {:?}", out.text);
        println!(
            "TOP5_PREFILL: {:?}",
            out.samples.first().map(|s| &s.top_candidates)
        );
    }
}
