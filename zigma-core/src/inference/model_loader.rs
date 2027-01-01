use candle::{safetensors, DType, Device, IndexOp, Result as CandleResult, Tensor};
use candle_nn::{Activation, VarBuilder};
use candle_transformers::models::qwen2::{Config as Qwen2Config, ModelForCausalLM as Qwen2Model};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Load a checkpoint stored in the `.safetensors` format into a `candle::Tensor`.
/// Returns a map from variable name -> Tensor.
pub fn load_safetensors<P: AsRef<Path>>(path: P) -> CandleResult<HashMap<String, Tensor>> {
    safetensors::load(path, &Device::Cpu)
}

#[derive(Debug, Clone)]
pub enum SafetensorsModelKind {
    Qwen2Llm,
    LlamaHfLlm,
    CoraNanoLlm,
    StableDiffusion,
    LoraAdapter,
    Unknown,
}

/// Inspects a `.safetensors` header via memory mapping without reading tensor bodies.
pub fn classify_safetensors<P: AsRef<Path>>(path: P) -> SafetensorsModelKind {
    let path = path.as_ref();
    if !path.is_file() {
        return SafetensorsModelKind::Unknown;
    }
    let Ok(mmap) = (unsafe { safetensors::MmapedSafetensors::new(path) }) else {
        return SafetensorsModelKind::Unknown;
    };
    let tensors = mmap.tensors();
    let names: Vec<&str> = tensors.iter().map(|(n, _)| n.as_str()).collect();
    if names.contains(&"model.embed_tokens.weight")
        && names
            .iter()
            .any(|&n| n.starts_with("model.layers.0.self_attn.q_proj"))
    {
        // Qwen2 has QKV projection biases (`q_proj.bias`), whereas Llama / Zigma-exported HF
        // Safetensors checkpoints have bias-free projections.
        if names.contains(&"model.layers.0.self_attn.q_proj.bias") {
            return SafetensorsModelKind::Qwen2Llm;
        }
        return SafetensorsModelKind::LlamaHfLlm;
    }
    if names.contains(&"token_embed.weight")
        && names.iter().any(|&n| n.starts_with("blocks.0.attn.q_proj"))
    {
        return SafetensorsModelKind::CoraNanoLlm;
    }
    if names
        .iter()
        .any(|&n| n.starts_with("model.diffusion_model.") || n.starts_with("down_blocks."))
    {
        return SafetensorsModelKind::StableDiffusion;
    }
    if names
        .iter()
        .any(|&n| n.contains("lora_A") || n.contains("lora_down"))
    {
        return SafetensorsModelKind::LoraAdapter;
    }
    SafetensorsModelKind::Unknown
}

pub fn is_llm_safetensors<P: AsRef<Path>>(path: P) -> bool {
    matches!(
        classify_safetensors(path),
        SafetensorsModelKind::Qwen2Llm
            | SafetensorsModelKind::LlamaHfLlm
            | SafetensorsModelKind::CoraNanoLlm
    )
}

pub fn is_diffusion_safetensors<P: AsRef<Path>>(path: P) -> bool {
    matches!(
        classify_safetensors(path),
        SafetensorsModelKind::StableDiffusion
    )
}

#[derive(Debug, Clone)]
pub struct LlmTokenSample {
    pub token_id: u32,
    pub text: String,
    pub probability: f32,
    pub entropy: f32,
    pub top_candidates: Vec<(String, f32)>,
}

#[derive(Debug, Clone)]
pub struct SafetensorsLlmParams {
    pub model_path: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_sequence: Option<String>,
    pub repeat_penalty: f32,
}

#[derive(Debug, Clone)]
pub struct SafetensorsLlmOutcome {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prefill_logits: Vec<f32>,
    pub ttft_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub tpot_ms: f64,
    pub tok_per_sec: f64,
    pub stop_reason: Option<String>,
    pub samples: Vec<LlmTokenSample>,
    pub device_label: String,
    pub model_label: String,
}

const DEFAULT_SYSTEM_PROMPT: &str = "You are a concise, accurate systems engineering assistant.";

struct CachedQwen2 {
    model_path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    modified_ns: u128,
    model: Qwen2Model,
    tokenizer: tokenizers::Tokenizer,
    device: Device,
    dtype: DType,
    device_label: String,
    eos_token_ids: Vec<u32>,
    max_position_embeddings: usize,
}

static QWEN2_CACHE: OnceLock<Mutex<Option<CachedQwen2>>> = OnceLock::new();

/// Drops any cached Qwen2 safetensors weights from RAM/VRAM.
/// Uses `try_lock()` so eviction never stalls the UI bridge thread while generation is active.
pub fn clear_qwen2_model_cache() -> bool {
    if let Some(lock) = QWEN2_CACHE.get() {
        if let Ok(mut guard) = lock.try_lock() {
            return guard.take().is_some();
        }
    }
    false
}

/// Returns true if a Qwen2 model is currently cached in memory.
pub fn is_qwen2_model_cached() -> bool {
    QWEN2_CACHE
        .get()
        .and_then(|lock| lock.try_lock().ok())
        .is_some_and(|guard| guard.is_some())
}

fn format_candle_err(prefix: &str, err: candle::Error) -> String {
    let msg = err.to_string();
    if msg.trim().is_empty() {
        format!("{prefix}: {err:?}")
    } else {
        format!("{prefix}: {msg}")
    }
}

fn detect_safetensors_half_dtype(path: &Path) -> DType {
    let Ok(mmap) = (unsafe { safetensors::MmapedSafetensors::new(path) }) else {
        return DType::F16;
    };
    if let Ok(view) = mmap.get("model.embed_tokens.weight") {
        if let Ok(dt) = DType::try_from(view.dtype()) {
            return match dt {
                DType::BF16 => DType::BF16,
                _ => DType::F16,
            };
        }
    }
    if let Some((_, view)) = mmap.tensors().into_iter().next() {
        if let Ok(dt) = DType::try_from(view.dtype()) {
            return match dt {
                DType::BF16 => DType::BF16,
                _ => DType::F16,
            };
        }
    }
    DType::F16
}

fn select_llm_device(preferred_half: DType) -> (Device, DType, String) {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            let label = if preferred_half == DType::BF16 {
                "Apple Metal GPU (BF16)"
            } else {
                "Apple Metal GPU (FP16)"
            };
            return (dev, preferred_half, label.to_string());
        }
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            let label = if preferred_half == DType::BF16 {
                "NVIDIA CUDA GPU (BF16)"
            } else {
                "NVIDIA CUDA GPU (FP16)"
            };
            return (dev, preferred_half, label.to_string());
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    let _ = preferred_half;
    (Device::Cpu, DType::F32, "CPU (FP32)".to_string())
}

fn find_qwen_tokenizer(model_path: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(exp) = explicit {
        if exp.is_file() {
            return Ok(exp.to_path_buf());
        }
    }
    let mut candidates = Vec::new();
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join("cora_qwen_tokenizer.json"));
        candidates.push(parent.join("tokenizer.json"));
    }
    candidates.push(PathBuf::from("models/cora_qwen_tokenizer.json"));
    candidates.push(PathBuf::from("models/tokenizer.json"));
    candidates.push(PathBuf::from("nizers/cora_qwen_tokenizer.json"));
    candidates.push(PathBuf::from("nizers/tokenizer.json"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        if !ws.is_empty() {
            let ws_root = PathBuf::from(ws);
            let ws_models = ws_root.join("models");
            candidates.push(ws_models.join("cora_qwen_tokenizer.json"));
            candidates.push(ws_models.join("tokenizer.json"));
            let ws_nizers = ws_root.join("nizers");
            candidates.push(ws_nizers.join("cora_qwen_tokenizer.json"));
            candidates.push(ws_nizers.join("tokenizer.json"));
        }
    }
    for env_var in ["HOME", "USERPROFILE"] {
        if let Some(home) = std::env::var_os(env_var) {
            if !home.is_empty() {
                let home_models = PathBuf::from(home).join("Zigma/models");
                candidates.push(home_models.join("cora_qwen_tokenizer.json"));
                candidates.push(home_models.join("tokenizer.json"));
            }
        }
    }
    for cand in candidates {
        if cand.is_file() {
            return Ok(cand);
        }
    }
    Err(format!(
        "No tokenizer.json found for {}. Place cora_qwen_tokenizer.json in models/",
        model_path.display()
    ))
}

fn load_qwen2_config(model_path: &Path) -> Qwen2Config {
    let mut candidates = Vec::new();
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join("cora_qwen_config.json"));
        candidates.push(parent.join("config.json"));
    }
    candidates.push(PathBuf::from("models/cora_qwen_config.json"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        if !ws.is_empty() {
            candidates.push(PathBuf::from(ws).join("models/cora_qwen_config.json"));
        }
    }
    for env_var in ["HOME", "USERPROFILE"] {
        if let Some(home) = std::env::var_os(env_var) {
            if !home.is_empty() {
                candidates.push(PathBuf::from(home).join("Zigma/models/cora_qwen_config.json"));
            }
        }
    }

    for cand in candidates {
        if let Ok(raw) = std::fs::read_to_string(&cand) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                let vocab_size = val
                    .get("vocab_size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(151936) as usize;
                let hidden_size = val
                    .get("hidden_size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2048) as usize;
                let intermediate_size = val
                    .get("intermediate_size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(11008) as usize;
                let num_hidden_layers = val
                    .get("num_hidden_layers")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(36) as usize;
                let num_attention_heads = val
                    .get("num_attention_heads")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16) as usize;
                let num_key_value_heads = val
                    .get("num_key_value_heads")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2) as usize;
                let max_pos = val
                    .get("max_position_embeddings")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(8192)
                    .min(8192) as usize;
                let tie_word_embeddings = val
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let rms_norm_eps = val
                    .get("rms_norm_eps")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1e-6);
                let rope_theta = val
                    .get("rope_theta")
                    .and_then(|v| v.as_f64())
                    .or_else(|| {
                        val.get("rope_parameters")
                            .and_then(|rp| rp.get("rope_theta"))
                            .and_then(|v| v.as_f64())
                    })
                    .unwrap_or(1_000_000.0);
                return Qwen2Config {
                    vocab_size,
                    hidden_size,
                    intermediate_size,
                    num_hidden_layers,
                    num_attention_heads,
                    num_key_value_heads,
                    max_position_embeddings: max_pos,
                    sliding_window: max_pos,
                    max_window_layers: num_hidden_layers,
                    tie_word_embeddings,
                    rope_theta,
                    rms_norm_eps,
                    use_sliding_window: false,
                    hidden_act: Activation::Silu,
                };
            }
        }
    }

    Qwen2Config {
        vocab_size: 151936,
        hidden_size: 2048,
        intermediate_size: 11008,
        num_hidden_layers: 36,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        max_position_embeddings: 8192,
        sliding_window: 8192,
        max_window_layers: 36,
        tie_word_embeddings: true,
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        use_sliding_window: false,
        hidden_act: Activation::Silu,
    }
}

struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_logits_with_repetition_penalty(
    raw_logits: &[f32],
    generated_ids: &[u32],
    repetition_penalty: f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SimpleRng,
    decode_token: &dyn Fn(u32) -> String,
) -> LlmTokenSample {
    let mut logits = raw_logits.to_vec();
    if (repetition_penalty - 1.0).abs() > 1e-4 {
        for &prev_id in generated_ids.iter().rev().take(64) {
            if let Some(l) = logits.get_mut(prev_id as usize) {
                if *l > 0.0 {
                    *l /= repetition_penalty;
                } else {
                    *l *= repetition_penalty;
                }
            }
        }
    }

    let max_raw = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut full_probs = Vec::with_capacity(logits.len());
    let mut exp_sum = 0.0f32;
    for &logit in &logits {
        let val = if logit.is_finite() {
            (logit - max_raw).exp()
        } else {
            0.0
        };
        exp_sum += val;
        full_probs.push(val);
    }
    let inv_exp = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
    let mut entropy = 0.0f32;
    for prob in &mut full_probs {
        *prob *= inv_exp;
        if *prob > 1e-12 {
            entropy -= *prob * prob.ln();
        }
    }

    let mut ranked: Vec<(usize, f32)> = full_probs.iter().copied().enumerate().collect();
    let keep_top = ranked.len().min(5);
    if keep_top > 0 {
        if ranked.len() > keep_top {
            ranked.select_nth_unstable_by(keep_top - 1, |a, b| b.1.total_cmp(&a.1));
            ranked.truncate(keep_top);
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    let top_candidates: Vec<(String, f32)> = ranked
        .iter()
        .map(|&(id, prob)| (decode_token(id as u32), prob))
        .collect();

    let chosen_id = if temperature <= 0.001 {
        ranked.first().map(|&(id, _)| id as u32).unwrap_or(0)
    } else {
        let k_cap = if top_k > 0 {
            top_k.min(logits.len())
        } else {
            logits.len()
        };
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / temperature))
            .collect();
        if k_cap < candidates.len() {
            candidates.select_nth_unstable_by(k_cap - 1, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(k_cap);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_scaled = candidates.first().map(|c| c.1).unwrap_or(0.0);
        let mut sum_scaled = 0.0f32;
        for (_, logit) in &mut candidates {
            *logit = (*logit - max_scaled).exp();
            sum_scaled += *logit;
        }
        let inv_scaled = if sum_scaled > 0.0 {
            1.0 / sum_scaled
        } else {
            0.0
        };
        for (_, prob) in &mut candidates {
            *prob *= inv_scaled;
        }
        if top_p > 0.0 && top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut cutoff = candidates.len();
            for (idx, &(_, prob)) in candidates.iter().enumerate() {
                cumulative += prob;
                if cumulative >= top_p {
                    cutoff = idx + 1;
                    break;
                }
            }
            candidates.truncate(cutoff);
            let sub_sum: f32 = candidates.iter().map(|(_, p)| *p).sum();
            if sub_sum > 0.0 {
                let inv_sub = 1.0 / sub_sum;
                for (_, prob) in &mut candidates {
                    *prob *= inv_sub;
                }
            }
        }
        let mut r = rng.next_f32();
        let mut selected = candidates.first().map(|c| c.0 as u32).unwrap_or(0);
        for &(tok, prob) in &candidates {
            if r <= prob {
                selected = tok as u32;
                break;
            }
            r -= prob;
        }
        selected
    };

    let chosen_prob = full_probs.get(chosen_id as usize).copied().unwrap_or(0.0);
    let text = decode_token(chosen_id);
    LlmTokenSample {
        token_id: chosen_id,
        text,
        probability: chosen_prob,
        entropy,
        top_candidates,
    }
}

/// Runs native Candle LLM generation on a `.safetensors` checkpoint (`cora_qwen.safetensors`
/// Qwen2.5-3B or `cora_dpo_13m_modern.safetensors` NanoLLM Cora 13M).
pub fn run_safetensors_llm_generation<F>(
    params: &SafetensorsLlmParams,
    mut on_chunk: F,
) -> Result<SafetensorsLlmOutcome, String>
where
    F: FnMut(&str),
{
    if crate::inference::gguf_loader::is_gguf_file(&params.model_path) {
        return crate::inference::gguf_loader::run_gguf_llm_generation_streaming(params, |piece| {
            on_chunk(piece);
            true
        });
    }
    match classify_safetensors(&params.model_path) {
        SafetensorsModelKind::Qwen2Llm => run_qwen2_generation(params, &mut on_chunk),
        SafetensorsModelKind::LlamaHfLlm => Err(format!(
            "{} is a bias-free Llama-architecture HF Safetensors checkpoint (not Qwen2). \
             Export to GGUF (Q8_0 or F32) or use the native .zigma checkpoint directly for Candle inference.",
            params.model_path.display()
        )),
        SafetensorsModelKind::CoraNanoLlm => run_cora_nano_generation(params, &mut on_chunk),
        SafetensorsModelKind::StableDiffusion => Err(format!(
            "{} is a Stable Diffusion image checkpoint, not an LLM. Use it in Image Studio or pick models/cora_qwen.safetensors for text generation.",
            params.model_path.display()
        )),
        SafetensorsModelKind::LoraAdapter => Err(format!(
            "{} is a LoRA adapter, not a standalone base LLM. Pick models/cora_qwen.safetensors or models/cora_dpo_13m_modern.safetensors.",
            params.model_path.display()
        )),
        SafetensorsModelKind::Unknown => Err(format!(
            "Unrecognized safetensors architecture in {}",
            params.model_path.display()
        )),
    }
}

fn run_qwen2_generation<F>(
    params: &SafetensorsLlmParams,
    on_chunk: &mut F,
) -> Result<SafetensorsLlmOutcome, String>
where
    F: FnMut(&str),
{
    let modified_ns = std::fs::metadata(&params.model_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let cache_mutex = QWEN2_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache_mutex
        .lock()
        .map_err(|_| "Qwen2 inference cache lock poisoned".to_string())?;

    let needs_reload = guard.as_ref().is_none_or(|cached| {
        cached.model_path != params.model_path
            || cached.tokenizer_path != params.tokenizer_path
            || cached.modified_ns != modified_ns
    });

    if needs_reload {
        *guard = None;
        // Reclaim any GPU-resident Stable Diffusion or GGUF weights before loading a Qwen2 LLM
        // on 16 GiB unified-memory Apple Silicon hosts.
        let _ = crate::inference::sd_pipeline::clear_sd_model_cache();
        let _ = crate::inference::gguf_loader::clear_gguf_model_cache();
        let tok_path = find_qwen_tokenizer(&params.model_path, params.tokenizer_path.as_deref())?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("Failed to load Qwen2 tokenizer {}: {e}", tok_path.display()))?;
        let cfg = load_qwen2_config(&params.model_path);
        let preferred_half = detect_safetensors_half_dtype(&params.model_path);
        let (device, dtype, device_label) = select_llm_device(preferred_half);
        let model = {
            let vb = unsafe {
                VarBuilder::from_mmaped_safetensors(&[params.model_path.as_path()], dtype, &device)
            }
            .map_err(|e| {
                format_candle_err(
                    &format!("Failed to mmap {}", params.model_path.display()),
                    e,
                )
            })?;
            Qwen2Model::new(&cfg, vb)
                .map_err(|e| format_candle_err("Failed to build Qwen2 model", e))?
            // `vb` (and its 5.7 GB mmap) drops immediately here before prefill starts.
        };
        let _ = device.synchronize();

        let mut eos_token_ids = vec![151645u32, 151643u32];
        if let Some(id) = tokenizer.token_to_id("<|im_end|>") {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }
        if let Some(id) = tokenizer.token_to_id("<|endoftext|>") {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        *guard = Some(CachedQwen2 {
            model_path: params.model_path.clone(),
            tokenizer_path: params.tokenizer_path.clone(),
            modified_ns,
            model,
            tokenizer,
            device,
            dtype,
            device_label,
            eos_token_ids,
            max_position_embeddings: cfg.max_position_embeddings,
        });
    }

    let cached = guard.as_mut().ok_or("Qwen2 cache missing after load")?;
    cached.model.clear_kv_cache();

    let formatted_prompt = if params.prompt.contains("<|im_start|>") {
        params.prompt.clone()
    } else {
        let sys = params
            .system_prompt
            .as_deref()
            .unwrap_or(DEFAULT_SYSTEM_PROMPT);
        format!(
            "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            params.prompt.trim()
        )
    };

    let encoding = cached
        .tokenizer
        .encode(formatted_prompt, true)
        .map_err(|e| format!("Tokenizer encode error: {e}"))?;
    let mut prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    if prompt_ids.is_empty() {
        prompt_ids.push(151643);
    }
    let max_prompt_len = cached.max_position_embeddings.saturating_sub(1).max(1);
    if prompt_ids.len() > max_prompt_len {
        let drop_count = prompt_ids.len() - max_prompt_len;
        prompt_ids.drain(0..drop_count);
    }

    let mut rng = SimpleRng::new(params.seed);
    let mut generated_ids = Vec::with_capacity(params.max_new_tokens);
    let mut samples = Vec::with_capacity(params.max_new_tokens);
    let mut generated_text = String::new();
    let mut stop_reason = None;

    let t_prefill = Instant::now();
    // Upstream `candle-transformers` Qwen2 `prepare_causal_attention_mask` allocates the causal
    // triangle in F32 while `mask0` uses `self.dtype`, causing a `cat` dtype mismatch whenever
    // `seqlen_offset > 0 && tgt_len > 1 && dtype != F32` (Metal F16/BF16).
    // For F32, chunk at 256 tokens; for F16/BF16, prefill up to 2048 tokens at offset 0 (no `cat`)
    // and feed any remaining tail tokens one at a time (`tgt_len == 1` skips causal mask creation).
    const PREFILL_CHUNK_F32: usize = 256;
    const FIRST_CHUNK_HALF: usize = 2048;
    let mut last_logits_tensor: Option<Tensor> = None;
    let mut offset = 0usize;
    while offset < prompt_ids.len() {
        let chunk_len = if cached.dtype == DType::F32 {
            PREFILL_CHUNK_F32
        } else if offset == 0 {
            FIRST_CHUNK_HALF
        } else {
            1
        };
        let end = (offset + chunk_len).min(prompt_ids.len());
        let chunk = &prompt_ids[offset..end];
        let input_tensor = Tensor::new(chunk, &cached.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format_candle_err("Failed creating prompt chunk tensor", e))?;
        let out = cached.model.forward(&input_tensor, offset).map_err(|e| {
            format_candle_err(&format!("Qwen2 prefill chunk [{offset}..{end}] failed"), e)
        })?;
        if end == prompt_ids.len() || chunk_len > 1 || offset.is_multiple_of(32) {
            let _ = cached.device.synchronize();
        }
        last_logits_tensor = Some(out);
        offset = end;
    }
    let logits_tensor =
        last_logits_tensor.ok_or_else(|| "Qwen2 prefill produced no logits".to_string())?;
    let logits_vec = logits_tensor
        .squeeze(0)
        .and_then(|t| {
            if t.rank() == 2 {
                let seq = t.dim(0)?;
                t.i(seq.saturating_sub(1))
            } else {
                t.squeeze(0)
            }
        })
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| format_candle_err("Qwen2 prefill logits readback failed", e))?;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_per_sec = (prompt_ids.len() as f64) / (ttft_ms / 1000.0).max(1e-6);
    let prefill_logits = logits_vec.clone();

    let tok_ref = &cached.tokenizer;
    let decode_one = |id: u32| -> String { tok_ref.decode(&[id], false).unwrap_or_default() };

    let mut current_logits = logits_vec;
    let prompt_len = prompt_ids.len();
    let t_decode = Instant::now();

    for step_idx in 0..params.max_new_tokens.max(1) {
        let seqlen_offset = prompt_len + step_idx;
        if seqlen_offset >= cached.max_position_embeddings {
            stop_reason = Some("max_context".to_string());
            break;
        }
        let sampled = sample_logits_with_repetition_penalty(
            &current_logits,
            &generated_ids,
            if params.repeat_penalty.is_finite() && params.repeat_penalty >= 1.0 {
                params.repeat_penalty
            } else {
                1.10
            },
            params.temperature,
            params.top_k,
            params.top_p,
            &mut rng,
            &decode_one,
        );
        if cached.eos_token_ids.contains(&sampled.token_id) {
            stop_reason = Some("<|im_end|>".to_string());
            break;
        }
        generated_ids.push(sampled.token_id);
        let decoded_full = cached
            .tokenizer
            .decode(&generated_ids, true)
            .unwrap_or_default();
        // UTF-8 safe delta emission: never slice mid-character when multi-byte sequences
        // (emojis, smart quotes, em-dashes) span multiple BPE tokens.
        if !decoded_full.ends_with('\u{FFFD}') {
            if let Some(delta) = decoded_full.strip_prefix(&generated_text) {
                if !delta.is_empty() {
                    on_chunk(delta);
                }
                generated_text = decoded_full;
            } else if decoded_full.len() > generated_text.len()
                && decoded_full.is_char_boundary(generated_text.len())
            {
                let delta = &decoded_full[generated_text.len()..];
                if !delta.is_empty() {
                    on_chunk(delta);
                }
                generated_text = decoded_full;
            }
        }
        samples.push(sampled.clone());

        if let Some(stop_seq) = params.stop_sequence.as_deref().filter(|s| !s.is_empty()) {
            if let Some(idx) = generated_text.find(stop_seq) {
                generated_text.truncate(idx);
                stop_reason = Some(format!("stop_sequence({stop_seq})"));
                break;
            }
        }
        if step_idx + 1 >= params.max_new_tokens {
            break;
        }

        let next_input = Tensor::new(&[sampled.token_id], &cached.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format_candle_err("Qwen2 step input tensor error", e))?;
        let next_logits = cached
            .model
            .forward(&next_input, seqlen_offset)
            .map_err(|e| format_candle_err(&format!("Qwen2 decode step {step_idx} failed"), e))?;
        current_logits = next_logits
            .squeeze(0)
            .and_then(|t| t.squeeze(0))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format_candle_err("Qwen2 step logits readback failed", e))?;
    }

    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let gen_count = generated_ids.len().max(1);
    let tpot_ms = if generated_ids.len() > 1 {
        decode_ms / (generated_ids.len() - 1) as f64
    } else {
        ttft_ms
    };
    let total_s = ((ttft_ms + decode_ms) / 1000.0).max(1e-6);
    let tok_per_sec = (gen_count as f64) / total_s;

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
        device_label: cached.device_label.clone(),
        model_label: if cached.device_label.contains("FP16") {
            "Cora Qwen2.5-3B (FP16)".to_string()
        } else if cached.device_label.contains("BF16") {
            "Cora Qwen2.5-3B (BF16)".to_string()
        } else {
            "Cora Qwen2.5-3B (FP32)".to_string()
        },
    })
}

fn rms_norm_1d(x: &Tensor, weight: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let var = x_f32.sqr()?.mean_keepdim(candle::D::Minus1)?;
    let normed = x_f32.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.broadcast_mul(&weight.to_dtype(DType::F32)?)
}

fn run_cora_nano_generation<F>(
    params: &SafetensorsLlmParams,
    on_chunk: &mut F,
) -> Result<SafetensorsLlmOutcome, String>
where
    F: FnMut(&str),
{
    let dev = Device::Cpu;
    let tensors = safetensors::load(&params.model_path, &dev)
        .map_err(|e| format!("Failed loading {}: {e}", params.model_path.display()))?;

    let token_embed = tensors
        .get("token_embed.weight")
        .ok_or("Missing token_embed.weight")?
        .to_dtype(DType::F32)
        .map_err(|e| e.to_string())?;
    let final_norm = tensors
        .get("final_norm.weight")
        .ok_or("Missing final_norm.weight")?
        .to_dtype(DType::F32)
        .map_err(|e| e.to_string())?;
    let lm_head = tensors
        .get("lm_head.weight")
        .ok_or("Missing lm_head.weight")?
        .to_dtype(DType::F32)
        .map_err(|e| e.to_string())?;

    let (_, d_model) = token_embed.dims2().map_err(|e| e.to_string())?;
    let mut num_layers = 0usize;
    while tensors.contains_key(&format!("blocks.{num_layers}.attn.q_proj.weight")) {
        num_layers += 1;
    }
    let q_norm_0 = tensors
        .get("blocks.0.attn.q_norm.weight")
        .ok_or("Missing blocks.0.attn.q_norm.weight")?;
    let head_dim = q_norm_0.dims1().map_err(|e| e.to_string())?;
    let num_heads = d_model / head_dim;

    let bpe = crate::training::BpeTokenizer::new_gpt2().map_err(|e| e.to_string())?;
    use crate::training::Tokenizer;
    let mut tokens = bpe.encode(&params.prompt);
    if tokens.is_empty() {
        tokens.push(13);
    }

    let mut rng = SimpleRng::new(params.seed);
    let mut generated_ids = Vec::with_capacity(params.max_new_tokens);
    let mut samples = Vec::with_capacity(params.max_new_tokens);
    let mut generated_text = String::new();
    let mut prefill_logits = Vec::new();
    let mut ttft_ms = 0.0;
    let t_start = Instant::now();

    let forward_seq = |seq_ids: &[u32]| -> Result<Vec<f32>, String> {
        let seq_len = seq_ids.len();
        let ids_t = Tensor::new(seq_ids, &dev).map_err(|e| e.to_string())?;
        let mut x = token_embed
            .index_select(&ids_t, 0)
            .map_err(|e| e.to_string())?;

        for l_idx in 0..num_layers {
            let prefix = format!("blocks.{l_idx}");
            let attn_norm = tensors
                .get(&format!("{prefix}.attn_norm.weight"))
                .ok_or("missing attn_norm")?;
            let x_norm = rms_norm_1d(&x, attn_norm, 1e-5).map_err(|e| e.to_string())?;

            let wq = tensors
                .get(&format!("{prefix}.attn.q_proj.weight"))
                .ok_or("missing q_proj")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let wk = tensors
                .get(&format!("{prefix}.attn.k_proj.weight"))
                .ok_or("missing k_proj")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let wv = tensors
                .get(&format!("{prefix}.attn.v_proj.weight"))
                .ok_or("missing v_proj")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let wo = tensors
                .get(&format!("{prefix}.attn.o_proj.weight"))
                .ok_or("missing o_proj")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let q_norm = tensors
                .get(&format!("{prefix}.attn.q_norm.weight"))
                .ok_or("missing q_norm")?;
            let k_norm = tensors
                .get(&format!("{prefix}.attn.k_norm.weight"))
                .ok_or("missing k_norm")?;

            let q = x_norm
                .matmul(&wq.t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((seq_len, num_heads, head_dim)))
                .and_then(|t| rms_norm_1d(&t, q_norm, 1e-5))
                .and_then(|t| t.transpose(0, 1))
                .map_err(|e| e.to_string())?;
            let k = x_norm
                .matmul(&wk.t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((seq_len, num_heads, head_dim)))
                .and_then(|t| rms_norm_1d(&t, k_norm, 1e-5))
                .and_then(|t| t.transpose(0, 1))
                .map_err(|e| e.to_string())?;
            let v = x_norm
                .matmul(&wv.t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((seq_len, num_heads, head_dim)))
                .and_then(|t| t.transpose(0, 1))
                .map_err(|e| e.to_string())?;

            let scale = 1.0f64 / (head_dim as f64).sqrt();
            let mut scores = (q
                .matmul(&k.t().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
                * scale)
                .map_err(|e| e.to_string())?;

            if seq_len > 1 {
                let mut mask_vec = vec![0.0f32; seq_len * seq_len];
                for i in 0..seq_len {
                    for j in (i + 1)..seq_len {
                        mask_vec[i * seq_len + j] = f32::NEG_INFINITY;
                    }
                }
                let mask = Tensor::from_vec(mask_vec, (1, seq_len, seq_len), &dev)
                    .map_err(|e| e.to_string())?;
                scores = scores.broadcast_add(&mask).map_err(|e| e.to_string())?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores).map_err(|e| e.to_string())?;
            let attn_out = probs
                .matmul(&v)
                .and_then(|t| t.transpose(0, 1))
                .and_then(|t| t.reshape((seq_len, d_model)))
                .and_then(|t| t.matmul(&wo.t()?))
                .map_err(|e| e.to_string())?;
            x = (&x + &attn_out).map_err(|e| e.to_string())?;

            let mlp_norm = tensors
                .get(&format!("{prefix}.mlp_norm.weight"))
                .ok_or("missing mlp_norm")?;
            let h_norm = rms_norm_1d(&x, mlp_norm, 1e-5).map_err(|e| e.to_string())?;
            let w_gate = tensors
                .get(&format!("{prefix}.mlp.gate.weight"))
                .ok_or("missing gate")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let w_up = tensors
                .get(&format!("{prefix}.mlp.up.weight"))
                .ok_or("missing up")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let w_down = tensors
                .get(&format!("{prefix}.mlp.down.weight"))
                .ok_or("missing down")?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            let gate = candle_nn::ops::silu(
                &h_norm
                    .matmul(&w_gate.t().map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            let up = h_norm
                .matmul(&w_up.t().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let mlp_out = (gate * up)
                .and_then(|t| t.matmul(&w_down.t()?))
                .map_err(|e| e.to_string())?;
            x = (&x + &mlp_out).map_err(|e| e.to_string())?;
        }

        let last_hidden = x.i((seq_len - 1)..seq_len).map_err(|e| e.to_string())?;
        let normed = rms_norm_1d(&last_hidden, &final_norm, 1e-5).map_err(|e| e.to_string())?;
        let logits = normed
            .matmul(&lm_head.t().map_err(|e| e.to_string())?)
            .and_then(|t| t.squeeze(0))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        Ok(logits)
    };

    let decode_one = |id: u32| -> String {
        if (id as usize) < 50257 {
            bpe.decode(&[id])
        } else {
            String::new()
        }
    };

    for step_idx in 0..params.max_new_tokens.max(1) {
        let t0 = Instant::now();
        let mut logits = forward_seq(&tokens)?;
        logits.truncate(50257);
        if step_idx == 0 {
            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            prefill_logits = logits.clone();
        }
        let sampled = sample_logits_with_repetition_penalty(
            &logits,
            &generated_ids,
            if params.repeat_penalty.is_finite() && params.repeat_penalty >= 1.0 {
                params.repeat_penalty
            } else {
                1.10
            },
            params.temperature,
            params.top_k,
            params.top_p,
            &mut rng,
            &decode_one,
        );
        if sampled.token_id == 50256 {
            break;
        }
        tokens.push(sampled.token_id);
        generated_ids.push(sampled.token_id);
        on_chunk(&sampled.text);
        generated_text.push_str(&sampled.text);
        samples.push(sampled);
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let gen_count = generated_ids.len().max(1);
    let tpot_ms = total_ms / (gen_count as f64);
    let tok_per_sec = (gen_count as f64) / (total_ms / 1000.0).max(1e-6);

    Ok(SafetensorsLlmOutcome {
        text: generated_text,
        token_ids: generated_ids,
        prefill_logits,
        ttft_ms,
        prefill_tok_per_sec: (tokens.len() as f64) / (ttft_ms / 1000.0).max(1e-6),
        tpot_ms,
        tok_per_sec,
        stop_reason: None,
        samples,
        device_label: "CPU (FP32)".to_string(),
        model_label: "Cora NanoLLM 13M DPO (QK-Norm + SwiGLU)".to_string(),
    })
}
