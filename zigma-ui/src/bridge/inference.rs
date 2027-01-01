use super::paths::file_stamp;
use super::{ArenaLaunch, GenerationLaunch, UiEvent};
use crate::state::{ArenaComparisonReport, TokenSampleTelemetry};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use zigma_core::compute::{GpuModelSession, WgpuEngine};
use zigma_core::db::ZirconDb;
use zigma_core::training::{
    generate_vision_caption, load_vision_checkpoint, resolve_inference_tokenizer,
    select_vision_device, CheckpointManager, InferenceTokenizerSpec, ModelKvCache, Tokenizer,
    TransformerLm, VisionCaptionRequest,
};

struct SeededRng {
    state: u64,
}

impl SeededRng {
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

struct SampledStep {
    token_id: u32,
    telemetry: TokenSampleTelemetry,
}

pub(super) struct SequenceRunOutcome {
    pub(super) text: String,
    token_ids: Vec<u32>,
    prefill_logits: Vec<f32>,
    ttft_ms: f64,
    prefill_tok_per_sec: f64,
    tpot_ms: f64,
    tok_per_sec: f64,
    stop_reason: Option<String>,
    samples: Vec<TokenSampleTelemetry>,
}

struct CachedInferenceState {
    checkpoint_path: PathBuf,
    file_len: u64,
    modified_ns: u128,
    gemm_tile: u32,
    checkpoint_tokenizer_id: Option<String>,
    checkpoint_tokenizer_sha256: Option<String>,
    model: Arc<TransformerLm>,
    gpu: Option<Arc<WgpuEngine>>,
    session: Option<GpuModelSession>,
}

static INFERENCE_SESSION_CACHE: std::sync::OnceLock<Mutex<Option<CachedInferenceState>>> =
    std::sync::OnceLock::new();

/// Drops any cached checkpoint/WGPU inference session from memory.
pub(super) fn clear_inference_session_cache() -> bool {
    if let Some(lock) = INFERENCE_SESSION_CACHE.get() {
        if let Ok(mut guard) = lock.try_lock() {
            return guard.take().is_some();
        }
    }
    false
}

fn sample_with_telemetry(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SeededRng,
    decode_token: &dyn Fn(u32) -> String,
) -> SampledStep {
    if logits.is_empty() {
        return SampledStep {
            token_id: 0,
            telemetry: TokenSampleTelemetry {
                token_id: 0,
                text: String::new(),
                probability: 1.0,
                entropy: 0.0,
                top_candidates: Vec::new(),
            },
        };
    }

    let max_raw = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut full_probs = Vec::with_capacity(logits.len());
    let mut exp_sum = 0.0f32;
    for &logit in logits {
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
    let top_candidates = ranked
        .iter()
        .map(|&(id, prob)| (decode_token(id as u32), prob))
        .collect();

    let chosen_id = if temperature <= 0.001 {
        ranked.first().map(|&(id, _)| id as u32).unwrap_or(0)
    } else {
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / temperature))
            .collect();
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(top_k);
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
    let token_text = decode_token(chosen_id);
    SampledStep {
        token_id: chosen_id,
        telemetry: TokenSampleTelemetry {
            token_id: chosen_id,
            text: token_text,
            probability: chosen_prob,
            entropy,
            top_candidates,
        },
    }
}

/// Applies a CTRL-style repetition penalty over the last 64 tokens.
/// Raw prefill logits used for WGSL/CPU parity are never modified.
fn apply_repetition_penalty(logits: &mut [f32], tokens: &[u32], penalty: f32) {
    if penalty <= 1.0 {
        return;
    }
    let start = tokens.len().saturating_sub(64);
    let mut seen = std::collections::HashSet::new();
    for &t in &tokens[start..] {
        if !seen.insert(t) {
            continue;
        }
        if let Some(l) = logits.get_mut(t as usize) {
            *l = if *l > 0.0 { *l / penalty } else { *l * penalty };
        }
    }
}

pub(super) struct SamplingParams<'a> {
    pub(super) prompt: &'a str,
    pub(super) tokens: usize,
    pub(super) temperature: f32,
    pub(super) top_k: usize,
    pub(super) top_p: f32,
    pub(super) repeat_penalty: f32,
    pub(super) seed: u64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_model_generation<F: FnMut(&str)>(
    model: &TransformerLm,
    params: &SamplingParams<'_>,
    mut session: Option<&mut GpuModelSession>,
    fallback_gpu: Option<&WgpuEngine>,
    compare_cpu: bool,
    tokenizer: &dyn Tokenizer,
    stop_sequence: Option<&str>,
    mut on_chunk: F,
) -> Result<SequenceRunOutcome, String> {
    let encode_prompt = |text: &str| -> Result<Vec<u32>, String> {
        let mut ids = tokenizer.encode_checked(text)?;
        if ids.is_empty() {
            ids.push(0);
        }
        Ok(ids)
    };
    let decode_one = |id: u32| -> String { tokenizer.decode(&[id]) };

    let prompt_tokens = encode_prompt(params.prompt)?;
    let mut cache = if session.is_none() || compare_cpu {
        Some(ModelKvCache::new(
            model.config.num_layers,
            model.config.max_seq_len,
            model.config.d_model,
        ))
    } else {
        None
    };
    let mut rng = SeededRng::new(params.seed);

    let prefill_start = Instant::now();
    let last_logits = if let Some(ref mut gpu_sess) = session {
        let gpu_logits =
            pollster::block_on(gpu_sess.prefill(&prompt_tokens)).map_err(|err| err.to_string())?;
        if compare_cpu {
            if let Some(ref mut cpu_cache) = cache {
                let mut cpu_logits = Vec::new();
                for (pos, &tok) in prompt_tokens.iter().enumerate() {
                    cpu_logits = model.forward_one_token(tok, pos, cpu_cache);
                }
                let max_diff = gpu_logits
                    .iter()
                    .zip(&cpu_logits)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                if !max_diff.is_finite() || max_diff > 1e-2 {
                    return Err(format!(
                        "GPU WGSL prefill diverged from CPU reference (max_abs_diff = {max_diff:.4e})"
                    ));
                }
            }
        }
        gpu_logits
    } else {
        let mut logits = vec![0.0; model.config.vocab_size];
        let c = cache
            .as_mut()
            .ok_or_else(|| "missing KV cache for non-session execution".to_string())?;
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            logits = if let Some(engine) = fallback_gpu {
                pollster::block_on(model.forward_one_token_gpu(tok, pos, c, engine))
                    .map_err(|err| err.to_string())?
            } else {
                model.forward_one_token(tok, pos, c)
            };
        }
        logits
    };
    let prefill_logits = last_logits.clone();
    let mut first_logits = last_logits.clone();
    apply_repetition_penalty(&mut first_logits, &prompt_tokens, params.repeat_penalty);
    let first_sample = sample_with_telemetry(
        &first_logits,
        params.temperature,
        params.top_k,
        params.top_p,
        &mut rng,
        &decode_one,
    );
    let ttft_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_per_sec = prompt_tokens.len() as f64 / (ttft_ms / 1000.0).max(1e-6);

    let mut generated_ids = Vec::with_capacity(params.tokens);
    let mut samples = Vec::with_capacity(params.tokens);
    let mut generated_text = String::new();
    let stop_seq = stop_sequence.filter(|s| !s.is_empty());
    let mut stop_reason = None;
    let mut hit_stop = false;
    if params.tokens > 0 {
        on_chunk(&first_sample.telemetry.text);
        if let Some(stop) = stop_seq {
            generated_text.push_str(&first_sample.telemetry.text);
            if generated_text.contains(stop) {
                hit_stop = true;
                stop_reason = Some(format!("stopped on {stop:?} after 1 token"));
            }
        }
        generated_ids.push(first_sample.token_id);
        samples.push(first_sample.telemetry);
    }

    let decode_start = Instant::now();
    if !hit_stop {
        for step in 1..params.tokens {
            let prev_tok = *generated_ids.last().unwrap_or(&0);
            let pos = prompt_tokens.len() + step - 1;
            let step_logits = if let Some(ref mut gpu_sess) = session {
                let gpu_logits = pollster::block_on(gpu_sess.decode_token(prev_tok))
                    .map_err(|err| err.to_string())?;
                if compare_cpu {
                    if let Some(ref mut cpu_cache) = cache {
                        let cpu_logits = model.forward_one_token(prev_tok, pos, cpu_cache);
                        let max_diff = gpu_logits
                            .iter()
                            .zip(&cpu_logits)
                            .map(|(g, c)| (g - c).abs())
                            .fold(0.0f32, f32::max);
                        if !max_diff.is_finite() || max_diff > 1e-2 {
                            return Err(format!(
                                "GPU decode step {step} diverged from CPU reference (max_abs_diff = {max_diff:.4e})"
                            ));
                        }
                    }
                }
                gpu_logits
            } else {
                let c = cache
                    .as_mut()
                    .ok_or_else(|| "missing KV cache for non-session execution".to_string())?;
                if let Some(engine) = fallback_gpu {
                    pollster::block_on(model.forward_one_token_gpu(prev_tok, pos, c, engine))
                        .map_err(|err| err.to_string())?
                } else {
                    model.forward_one_token(prev_tok, pos, c)
                }
            };
            let mut penalized = step_logits.clone();
            let recent: Vec<u32> = prompt_tokens
                .iter()
                .chain(generated_ids.iter())
                .copied()
                .collect();
            apply_repetition_penalty(&mut penalized, &recent, params.repeat_penalty);
            let sampled = sample_with_telemetry(
                &penalized,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut rng,
                &decode_one,
            );
            on_chunk(&sampled.telemetry.text);
            generated_ids.push(sampled.token_id);
            let emitted_text = sampled.telemetry.text.clone();
            samples.push(sampled.telemetry);
            if let Some(stop) = stop_seq {
                generated_text.push_str(&emitted_text);
                if generated_text.contains(stop) {
                    stop_reason = Some(format!(
                        "stopped on {stop:?} after {} tokens",
                        generated_ids.len()
                    ));
                    break;
                }
            }
        }
    }
    let decode_elapsed_secs = decode_start.elapsed().as_secs_f64();
    let decode_elapsed_ms = decode_elapsed_secs * 1000.0;
    let total_elapsed_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_ids.len().saturating_sub(1);
    let tpot_ms = if decode_steps > 0 {
        decode_elapsed_ms / decode_steps as f64
    } else {
        0.0
    };
    let tok_per_sec = if decode_steps > 0 && decode_elapsed_secs > 1e-6 {
        decode_steps as f64 / decode_elapsed_secs
    } else {
        generated_ids.len() as f64 / total_elapsed_secs
    };
    let mut full = prompt_tokens;
    full.extend_from_slice(&generated_ids);
    let text = tokenizer.decode(&full);

    Ok(SequenceRunOutcome {
        text,
        token_ids: generated_ids,
        prefill_logits,
        ttft_ms,
        prefill_tok_per_sec,
        tpot_ms,
        tok_per_sec,
        stop_reason,
        samples,
    })
}

pub(super) fn run_generation(launch: GenerationLaunch, tx: mpsc::Sender<UiEvent>) {
    if let Some(endpoint) = launch
        .worker_endpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if launch.image_path.is_some() {
            let _ = tx.send(UiEvent::Error(
                "Remote worker text offload does not support attached VLM images yet; switch Kernel Backend to local."
                    .into(),
            ));
            let _ = tx.send(UiEvent::GenerationFinished);
            return;
        }
        let endpoint_owned = endpoint.to_string();
        let result = (|| -> Result<(), String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("Failed creating Tokio runtime for remote inference: {e}"))?;
            let _ = tx.send(UiEvent::Generation(format!(
                "=== Remote Worker Generation ({endpoint_owned} | {}, seed {}) ===\nPrompt: {}\n\n",
                launch.checkpoint.display(),
                launch.seed,
                launch.prompt
            )));
            let params = zigma_core::inference::remote_llm::RemoteLlmParams {
                endpoint: endpoint_owned.clone(),
                model_or_checkpoint_path: launch.checkpoint.clone(),
                tokenizer_path: launch.tokenizer_path.clone(),
                prompt: launch.prompt.clone(),
                system_prompt: None,
                max_new_tokens: launch.tokens,
                temperature: launch.temperature,
                top_k: launch.top_k,
                top_p: launch.top_p,
                seed: launch.seed,
                stop_sequence: launch.stop_sequence.clone(),
                repeat_penalty: launch.repeat_penalty,
                adb_auto_stage: true,
            };
            let outcome = rt.block_on(
                zigma_core::inference::remote_llm::run_remote_llm_generation(
                    &params,
                    |status| {
                        let _ = tx.send(UiEvent::Generation(format!("[remote] {status}\n")));
                    },
                    |chunk| {
                        let _ = tx.send(UiEvent::Generation(chunk.to_string()));
                    },
                ),
            )?;
            let stop_note = outcome
                .stop_reason
                .as_deref()
                .map(|r| format!(" | {r}"))
                .unwrap_or_default();
            let _ = tx.send(UiEvent::Generation(format!(
                "\n\n[{} on {} ({}) | {} tok | TTFT {:.1} ms | {:.1} tok/s{stop_note}]\n",
                outcome.model_label,
                outcome.node_id,
                outcome.device_label,
                outcome.tokens_generated,
                outcome.ttft_ms,
                outcome.tok_per_sec
            )));
            if let Ok(db) = ZirconDb::open_default() {
                let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
                let _ = db.record_inference_benchmark(
                    &launch.checkpoint.display().to_string(),
                    0,
                    &format!("{} ({})", outcome.node_id, outcome.device_label),
                    &prompt_hash,
                    outcome.ttft_ms,
                    outcome.tok_per_sec,
                    0.0,
                );
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = tx.send(UiEvent::Error(format!("remote generation: {error}")));
        }
        let _ = tx.send(UiEvent::GenerationFinished);
        return;
    }

    if let Some(ref image_path) = launch.image_path {
        let started = Instant::now();
        let result = (|| -> Result<(), String> {
            if !image_path.is_file() {
                return Err(format!(
                    "Attached image not found: {}",
                    image_path.display()
                ));
            }
            let vision_dir = if let Some(ref explicit) = launch.vision_checkpoint {
                if !explicit.join("vision_meta.json").is_file() {
                    return Err(format!(
                        "Vision checkpoint directory {} is missing vision_meta.json",
                        explicit.display()
                    ));
                }
                explicit.clone()
            } else {
                let mut cands = vec![launch.checkpoint.join("vision")];
                if let Some(parent) = launch.checkpoint.parent() {
                    cands.push(parent.join("vision"));
                    if let Some(grand) = parent.parent() {
                        cands.push(grand.join("vision"));
                    }
                }
                cands.push(PathBuf::from("./checkpoints/vision"));
                cands
                    .into_iter()
                    .find(|d| d.join("vision_meta.json").is_file())
                    .ok_or_else(|| {
                        format!(
                            "Could not locate a vision checkpoint for {}; select a Vision Ckpt directory",
                            launch.checkpoint.display()
                        )
                    })?
            };

            let (vision_config, vision_weights, v_step, _) = load_vision_checkpoint(&vision_dir)?;
            let ckpt = CheckpointManager::load(&launch.checkpoint).map_err(|e| e.to_string())?;
            if vision_config.llm_d_model != ckpt.config.d_model {
                return Err(format!(
                    "Vision checkpoint llm_d_model ({}) does not match LLM d_model ({})",
                    vision_config.llm_d_model, ckpt.config.d_model
                ));
            }
            let ckpt_trainer = ckpt.resume.trainer.as_ref();
            let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                explicit_path: launch.tokenizer_path.as_deref(),
                explicit_strategy: None,
                checkpoint_path: Some(&launch.checkpoint),
                model_vocab_size: ckpt.config.vocab_size,
                checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
                checkpoint_tokenizer_sha256: ckpt_trainer
                    .and_then(|t| t.tokenizer_sha256.as_deref()),
            })?;
            let backend = if launch.custom { "wgpu" } else { "cpu" };
            let device = select_vision_device(backend)?;
            let _ = tx.send(UiEvent::Generation(format!(
                "=== Multimodal VLM Captioning (Vision step {v_step}, {}x{} image, {} patches) ===\nImage: {}\nPrompt: {}\n\nAnswer: ",
                vision_config.image_size,
                vision_config.image_size,
                vision_config.num_patches(),
                image_path.display(),
                launch.prompt
            )));
            let answer = generate_vision_caption(&VisionCaptionRequest {
                vision_config: &vision_config,
                vision_weights: &vision_weights,
                llm_config: &ckpt.config,
                llm_weights: &ckpt.weights,
                tokenizer: tokenizer.as_ref(),
                image_path,
                prompt: &launch.prompt,
                max_new_tokens: launch.tokens,
                device,
            })?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let _ = tx.send(UiEvent::Generation(format!(
                "{answer}\n\n[VLM completed in {elapsed_ms:.1} ms on {backend}]\n"
            )));
            Ok(())
        })();
        if let Err(err) = result {
            let _ = tx.send(UiEvent::Error(format!("multimodal generation: {err}")));
        }
        let _ = tx.send(UiEvent::GenerationFinished);
        return;
    }

    let is_candle_llm = launch
        .checkpoint
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
        });
    if is_candle_llm {
        let is_gguf = zigma_core::inference::gguf_loader::is_gguf_file(&launch.checkpoint);
        let engine_label = if is_gguf {
            "Candle GGUF Quantized LLM Engine"
        } else {
            "Candle Safetensors LLM Engine"
        };
        let result = (|| -> Result<(), String> {
            let _ = tx.send(UiEvent::Generation(format!(
                "=== Generation ({engine_label}: {}, seed {}) ===\nUser: {}\n\nAssistant: ",
                launch.checkpoint.display(),
                launch.seed,
                launch.prompt
            )));
            let llm_params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                model_path: launch.checkpoint.clone(),
                tokenizer_path: launch.tokenizer_path.clone(),
                prompt: launch.prompt.clone(),
                system_prompt: None,
                max_new_tokens: launch.tokens,
                temperature: launch.temperature,
                top_k: launch.top_k,
                top_p: launch.top_p,
                seed: launch.seed,
                stop_sequence: launch.stop_sequence.clone(),
                repeat_penalty: launch.repeat_penalty,
            };
            let outcome = zigma_core::inference::model_loader::run_safetensors_llm_generation(
                &llm_params,
                |chunk| {
                    let _ = tx.send(UiEvent::Generation(chunk.to_string()));
                },
            )?;
            let stop_note = outcome
                .stop_reason
                .as_deref()
                .map(|r| format!(" | {r}"))
                .unwrap_or_default();
            let _ = tx.send(UiEvent::Generation(format!(
                "\n\n[{} on {} | TTFT {:.1} ms ({:.0} tok/s prefill) | TPOT {:.2} ms/tok | {:.1} tok/s{stop_note}]\n",
                outcome.model_label,
                outcome.device_label,
                outcome.ttft_ms,
                outcome.prefill_tok_per_sec,
                outcome.tpot_ms,
                outcome.tok_per_sec
            )));
            let ui_samples: Vec<TokenSampleTelemetry> = outcome
                .samples
                .into_iter()
                .map(|s| TokenSampleTelemetry {
                    token_id: s.token_id,
                    text: s.text,
                    probability: s.probability,
                    entropy: s.entropy,
                    top_candidates: s.top_candidates,
                })
                .collect();
            let _ = tx.send(UiEvent::TokenSamples(ui_samples));
            if let Ok(db) = ZirconDb::open_default() {
                let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
                let _ = db.record_inference_benchmark(
                    &launch.checkpoint.display().to_string(),
                    0,
                    &outcome.device_label,
                    &prompt_hash,
                    outcome.ttft_ms,
                    outcome.tok_per_sec,
                    0.0,
                );
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = tx.send(UiEvent::Error(format!("generation: {error}")));
        }
        let _ = tx.send(UiEvent::GenerationFinished);
        return;
    }

    let result = (|| -> Result<(), String> {
        let (file_len, modified_ns) = file_stamp(&launch.checkpoint);
        let cache_mutex = INFERENCE_SESSION_CACHE.get_or_init(|| Mutex::new(None));
        let mut cached = cache_mutex
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
            .filter(|c| {
                c.checkpoint_path == launch.checkpoint
                    && c.file_len == file_len
                    && c.modified_ns == modified_ns
            });

        let mut state = match cached.take() {
            Some(existing) => existing,
            None => {
                let ckpt =
                    CheckpointManager::load(&launch.checkpoint).map_err(|e| e.to_string())?;
                let mut model = TransformerLm::new(ckpt.config);
                model.load_weights(&ckpt.weights);
                let ckpt_trainer = ckpt.resume.trainer.as_ref();
                CachedInferenceState {
                    checkpoint_path: launch.checkpoint.clone(),
                    file_len,
                    modified_ns,
                    gemm_tile: launch.kernel_tile,
                    checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.clone()),
                    checkpoint_tokenizer_sha256: ckpt_trainer
                        .and_then(|t| t.tokenizer_sha256.clone()),
                    model: Arc::new(model),
                    gpu: None,
                    session: None,
                }
            }
        };

        let mut fallback_gpu = None;
        if launch.custom {
            if let Some(gpu_arc) = state.gpu.as_mut() {
                if let Some(engine) = Arc::get_mut(gpu_arc) {
                    engine.gemm_tile = launch.kernel_tile;
                    engine.compare_kernels = launch.compare_kernels;
                }
            } else {
                let mut engine =
                    pollster::block_on(WgpuEngine::new()).map_err(|err| err.to_string())?;
                engine.gemm_tile = launch.kernel_tile;
                engine.compare_kernels = launch.compare_kernels;
                state.gpu = Some(Arc::new(engine));
            }
            if let Some(ref gpu) = state.gpu {
                let head_dim = state.model.config.d_model / state.model.config.num_heads.max(1);
                if head_dim <= 256 && head_dim.is_multiple_of(2) {
                    if state.session.is_none() || state.gemm_tile != launch.kernel_tile {
                        state.session = Some(
                            GpuModelSession::from_engine(gpu, &state.model, launch.kernel_tile)
                                .map_err(|e| e.to_string())?,
                        );
                        state.gemm_tile = launch.kernel_tile;
                    }
                } else {
                    fallback_gpu = Some(Arc::clone(gpu));
                }
            }
        }

        let actual_tile = state
            .session
            .as_ref()
            .map(|s| s.gemm_tile())
            .unwrap_or(launch.kernel_tile);
        let backend_banner = if let Some(gpu) = state.gpu.as_ref().filter(|_| launch.custom) {
            format!(
                "{} ({})",
                gpu.adapter_info.name,
                if launch.compare_kernels {
                    "unified custom WGSL + CPU parity check"
                } else {
                    "unified custom WGSL (single-submit GPU session)"
                }
            )
        } else {
            "CPU SIMD KV-cache".into()
        };

        let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: launch.tokenizer_path.as_deref(),
            explicit_strategy: None,
            checkpoint_path: Some(&launch.checkpoint),
            model_vocab_size: state.model.config.vocab_size,
            checkpoint_tokenizer_id: state.checkpoint_tokenizer_id.as_deref(),
            checkpoint_tokenizer_sha256: state.checkpoint_tokenizer_sha256.as_deref(),
        })?;

        let attn_info = state
            .session
            .as_ref()
            .filter(|_| launch.custom)
            .map(|s| format!(", Attn WG {}", s.attn_workgroup_size()))
            .unwrap_or_default();
        let _ = tx.send(UiEvent::Generation(format!(
            "=== Generation ({backend_banner}, GEMM tile {actual_tile}x{actual_tile}{attn_info}, seed {}) ===\n{}",
            launch.seed,
            launch.prompt
        )));

        let params = SamplingParams {
            prompt: &launch.prompt,
            tokens: launch.tokens,
            temperature: launch.temperature,
            top_k: launch.top_k,
            top_p: launch.top_p,
            repeat_penalty: launch.repeat_penalty,
            seed: launch.seed,
        };
        let active_session = if launch.custom {
            state.session.as_mut()
        } else {
            None
        };
        let outcome = execute_model_generation(
            &state.model,
            &params,
            active_session,
            fallback_gpu.as_deref(),
            launch.compare_kernels,
            tokenizer.as_ref(),
            launch.stop_sequence.as_deref(),
            |chunk| {
                let _ = tx.send(UiEvent::Generation(chunk.to_string()));
            },
        )?;

        let stop_note = outcome
            .stop_reason
            .as_deref()
            .map(|r| format!(" | {r}"))
            .unwrap_or_default();
        let _ = tx.send(UiEvent::Generation(format!(
            "\n\n[TTFT {:.1} ms ({:.0} tok/s prefill) | TPOT {:.2} ms/tok | {:.1} tok/s{stop_note}]\n",
            outcome.ttft_ms,
            outcome.prefill_tok_per_sec,
            outcome.tpot_ms,
            outcome.tok_per_sec
        )));
        if let Ok(db) = ZirconDb::open_default() {
            let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
            let backend_label = if let Some(g) = state.gpu.as_ref().filter(|_| launch.custom) {
                format!(
                    "{} (Unified WGSL {}x{})",
                    g.adapter_info.name, actual_tile, actual_tile
                )
            } else {
                "CPU SIMD KV-cache".into()
            };
            let _ = db.record_inference_benchmark(
                &launch.checkpoint.display().to_string(),
                if launch.custom { actual_tile } else { 0 },
                &backend_label,
                &prompt_hash,
                outcome.ttft_ms,
                outcome.tok_per_sec,
                0.0,
            );
        }
        let _ = tx.send(UiEvent::TokenSamples(outcome.samples));
        if let Ok(mut guard) = cache_mutex.lock() {
            *guard = Some(state);
        }
        Ok(())
    })();

    if let Err(error) = result {
        let _ = tx.send(UiEvent::Error(format!("generation: {error}")));
    }
    let _ = tx.send(UiEvent::GenerationFinished);
}

pub(super) fn run_arena_comparison(launch: ArenaLaunch, tx: mpsc::Sender<UiEvent>) {
    let result = (|| -> Result<ArenaComparisonReport, String> {
        let ckpt_a = CheckpointManager::load(&launch.checkpoint_a).map_err(|e| e.to_string())?;
        let mut model_a = TransformerLm::new(ckpt_a.config);
        model_a.load_weights(&ckpt_a.weights);

        let params = SamplingParams {
            prompt: &launch.prompt,
            tokens: launch.tokens,
            temperature: launch.temperature,
            top_k: launch.top_k,
            top_p: launch.top_p,
            repeat_penalty: launch.repeat_penalty,
            seed: launch.seed,
        };

        let ckpt_a_trainer = ckpt_a.resume.trainer.as_ref();
        let tok_a = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: launch.tokenizer_path.as_deref(),
            explicit_strategy: None,
            checkpoint_path: Some(&launch.checkpoint_a),
            model_vocab_size: model_a.config.vocab_size,
            checkpoint_tokenizer_id: ckpt_a_trainer.and_then(|t| t.tokenizer_id.as_deref()),
            checkpoint_tokenizer_sha256: ckpt_a_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
        })?;

        let (label_a, label_b, outcome_a, outcome_b) = if launch.mode == "checkpoint_a_vs_b" {
            let path_b = launch
                .checkpoint_b
                .as_ref()
                .ok_or_else(|| "Select Checkpoint B for A/B comparison".to_string())?;
            let ckpt_b = CheckpointManager::load(path_b).map_err(|e| e.to_string())?;
            let mut model_b = TransformerLm::new(ckpt_b.config);
            model_b.load_weights(&ckpt_b.weights);
            let ckpt_b_trainer = ckpt_b.resume.trainer.as_ref();
            let tok_b = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                explicit_path: launch.tokenizer_path.as_deref(),
                explicit_strategy: None,
                checkpoint_path: Some(path_b),
                model_vocab_size: model_b.config.vocab_size,
                checkpoint_tokenizer_id: ckpt_b_trainer.and_then(|t| t.tokenizer_id.as_deref()),
                checkpoint_tokenizer_sha256: ckpt_b_trainer
                    .and_then(|t| t.tokenizer_sha256.as_deref()),
            })?;
            let gpu_opt = pollster::block_on(WgpuEngine::new()).ok();
            let mut sess_a = gpu_opt
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 16).ok());
            let mut sess_b = gpu_opt
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_b, 16).ok());
            let fallback_a = if sess_a.is_none() {
                gpu_opt.as_ref()
            } else {
                None
            };
            let out_a = execute_model_generation(
                &model_a,
                &params,
                sess_a.as_mut(),
                fallback_a,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            let fallback_b = if sess_b.is_none() {
                gpu_opt.as_ref()
            } else {
                None
            };
            let out_b = execute_model_generation(
                &model_b,
                &params,
                sess_b.as_mut(),
                fallback_b,
                false,
                tok_b.as_ref(),
                None,
                |_| {},
            )?;
            (
                format!("Ckpt A (step {})", ckpt_a.step),
                format!("Ckpt B (step {})", ckpt_b.step),
                out_a,
                out_b,
            )
        } else {
            let gpu = pollster::block_on(WgpuEngine::new()).ok();
            let mut sess_16 = gpu
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 16).ok());
            let mut sess_32 = gpu
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 32).ok());
            let label_a = if let Some(ref s) = sess_16 {
                format!(
                    "WGSL Session (GEMM {}x{}, Attn WG {})",
                    s.gemm_tile(),
                    s.gemm_tile(),
                    s.attn_workgroup_size()
                )
            } else if gpu.is_some() {
                "WGSL Fallback (GEMM 16x16)".into()
            } else {
                "CPU SIMD KV-cache".into()
            };
            let label_b = if let Some(ref s) = sess_32 {
                format!(
                    "WGSL Session (GEMM {}x{}, Attn WG {})",
                    s.gemm_tile(),
                    s.gemm_tile(),
                    s.attn_workgroup_size()
                )
            } else if gpu.is_some() {
                "WGSL Fallback (GEMM 32x32)".into()
            } else {
                "CPU SIMD KV-cache".into()
            };
            let fallback_16 = if sess_16.is_none() {
                gpu.as_ref()
            } else {
                None
            };
            let out_a = execute_model_generation(
                &model_a,
                &params,
                sess_16.as_mut(),
                fallback_16,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            let fallback_32 = if sess_32.is_none() {
                gpu.as_ref()
            } else {
                None
            };
            let out_b = execute_model_generation(
                &model_a,
                &params,
                sess_32.as_mut(),
                fallback_32,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            (label_a, label_b, out_a, out_b)
        };

        let logit_max_abs_diff = if outcome_a.prefill_logits.len() == outcome_b.prefill_logits.len()
        {
            outcome_a
                .prefill_logits
                .iter()
                .zip(&outcome_b.prefill_logits)
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0.0f64, f64::max)
        } else {
            f64::NAN
        };

        let paired = outcome_a
            .token_ids
            .len()
            .min(outcome_b.token_ids.len())
            .max(1);
        let matches = outcome_a
            .token_ids
            .iter()
            .zip(&outcome_b.token_ids)
            .filter(|(a, b)| a == b)
            .count();
        let exact_token_match_pct = (matches as f64 / paired as f64) * 100.0;

        Ok(ArenaComparisonReport {
            label_a,
            label_b,
            output_a: outcome_a.text,
            output_b: outcome_b.text,
            ttft_ms_a: outcome_a.ttft_ms,
            ttft_ms_b: outcome_b.ttft_ms,
            tpot_ms_a: outcome_a.tpot_ms,
            tpot_ms_b: outcome_b.tpot_ms,
            tok_per_sec_a: outcome_a.tok_per_sec,
            tok_per_sec_b: outcome_b.tok_per_sec,
            logit_max_abs_diff,
            exact_token_match_pct,
            tokens_a: outcome_a.samples,
            tokens_b: outcome_b.samples,
        })
    })();

    match result {
        Ok(report) => {
            if let Ok(db) = ZirconDb::open_default() {
                let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
                let _ = db.record_inference_benchmark(
                    &launch.checkpoint_a.display().to_string(),
                    if launch.mode == "tile_16_vs_32" {
                        32
                    } else {
                        16
                    },
                    &format!("{} vs {}", report.label_a, report.label_b),
                    &prompt_hash,
                    report.ttft_ms_b,
                    report.tok_per_sec_b,
                    if report.logit_max_abs_diff.is_finite() {
                        report.logit_max_abs_diff
                    } else {
                        0.0
                    },
                );
            }
            let _ = tx.send(UiEvent::ArenaReport(Box::new(report)));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("A/B Arena: {error}")));
        }
    }
    let _ = tx.send(UiEvent::GenerationFinished);
}
