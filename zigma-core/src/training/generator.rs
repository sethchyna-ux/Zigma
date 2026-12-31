use crate::compute::{GpuModelSession, WgpuComputeError, WgpuEngine};
use crate::training::kv_cache::ModelKvCache;
use crate::training::model::{TransformerConfig, TransformerLm};
use crate::training::tokenizer::Tokenizer;
use rand::RngExt;

/// Sampling strategy and constraint configuration for autoregressive generation.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to sample
    pub max_new_tokens: usize,
    /// Sampling temperature (lower = more deterministic, 0.0 = greedy argmax)
    pub temperature: f32,
    /// Restrict candidate set to top-k highest logits (0 = disabled)
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold (1.0 = disabled)
    pub top_p: f32,
    /// CTRL-style repetition penalty applied to recent tokens (1.0 = disabled)
    pub repeat_penalty: f32,
    /// Number of recent tokens considered by repetition penalty (0 = disabled)
    pub repeat_last_n: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 50,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
        }
    }
}

/// Autoregressive text generator wrapping a TransformerLm model.
pub struct TextGenerator<'a> {
    model: &'a TransformerLm,
}

impl<'a> TextGenerator<'a> {
    pub fn new(model: &'a TransformerLm) -> Self {
        Self { model }
    }

    /// Generates next tokens given an initial input prompt string using byte-level encoding.
    pub fn generate_from_text(&self, prompt: &str, config: &GenerationConfig) -> String {
        let input_tokens: Vec<u32> = prompt.as_bytes().iter().map(|&b| b as u32).collect();
        let generated_tokens = self.generate_tokens(&input_tokens, config);
        let byte_vec: Vec<u8> = generated_tokens.iter().map(|&t| (t & 0xFF) as u8).collect();
        String::from_utf8_lossy(&byte_vec).to_string()
    }

    /// Generates next tokens given an initial input prompt string using a specified Tokenizer implementation.
    pub fn generate_with_tokenizer<T: Tokenizer + ?Sized>(
        &self,
        prompt: &str,
        tokenizer: &T,
        config: &GenerationConfig,
    ) -> String {
        let input_tokens = tokenizer.encode(prompt);
        let generated_tokens = self.generate_tokens_kv(&input_tokens, config);
        tokenizer.decode(&generated_tokens)
    }

    /// Memory-bounded autoregressive generation using a single-layer streaming
    /// `PagedTransformerExecutor` and sequential KV-cache (avoiding full-model
    /// residency and quadratic recomputation) while strictly rejecting out-of-range tokens.
    pub fn generate_tokens_paged_from_store(
        config: &TransformerConfig,
        store: &crate::compute::PagedTensorStore,
        prompt_tokens: &[u32],
        gen_config: &GenerationConfig,
    ) -> Result<Vec<u32>, String> {
        let mut tokens = if prompt_tokens.is_empty() {
            vec![0]
        } else {
            prompt_tokens.to_vec()
        };
        let window_start = tokens.len().saturating_sub(config.max_seq_len);
        let mut executor =
            crate::training::model::PagedTransformerExecutor::new(config.clone(), store)?;
        let mut last_logits = executor.prefill(&tokens[window_start..])?;
        for step in 0..gen_config.max_new_tokens {
            let next = Self::sample_next_token_with_history(&last_logits, &tokens, gen_config);
            tokens.push(next);
            if step + 1 < gen_config.max_new_tokens {
                last_logits = executor.decode_one_token(next)?;
            }
        }
        Ok(tokens)
    }

    /// Backwards-compatible wrapper delegating to `generate_tokens_paged_from_store`.
    pub fn generate_tokens_paged(
        model: &mut TransformerLm,
        store: &crate::compute::PagedTensorStore,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>, String> {
        Self::generate_tokens_paged_from_store(&model.config, store, prompt_tokens, config)
    }

    /// KV-cache generation with dynamic runtime LoRA evaluation on CPU.
    pub fn generate_tokens_with_runtime_lora(
        &self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
        runtime_patches: &[crate::compute::LoraPatch],
    ) -> Result<Vec<u32>, String> {
        let mut tokens = if prompt_tokens.is_empty() {
            vec![0]
        } else {
            prompt_tokens.to_vec()
        };
        let prefill_len = tokens.len();
        let mut cache = ModelKvCache::new(
            self.model.config.num_layers,
            self.model.config.max_seq_len,
            self.model.config.d_model,
        );
        let mut last_logits = vec![0.0; self.model.config.vocab_size];
        for (pos, &tok) in tokens.iter().enumerate() {
            last_logits = self.model.forward_one_token_with_runtime_lora(
                tok,
                pos,
                &mut cache,
                runtime_patches,
            )?;
        }
        for step in 0..config.max_new_tokens {
            let next_tok = Self::sample_next_token_with_history(&last_logits, &tokens, config);
            tokens.push(next_tok);
            if step + 1 < config.max_new_tokens {
                let pos = prefill_len + step;
                last_logits = self.model.forward_one_token_with_runtime_lora(
                    next_tok,
                    pos,
                    &mut cache,
                    runtime_patches,
                )?;
            }
        }
        Ok(tokens)
    }

    /// Full-context CPU generation using row-sharded Transformer projections.
    pub fn generate_tokens_row_parallel(
        model: &TransformerLm,
        shard_fractions: &[f64],
        prompt_tokens: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>, String> {
        let mut tokens = if prompt_tokens.is_empty() {
            vec![0]
        } else {
            prompt_tokens.to_vec()
        };
        for _ in 0..config.max_new_tokens {
            let window_start = tokens.len().saturating_sub(model.config.max_seq_len);
            let logits = model
                .forward_row_parallel(&tokens[window_start..], shard_fractions)
                .map_err(|error| error.to_string())?;
            let seq_len = tokens.len().saturating_sub(window_start);
            let offset = (seq_len - 1) * model.config.vocab_size;
            let next = Self::sample_next_token_with_history(
                &logits[offset..offset + model.config.vocab_size],
                &tokens,
                config,
            );
            tokens.push(next);
        }
        Ok(tokens)
    }

    /// Generates next tokens using an active KV-cache on the CPU.
    pub fn generate_with_tokenizer_kv<T: Tokenizer + ?Sized>(
        &self,
        prompt: &str,
        tokenizer: &T,
        config: &GenerationConfig,
    ) -> String {
        let input_tokens = tokenizer.encode(prompt);
        let generated_tokens = self.generate_tokens_kv(&input_tokens, config);
        tokenizer.decode(&generated_tokens)
    }

    /// CPU KV-cache generation with a callback invoked after every sampled
    /// token. The callback is deliberately synchronous so callers can stream
    /// decoded chunks without introducing a runtime dependency into the core
    /// generator.
    pub fn generate_with_tokenizer_kv_streaming<T: Tokenizer + ?Sized, F: FnMut(u32)>(
        &self,
        prompt: &str,
        tokenizer: &T,
        config: &GenerationConfig,
        on_token: F,
    ) -> String {
        let input_tokens = tokenizer.encode(prompt);
        let generated_tokens = self.generate_tokens_kv_streaming(&input_tokens, config, on_token);
        tokenizer.decode(&generated_tokens)
    }

    /// Generates next tokens using hardware GPU acceleration (WgpuEngine) and an active KV-cache.
    pub async fn generate_with_tokenizer_kv_gpu<T: Tokenizer + ?Sized>(
        &self,
        prompt: &str,
        tokenizer: &T,
        config: &GenerationConfig,
        gpu: &WgpuEngine,
    ) -> Result<String, WgpuComputeError> {
        let input_tokens = tokenizer.encode(prompt);
        let generated_tokens = self
            .generate_tokens_kv_gpu(&input_tokens, config, gpu)
            .await?;
        Ok(tokenizer.decode(&generated_tokens))
    }

    /// GPU KV-cache generation with a callback after each sampled token.
    pub async fn generate_with_tokenizer_kv_gpu_streaming<T: Tokenizer + ?Sized, F: FnMut(u32)>(
        &self,
        prompt: &str,
        tokenizer: &T,
        config: &GenerationConfig,
        gpu: &WgpuEngine,
        on_token: F,
    ) -> Result<String, WgpuComputeError> {
        let input_tokens = tokenizer.encode(prompt);
        let generated_tokens = self
            .generate_tokens_kv_gpu_streaming(&input_tokens, config, gpu, on_token)
            .await?;
        Ok(tokenizer.decode(&generated_tokens))
    }

    /// Autoregressive token sampling loop with KV-cache on CPU.
    /// Prefills the prompt and samples new tokens sequentially in O(1) FFN time.
    pub fn generate_tokens_kv(&self, prompt_tokens: &[u32], config: &GenerationConfig) -> Vec<u32> {
        self.generate_tokens_kv_streaming(prompt_tokens, config, |_| {})
    }

    /// KV-cache generation primitive with a callback for each sampled token.
    pub fn generate_tokens_kv_streaming<F: FnMut(u32)>(
        &self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
        mut on_token: F,
    ) -> Vec<u32> {
        let mut tokens = prompt_tokens.to_vec();
        if tokens.is_empty() {
            tokens.push(0);
        }
        let prefill_len = tokens.len();

        let mut cache = ModelKvCache::new(
            self.model.config.num_layers,
            self.model.config.max_seq_len,
            self.model.config.d_model,
        );

        // 1. Prefill phase: feed prompt tokens into KV cache
        let mut last_logits = vec![0.0; self.model.config.vocab_size];
        for (i, &tok) in tokens.iter().enumerate() {
            last_logits = self.model.forward_one_token(tok, i, &mut cache);
        }

        // 2. Autoregressive decode phase: sample and append new tokens
        for step in 0..config.max_new_tokens {
            let next_tok = Self::sample_next_token_with_history(&last_logits, &tokens, config);
            tokens.push(next_tok);
            on_token(next_tok);

            if step + 1 < config.max_new_tokens {
                let pos = prefill_len + step;
                last_logits = self.model.forward_one_token(next_tok, pos, &mut cache);
            }
        }

        tokens
    }

    /// Autoregressive token sampling loop with GPU hardware acceleration (WgpuEngine) and KV-cache.
    pub async fn generate_tokens_kv_gpu(
        &self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
        gpu: &WgpuEngine,
    ) -> Result<Vec<u32>, WgpuComputeError> {
        self.generate_tokens_kv_gpu_streaming(prompt_tokens, config, gpu, |_| {})
            .await
    }

    /// GPU KV-cache generation primitive using a persistent `GpuModelSession`
    /// (batched prefill in 1 submission + single-encoder decode per token).
    pub async fn generate_tokens_session_streaming<F: FnMut(u32)>(
        &self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
        session: &mut GpuModelSession,
        mut on_token: F,
    ) -> Result<Vec<u32>, WgpuComputeError> {
        let mut tokens = prompt_tokens.to_vec();
        if tokens.is_empty() {
            tokens.push(0);
        }

        let mut last_logits = session.prefill(&tokens).await?;
        for step in 0..config.max_new_tokens {
            let next_tok = Self::sample_next_token_with_history(&last_logits, &tokens, config);
            tokens.push(next_tok);
            on_token(next_tok);

            if step + 1 < config.max_new_tokens {
                last_logits = session.decode_token(next_tok).await?;
            }
        }

        Ok(tokens)
    }

    /// GPU KV-cache generation primitive with a callback for each sampled token.
    pub async fn generate_tokens_kv_gpu_streaming<F: FnMut(u32)>(
        &self,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
        gpu: &WgpuEngine,
        mut on_token: F,
    ) -> Result<Vec<u32>, WgpuComputeError> {
        let head_dim = self.model.config.d_model / self.model.config.num_heads.max(1);
        if !gpu.compare_kernels && head_dim <= 256 && head_dim.is_multiple_of(2) {
            match GpuModelSession::from_engine(gpu, self.model, gpu.gemm_tile) {
                Ok(mut session) => {
                    return self
                        .generate_tokens_session_streaming(
                            prompt_tokens,
                            config,
                            &mut session,
                            on_token,
                        )
                        .await;
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Persistent GpuModelSession initialization failed; falling back to per-token GPU KV-cache path"
                    );
                }
            }
        }

        let mut tokens = prompt_tokens.to_vec();
        if tokens.is_empty() {
            tokens.push(0);
        }
        let prefill_len = tokens.len();

        let mut cache = ModelKvCache::new(
            self.model.config.num_layers,
            self.model.config.max_seq_len,
            self.model.config.d_model,
        );

        // 1. Prefill phase: feed prompt tokens into KV cache on GPU
        let mut last_logits = vec![0.0; self.model.config.vocab_size];
        for (i, &tok) in tokens.iter().enumerate() {
            last_logits = self
                .model
                .forward_one_token_gpu(tok, i, &mut cache, gpu)
                .await?;
        }

        // 2. Autoregressive decode phase: sample and append new tokens on GPU
        for step in 0..config.max_new_tokens {
            let next_tok = Self::sample_next_token_with_history(&last_logits, &tokens, config);
            tokens.push(next_tok);
            on_token(next_tok);

            if step + 1 < config.max_new_tokens {
                let pos = prefill_len + step;
                last_logits = self
                    .model
                    .forward_one_token_gpu(next_tok, pos, &mut cache, gpu)
                    .await?;
            }
        }

        Ok(tokens)
    }

    /// Autoregressive token sampling loop without KV cache (full sequence recomputation).
    pub fn generate_tokens(&self, prompt_tokens: &[u32], config: &GenerationConfig) -> Vec<u32> {
        let mut tokens = prompt_tokens.to_vec();
        if tokens.is_empty() {
            tokens.push(0);
        }

        let max_seq_len = self.model.config.max_seq_len;
        let vocab_size = self.model.config.vocab_size;

        for _ in 0..config.max_new_tokens {
            // Sliding context window if sequence length exceeds maximum context window
            let window_start = tokens.len().saturating_sub(max_seq_len);
            let context_window = &tokens[window_start..];
            let seq_len = context_window.len();

            let logits = self.model.forward(context_window);

            // Slice logits corresponding to the final token in the sequence
            let last_token_offset = (seq_len - 1) * vocab_size;
            let last_token_logits = &logits[last_token_offset..last_token_offset + vocab_size];

            let next_tok = Self::sample_next_token_with_history(last_token_logits, &tokens, config);
            tokens.push(next_tok);
        }

        tokens
    }

    /// Applies a CTRL-style repetition penalty in-place over the last `last_n` unique tokens.
    pub fn apply_repetition_penalty(
        logits: &mut [f32],
        recent_tokens: &[u32],
        penalty: f32,
        last_n: usize,
    ) {
        if !penalty.is_finite() || penalty <= 1.0 || last_n == 0 || recent_tokens.is_empty() {
            return;
        }
        let start = recent_tokens.len().saturating_sub(last_n);
        let mut seen = std::collections::HashSet::new();
        for &tok in &recent_tokens[start..] {
            if !seen.insert(tok) {
                continue;
            }
            if let Some(logit) = logits.get_mut(tok as usize) {
                if *logit > 0.0 {
                    *logit /= penalty;
                } else {
                    *logit *= penalty;
                }
            }
        }
    }

    /// Samples a single token from a logit distribution according to temperature, top-k, and top-p.
    pub fn sample_next_token(logits: &[f32], config: &GenerationConfig) -> u32 {
        Self::sample_next_token_with_history(logits, &[], config)
    }

    /// Samples a single token after applying repetition penalty over `recent_tokens`.
    pub fn sample_next_token_with_history(
        logits: &[f32],
        recent_tokens: &[u32],
        config: &GenerationConfig,
    ) -> u32 {
        let penalized;
        let logits = if config.repeat_penalty.is_finite()
            && config.repeat_penalty > 1.0
            && config.repeat_last_n > 0
            && !recent_tokens.is_empty()
        {
            let mut copy = logits.to_vec();
            Self::apply_repetition_penalty(
                &mut copy,
                recent_tokens,
                config.repeat_penalty,
                config.repeat_last_n,
            );
            penalized = copy;
            penalized.as_slice()
        } else {
            logits
        };

        let vocab_size = logits.len();
        if vocab_size == 0 {
            return 0;
        }

        // Greedy argmax when temperature is near zero
        if config.temperature <= 0.001 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
        }

        // 1. Temperature scaling
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / config.temperature))
            .collect();

        // 2. Sort descending
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // 3. Top-K filtering
        if config.top_k > 0 && config.top_k < candidates.len() {
            candidates.truncate(config.top_k);
        }

        // 4. Softmax computation
        let max_logit = candidates[0].1;
        let mut sum_exp = 0.0f32;
        for (_, logit) in candidates.iter_mut() {
            *logit = (*logit - max_logit).exp();
            sum_exp += *logit;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for (_, prob) in candidates.iter_mut() {
            *prob *= inv_sum;
        }

        // 5. Top-P (Nucleus) filtering
        if config.top_p < 1.0 && config.top_p > 0.0 {
            let mut cumulative = 0.0f32;
            let mut cutoff_idx = candidates.len();
            for (idx, (_, prob)) in candidates.iter().enumerate() {
                cumulative += *prob;
                if cumulative >= config.top_p {
                    cutoff_idx = idx + 1;
                    break;
                }
            }
            candidates.truncate(cutoff_idx);

            // Renormalize probabilities after truncation
            let sub_sum: f32 = candidates.iter().map(|(_, p)| p).sum();
            if sub_sum > 0.0 {
                let inv_sub_sum = 1.0 / sub_sum;
                for (_, prob) in candidates.iter_mut() {
                    *prob *= inv_sub_sum;
                }
            }
        }

        // 6. Categorical multinomial draw
        let mut rng = rand::rng();
        let mut r: f32 = rng.random_range(0.0..1.0);
        let mut selected = candidates[0].0 as u32;

        for &(token, prob) in &candidates {
            if r <= prob {
                selected = token as u32;
                break;
            }
            r -= prob;
        }

        selected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::TransformerConfig;

    #[test]
    fn test_greedy_sample_picks_maximum_logit() {
        let logits = vec![1.2, 5.8, 3.1, 0.4];
        let cfg = GenerationConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let token = TextGenerator::sample_next_token(&logits, &cfg);
        assert_eq!(token, 1);
    }

    #[test]
    fn test_top_k_constrains_candidates() {
        let logits = vec![10.0, 9.0, 1.0, 0.5];
        let cfg = GenerationConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            max_new_tokens: 1,
            ..Default::default()
        };
        // Top 2 are indices 0 and 1
        for _ in 0..10 {
            let token = TextGenerator::sample_next_token(&logits, &cfg);
            assert!(token == 0 || token == 1);
        }
    }

    #[test]
    fn test_autoregressive_text_generation_end_to_end() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 256;
        let model = TransformerLm::new(model_cfg);

        let generator = TextGenerator::new(&model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 20,
            temperature: 0.0, // deterministic greedy
            ..Default::default()
        };

        let tokens = generator.generate_tokens(&[1, 2, 3], &gen_cfg);
        assert_eq!(tokens.len(), 3 + 20);

        let kv_tokens = generator.generate_tokens_kv(&[1, 2, 3], &gen_cfg);
        assert_eq!(kv_tokens.len(), 3 + 20);
        let mut streamed = Vec::new();
        let streamed_tokens =
            generator
                .generate_tokens_kv_streaming(&[1, 2, 3], &gen_cfg, |token| streamed.push(token));
        assert_eq!(streamed_tokens, kv_tokens);
        assert_eq!(streamed.len(), 20);

        let result = generator.generate_from_text("Zigma", &gen_cfg);
        assert!(result.starts_with("Zigma"));
    }

    #[test]
    fn test_paged_generation_uses_verified_store() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 256;
        let mut model = TransformerLm::new_seeded(model_cfg, 3);
        let root = std::env::temp_dir().join(format!(
            "zigma-paged-generation-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = model.materialize_paged_weights(&root, 4096).unwrap();
        let tokens = TextGenerator::generate_tokens_paged(
            &mut model,
            &store,
            &[1, 2, 3],
            &GenerationConfig {
                max_new_tokens: 3,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tokens.len(), 6);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_row_parallel_generation() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 256;
        let model = TransformerLm::new_seeded(model_cfg, 5);
        let tokens = TextGenerator::generate_tokens_row_parallel(
            &model,
            &[0.5, 0.5],
            &[1, 2, 3],
            &GenerationConfig {
                max_new_tokens: 3,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tokens.len(), 6);
    }

    #[tokio::test]
    #[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
    async fn test_kv_cache_gpu_generation_matches_cpu() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 256;
        let model = TransformerLm::new_seeded(model_cfg, 17);

        let generator = TextGenerator::new(&model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 10,
            temperature: 0.0,
            ..Default::default()
        };

        let mut gpu = WgpuEngine::new()
            .await
            .expect("hardware WGPU adapter required");
        gpu.compare_kernels = true;
        let cpu_tokens = generator.generate_tokens_kv(&[65, 66], &gen_cfg);
        let gpu_tokens = generator
            .generate_tokens_kv_gpu(&[65, 66], &gen_cfg, &gpu)
            .await
            .expect("GPU KV-cache generation failed");
        assert_eq!(gpu_tokens, cpu_tokens);
    }

    #[test]
    fn test_empty_prompt_kv_matches_full_recomputation_without_duplicate_pos_zero() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 64;
        let model = TransformerLm::new_seeded(model_cfg, 11);
        let generator = TextGenerator::new(&model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        let full = generator.generate_tokens(&[], &gen_cfg);
        let kv = generator.generate_tokens_kv(&[], &gen_cfg);
        assert_eq!(kv, full);
        assert_eq!(kv.len(), 5);
    }

    #[test]
    fn paged_store_generation_matches_resident_kv_and_rejects_oob_tokens() {
        let mut model_cfg = TransformerConfig::micro_config();
        model_cfg.vocab_size = 128;
        let model = TransformerLm::new_seeded(model_cfg.clone(), 41);
        let generator = TextGenerator::new(&model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            ..Default::default()
        };
        let prompt = [3u32, 9, 21, 5];
        let resident = generator.generate_tokens_kv(&prompt, &gen_cfg);

        let root = std::env::temp_dir().join(format!(
            "zigma-paged-kv-gen-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = model.materialize_paged_weights(&root, 4096).unwrap();
        let paged =
            TextGenerator::generate_tokens_paged_from_store(&model_cfg, &store, &prompt, &gen_cfg)
                .unwrap();
        assert_eq!(paged, resident);

        let oob = [model_cfg.vocab_size as u32];
        assert!(TextGenerator::generate_tokens_paged_from_store(
            &model_cfg, &store, &oob, &gen_cfg
        )
        .is_err());

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn runtime_lora_generation_matches_static_lora_generation() {
        let cfg = TransformerConfig::micro_config();
        let base = TransformerLm::new_seeded(cfg.clone(), 53);
        let patch = crate::compute::LoraPatch {
            tensor_name: "layer_0.attn.w_q".into(),
            input_dim: cfg.d_model,
            output_dim: cfg.d_model,
            rank: 2,
            a: (0..cfg.d_model * 2)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
                .collect(),
            b: (0..2 * cfg.d_model)
                .map(|i| ((i % 5) as f32 - 2.0) * 0.04)
                .collect(),
            scale: 1.0,
        };
        let mut static_model = base.clone();
        static_model
            .apply_lora_patches(std::slice::from_ref(&patch))
            .unwrap();

        let gen_cfg = GenerationConfig {
            max_new_tokens: 5,
            temperature: 0.0,
            ..Default::default()
        };
        let prompt = [2u32, 8, 14];
        let static_tokens = TextGenerator::new(&static_model).generate_tokens_kv(&prompt, &gen_cfg);
        let runtime_tokens = TextGenerator::new(&base)
            .generate_tokens_with_runtime_lora(&prompt, &gen_cfg, &[patch])
            .unwrap();
        assert_eq!(runtime_tokens, static_tokens);
    }

    #[test]
    fn repetition_penalty_breaks_greedy_loop_and_respects_window() {
        let logits = vec![2.0, 1.8, -1.0, 0.5];
        let cfg = GenerationConfig {
            temperature: 0.0,
            repeat_penalty: 1.5,
            repeat_last_n: 2,
            ..Default::default()
        };
        // Without history, token 0 wins (2.0 > 1.8).
        assert_eq!(
            TextGenerator::sample_next_token_with_history(&logits, &[], &cfg),
            0
        );
        // With token 0 in the last 2 tokens, its logit drops to 2.0 / 1.5 = 1.333 < 1.8, so token 1 wins.
        assert_eq!(
            TextGenerator::sample_next_token_with_history(&logits, &[3, 0], &cfg),
            1
        );
        // If token 0 fell outside the repeat_last_n=2 window, it is no longer penalized.
        assert_eq!(
            TextGenerator::sample_next_token_with_history(&logits, &[0, 2, 3], &cfg),
            0
        );

        let mut neg_test = vec![-2.0, 1.0];
        TextGenerator::apply_repetition_penalty(&mut neg_test, &[0, 0], 1.5, 4);
        assert!((neg_test[0] - (-3.0)).abs() < 1e-6);
    }
}
