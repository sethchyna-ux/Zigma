//! Differentiable implementation of the inference architecture. No custom GPU
//! operations enter this graph without a corresponding backward implementation.
use super::model::TransformerConfig;
use super::trainer::TrainerConfig;
use burn::tensor::{activation, DType, Device, Int, Tensor, TensorData};
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StaticLayerCacheKey {
    batch_size: usize,
    seq: usize,
    prefix_len: usize,
    vlm_grid: Option<usize>,
}

struct CachedLayerTables {
    cos: Tensor<4>,
    sin: Tensor<4>,
    mask: Tensor<4>,
}

/// Estimates whether gradient checkpointing should be enabled for a training stage
/// based on sequence length, layer count, LM-head inclusion, and available VRAM.
pub fn should_enable_gradient_checkpointing(
    config: &TransformerConfig,
    layer_count: usize,
    include_head: bool,
    free_vram_mib: Option<u64>,
) -> bool {
    let seq = config.max_seq_len.max(1) as u64;
    let dm = config.d_model.max(1) as u64;
    let dff = config.d_ff.max(1) as u64;
    let heads = config.num_heads.max(1) as u64;
    let layers = layer_count.max(1) as u64;

    // Conservative FP32 activation estimate per layer: Q/K/V/O + attn scores + MLP gate/up/hidden
    let per_layer_bytes = (6 * seq * dm + 3 * seq * dff + 2 * heads * seq * seq) * 4;
    let head_bytes = if include_head {
        (seq * config.vocab_size as u64).min(CHUNKED_LOGITS_MAX_ELEMENTS as u64) * 4 * 2
    } else {
        0
    };
    let est_act_mib = (layers.saturating_mul(per_layer_bytes) + head_bytes) / (1024 * 1024);

    match free_vram_mib {
        Some(free_mib) => est_act_mib.saturating_mul(2) > free_mib,
        // Without an explicit VRAM cap (e.g. 16 GiB+ Apple Silicon unified memory),
        // disable checkpointing on backbone-only stages when activations stay under 4 GiB.
        None => include_head || est_act_mib > 4096,
    }
}

pub type Weights = HashMap<String, Vec<f32>>;
pub type HeadBackwardOutput = (Tensor<1>, Option<Tensor<2>>, HashMap<String, Tensor<2>>);
pub const IGNORE_INDEX: i64 = -100;
/// Maximum FP32 logits elements (`chunk_tokens * vocab_size`) materialized at once
/// (~32 MiB in FP32) before switching to token-chunked LM-head + cross-entropy.
const CHUNKED_LOGITS_MAX_ELEMENTS: usize = 8_000_000;

pub struct DifferentiableModel {
    pub config: TransformerConfig,
    pub device: Device,
    pub params: HashMap<String, Tensor<2>>,
    /// Enables FP16 mixed-precision linear matmuls (master weights, norms, softmax,
    /// and AdamW moments remain FP32). Intended for Apple Silicon Metal (2x FP16 ALU).
    pub amp_fp16: bool,
    static_cache: Mutex<HashMap<StaticLayerCacheKey, CachedLayerTables>>,
}

pub fn values<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, String> {
    t.try_into_data()
        .map_err(|e| format!("Tensor execution/readback failed: {e}"))?
        .try_to_vec::<f32>()
        .map_err(|e| format!("Expected FP32 tensor data: {e}"))
}

impl DifferentiableModel {
    pub fn new(
        config: &TransformerConfig,
        weights: &Weights,
        device: Device,
    ) -> Result<Self, String> {
        Self::new_for_stage(config, weights, device, 0..config.num_layers, true, true)
    }

    pub fn new_for_stage(
        config: &TransformerConfig,
        weights: &Weights,
        device: Device,
        layer_range: std::ops::Range<usize>,
        include_embeddings: bool,
        include_head: bool,
    ) -> Result<Self, String> {
        Self::new_for_stage_with_checkpointing(
            config,
            weights,
            device,
            layer_range,
            include_embeddings,
            include_head,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_for_stage_with_checkpointing(
        config: &TransformerConfig,
        weights: &Weights,
        device: Device,
        layer_range: std::ops::Range<usize>,
        include_embeddings: bool,
        include_head: bool,
        gradient_checkpointing: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        let device = if gradient_checkpointing {
            device.autodiff().gradient_checkpointing()
        } else {
            device.autodiff()
        };
        let mut params = HashMap::new();
        for (name, data) in weights {
            let (rows, cols, keep) = if name == "token_embeddings" {
                (config.vocab_size, config.d_model, include_embeddings)
            } else if name == "lm_head" {
                (config.d_model, config.vocab_size, include_head)
            } else if name == "final_norm.gamma" {
                (1, config.d_model, include_head)
            } else if let Some(layer) = name.strip_prefix("layer_") {
                let (number, suffix) = layer
                    .split_once('.')
                    .ok_or_else(|| format!("Invalid parameter {name}"))?;
                let index: usize = number
                    .parse()
                    .map_err(|_| format!("Invalid layer {name}"))?;
                if index >= config.num_layers {
                    return Err(format!("Out-of-range layer {name}"));
                }
                let in_stage = layer_range.contains(&index);
                match suffix {
                    "norm1.gamma" | "norm2.gamma" => (1, config.d_model, in_stage),
                    "attn.w_q" | "attn.w_k" | "attn.w_v" | "attn.w_out" => {
                        (config.d_model, config.d_model, in_stage)
                    }
                    "mlp.w_gate" | "mlp.w_up" => (config.d_model, config.d_ff, in_stage),
                    "mlp.w_down" => (config.d_ff, config.d_model, in_stage),
                    _ => return Err(format!("Unknown parameter {name}")),
                }
            } else {
                return Err(format!("Unknown parameter {name}"));
            };
            if rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Invalid parameter {name}"));
            }
            if keep {
                let t = Tensor::from_data(TensorData::new(data.clone(), [rows, cols]), &device)
                    .require_grad();
                params.insert(name.clone(), t);
            }
        }
        Ok(Self {
            config: config.clone(),
            device,
            params,
            amp_fp16: false,
            static_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn update_weights(&mut self, weights: &Weights) -> Result<(), String> {
        let names: Vec<String> = self.params.keys().cloned().collect();
        for name in names {
            let data = weights
                .get(&name)
                .ok_or_else(|| format!("Missing parameter {name}"))?;
            let existing = self
                .params
                .get(&name)
                .ok_or_else(|| format!("Missing parameter {name}"))?;
            let dims = existing.dims();
            if dims[0].checked_mul(dims[1]) != Some(data.len())
                || data.iter().any(|v| !v.is_finite())
            {
                return Err(format!("Invalid parameter {name}"));
            }
            let tensor = Tensor::from_data(TensorData::new(data.clone(), dims), &self.device)
                .detach()
                .require_grad();
            self.params.insert(name, tensor);
        }
        Ok(())
    }

    fn p(&self, name: &str) -> Tensor<2> {
        self.params[name].clone()
    }
    pub fn tensor(&self, data: &[f32], rows: usize, cols: usize) -> Tensor<2> {
        Tensor::from_data(TensorData::new(data.to_vec(), [rows, cols]), &self.device)
    }
    pub fn embeddings(&self, tokens: &[u32]) -> Tensor<2> {
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(
                tokens.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [tokens.len()],
            ),
            &self.device,
        );
        self.p("token_embeddings").select(0, ids)
    }
    fn norm(&self, x: Tensor<2>, name: &str) -> Tensor<2> {
        run_norm(x, self.p(name), self.config.rms_norm_eps)
    }
    pub fn layers(&self, x: Tensor<2>, start: usize, end: usize) -> Tensor<2> {
        let [seq, _dm] = x.dims();
        self.layers_batched(x, 1, seq, start, end)
    }
    fn cached_tables(
        &self,
        batch_size: usize,
        seq: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let key = StaticLayerCacheKey {
            batch_size,
            seq,
            prefix_len,
            vlm_grid,
        };
        if let Ok(guard) = self.static_cache.lock() {
            if let Some(entry) = guard.get(&key) {
                return (entry.cos.clone(), entry.sin.clone(), entry.mask.clone());
            }
        }
        let (cos, sin) = if let Some(grid) = vlm_grid {
            let text_seq = seq.saturating_sub(grid * grid);
            build_vlm_rope_tables(&self.config, &self.device, batch_size, grid, text_seq)
        } else {
            build_rope_tables(&self.config, &self.device, batch_size, seq)
        };
        let mask = if prefix_len > 0 {
            build_prefix_causal_mask(&self.device, seq, prefix_len)
        } else {
            build_causal_mask(&self.device, seq)
        };
        if let Ok(mut guard) = self.static_cache.lock() {
            if guard.len() >= 16 {
                guard.clear();
            }
            guard.insert(
                key,
                CachedLayerTables {
                    cos: cos.clone(),
                    sin: sin.clone(),
                    mask: mask.clone(),
                },
            );
        }
        (cos, sin, mask)
    }

    pub fn layers_prefix_vlm(
        &self,
        x: Tensor<2>,
        start: usize,
        end: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Tensor<2> {
        let [seq, _dm] = x.dims();
        let (cos, sin, mask) = self.cached_tables(1, seq, prefix_len, vlm_grid);
        match forward_layers_with_tables::<std::convert::Infallible>(
            &self.config,
            x,
            1,
            seq,
            start,
            end,
            &cos,
            &sin,
            &mask,
            self.amp_fp16,
            &|name| Ok(self.p(name)),
        ) {
            Ok(out) => out,
            Err(never) => match never {},
        }
    }
    pub fn layers_batched(
        &self,
        x: Tensor<2>,
        batch_size: usize,
        seq: usize,
        start: usize,
        end: usize,
    ) -> Tensor<2> {
        let (cos, sin, mask) = self.cached_tables(batch_size, seq, 0, None);
        match forward_layers_with_tables::<std::convert::Infallible>(
            &self.config,
            x,
            batch_size,
            seq,
            start,
            end,
            &cos,
            &sin,
            &mask,
            self.amp_fp16,
            &|name| Ok(self.p(name)),
        ) {
            Ok(out) => out,
            Err(never) => match never {},
        }
    }
    pub fn head(&self, x: Tensor<2>) -> Tensor<2> {
        self.norm(x, "final_norm.gamma").matmul(self.p("lm_head"))
    }
    pub fn loss(&self, logits: Tensor<2>, targets: &[u32]) -> Tensor<1> {
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(
                targets.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [targets.len()],
            ),
            &self.device,
        )
        .unsqueeze_dim::<2>(1);
        -activation::log_softmax(logits, 1).gather(1, ids).sum() / targets.len() as f32
    }

    /// Computes cross-entropy loss while ignoring positions marked `IGNORE_INDEX` (`-100`).
    /// Returns an error if shapes mismatch, unmasked targets are out of vocabulary, or all
    /// positions are masked (`valid_tokens == 0`).
    pub fn loss_masked(&self, logits: Tensor<2>, targets: &[i64]) -> Result<Tensor<1>, String> {
        let [seq_len, vocab_size] = logits.dims();
        if seq_len != targets.len() {
            return Err(format!(
                "Logit sequence length ({seq_len}) does not match target length ({})",
                targets.len()
            ));
        }
        if vocab_size != self.config.vocab_size {
            return Err(format!(
                "Logit vocab width ({vocab_size}) does not match config vocab_size ({})",
                self.config.vocab_size
            ));
        }
        let mut valid_tokens = 0usize;
        let mut safe_ids = Vec::with_capacity(targets.len());
        let mut mask = Vec::with_capacity(targets.len());
        for &target in targets {
            if target == IGNORE_INDEX {
                safe_ids.push(0i64);
                mask.push(0.0f32);
            } else {
                if target < 0 || (target as usize) >= self.config.vocab_size {
                    return Err(format!(
                        "Target token {target} out of vocabulary [0, {})",
                        self.config.vocab_size
                    ));
                }
                valid_tokens += 1;
                safe_ids.push(target);
                mask.push(1.0f32);
            }
        }
        if valid_tokens == 0 {
            return Err(
                "All target tokens are masked (-100); cannot compute cross-entropy loss".into(),
            );
        }
        let ids = Tensor::<1, Int>::from_data(TensorData::new(safe_ids, [seq_len]), &self.device)
            .unsqueeze_dim::<2>(1);
        let mask_t = Tensor::<1>::from_data(TensorData::new(mask, [seq_len]), &self.device)
            .unsqueeze_dim::<2>(1);
        let nll = -activation::log_softmax(logits, 1).gather(1, ids);
        Ok((nll * mask_t).sum() / valid_tokens as f32)
    }

    /// Computes final RMSNorm + LM-head + masked cross-entropy loss and runs full backward
    /// to produce `(detached_loss, grad_input, param_grads)`.
    ///
    /// When `seq_len * vocab_size` exceeds [`CHUNKED_LOGITS_MAX_ELEMENTS`], the LM-head matmul
    /// and `log_softmax` backward are executed in token chunks (≤ ~32 MiB logits per chunk) and
    /// stitched into the backbone via `d_normed`, cutting peak worker VRAM by >10× with
    /// mathematically identical gradients.
    pub fn head_loss_masked_backward_chunked(
        &self,
        hidden: Tensor<2>,
        input: &Tensor<2>,
        masked_targets: &[i64],
        compute_param_grads: bool,
        chunk_tokens_override: Option<usize>,
    ) -> Result<HeadBackwardOutput, String> {
        let [seq_len, d_model] = hidden.dims();
        let vocab_size = self.config.vocab_size;
        if seq_len != masked_targets.len() {
            return Err(format!(
                "Hidden sequence length ({seq_len}) does not match target length ({})",
                masked_targets.len()
            ));
        }
        let chunk_tokens = chunk_tokens_override
            .unwrap_or_else(|| (CHUNKED_LOGITS_MAX_ELEMENTS / vocab_size.max(1)).max(1))
            .max(1);

        if seq_len <= chunk_tokens {
            let logits = self.head(hidden);
            let loss = self.loss_masked(logits, masked_targets)?;
            let loss_detached = loss.clone().without_autodiff();
            let mut grads = loss.backward();
            drop(loss);
            let grad_input_tensor = input.grad_remove(&mut grads);
            let mut step_grads = HashMap::new();
            if compute_param_grads {
                step_grads.reserve(self.params.len());
                for (name, tensor) in &self.params {
                    if let Some(gradient) = tensor.grad_remove(&mut grads) {
                        step_grads.insert(name.clone(), gradient);
                    }
                }
            }
            drop(grads);
            return Ok((loss_detached, grad_input_tensor, step_grads));
        }

        let mut valid_tokens = 0usize;
        for &target in masked_targets {
            if target != IGNORE_INDEX {
                if target < 0 || (target as usize) >= vocab_size {
                    return Err(format!(
                        "Target token {target} out of vocabulary [0, {vocab_size})"
                    ));
                }
                valid_tokens += 1;
            }
        }
        if valid_tokens == 0 {
            return Err(
                "All target tokens are masked (-100); cannot compute cross-entropy loss".into(),
            );
        }

        let inv_valid = 1.0_f32 / (valid_tokens as f32);
        let normed = self.norm(hidden, "final_norm.gamma");
        let normed_inner = normed.clone().without_autodiff();
        let lm_head_inner = self.p("lm_head").without_autodiff();
        let inner_device = self.device.clone().inner();
        let checkpoint_strategy = self.device.gradient_checkpointing_strategy();

        let mut total_loss: Option<Tensor<1>> = None;
        let mut d_lm_head: Option<Tensor<2>> = None;
        let mut d_normed_chunks: Vec<Tensor<2>> =
            Vec::with_capacity(seq_len.div_ceil(chunk_tokens));

        for chunk_start in (0..seq_len).step_by(chunk_tokens) {
            let chunk_end = (chunk_start + chunk_tokens).min(seq_len);
            let chunk_len = chunk_end - chunk_start;
            let targets_c = &masked_targets[chunk_start..chunk_end];

            let mut chunk_valid = 0usize;
            let mut safe_ids = Vec::with_capacity(chunk_len);
            let mut mask = Vec::with_capacity(chunk_len);
            for &target in targets_c {
                if target == IGNORE_INDEX {
                    safe_ids.push(0i64);
                    mask.push(0.0f32);
                } else {
                    chunk_valid += 1;
                    safe_ids.push(target);
                    mask.push(1.0f32);
                }
            }
            if chunk_valid == 0 {
                d_normed_chunks.push(Tensor::<2>::zeros([chunk_len, d_model], &inner_device));
                continue;
            }

            let mut normed_c = normed_inner
                .clone()
                .slice([chunk_start..chunk_end, 0..d_model])
                .autodiff();
            if let Some(strategy) = checkpoint_strategy {
                normed_c = normed_c.with_gradient_checkpointing_strategy(strategy);
            }
            let normed_c = normed_c.require_grad();

            let mut lm_head_c = lm_head_inner.clone().autodiff();
            if let Some(strategy) = checkpoint_strategy {
                lm_head_c = lm_head_c.with_gradient_checkpointing_strategy(strategy);
            }
            let lm_head_c = if compute_param_grads {
                lm_head_c.require_grad()
            } else {
                lm_head_c
            };

            let logits_c = normed_c.clone().matmul(lm_head_c.clone());
            let ids_c =
                Tensor::<1, Int>::from_data(TensorData::new(safe_ids, [chunk_len]), &self.device)
                    .unsqueeze_dim::<2>(1);
            let nll_c = -activation::log_softmax(logits_c, 1).gather(1, ids_c);
            let loss_c = if chunk_valid == chunk_len {
                nll_c.sum().mul_scalar(inv_valid)
            } else {
                let mask_c =
                    Tensor::<1>::from_data(TensorData::new(mask, [chunk_len]), &self.device)
                        .unsqueeze_dim::<2>(1);
                (nll_c * mask_c).sum().mul_scalar(inv_valid)
            };
            let loss_c_detached = loss_c.clone().without_autodiff();
            total_loss = Some(match total_loss {
                Some(acc) => acc + loss_c_detached,
                None => loss_c_detached,
            });

            let mut grads_c = loss_c.backward();
            drop(loss_c);
            let dn_c = normed_c
                .grad_remove(&mut grads_c)
                .ok_or_else(|| "Missing chunked normed gradient".to_string())?;
            d_normed_chunks.push(dn_c);
            if compute_param_grads {
                let dl_c = lm_head_c
                    .grad_remove(&mut grads_c)
                    .ok_or_else(|| "Missing chunked lm_head gradient".to_string())?;
                d_lm_head = Some(match d_lm_head {
                    Some(acc) => acc + dl_c,
                    None => dl_c,
                });
            }
            drop(grads_c);
        }

        let d_normed = Tensor::cat(d_normed_chunks, 0);
        let mut d_normed_ad = d_normed.autodiff();
        if let Some(strategy) = checkpoint_strategy {
            d_normed_ad = d_normed_ad.with_gradient_checkpointing_strategy(strategy);
        }
        let surrogate = (normed * d_normed_ad).sum();
        let mut grads = surrogate.backward();
        drop(surrogate);

        let grad_input_tensor = input.grad_remove(&mut grads);
        let mut step_grads = HashMap::new();
        if compute_param_grads {
            step_grads.reserve(self.params.len());
            for (name, tensor) in &self.params {
                if let Some(gradient) = tensor.grad_remove(&mut grads) {
                    step_grads.insert(name.clone(), gradient);
                }
            }
            if let Some(dl) = d_lm_head {
                step_grads.insert("lm_head".to_string(), dl);
            }
        }
        drop(grads);

        let loss_detached = total_loss.ok_or_else(|| "Missing chunked scalar loss".to_string())?;
        Ok((loss_detached, grad_input_tensor, step_grads))
    }
    /// Runs stage forward evaluation on the non-autodiff inner device without
    /// constructing a temporary `DifferentiableModel` or triggering pool cleanup.
    pub fn forward_stage_loss_no_grad(
        &self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        start: usize,
        end: usize,
    ) -> Result<f32, String> {
        let masked: Vec<i64> = target_tokens.iter().map(|&t| i64::from(t)).collect();
        self.forward_stage_loss_masked_no_grad(activations, &masked, seq_len, start, end)
    }

    /// Runs masked stage forward evaluation (`IGNORE_INDEX = -100`) on the non-autodiff inner device.
    pub fn forward_stage_loss_masked_no_grad(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        start: usize,
        end: usize,
    ) -> Result<f32, String> {
        self.forward_stage_loss_masked_prefix_vlm_no_grad(
            activations,
            masked_targets,
            seq_len,
            start,
            end,
            0,
            None,
        )
    }

    /// Runs masked stage forward evaluation with prefix-LM masking and optional 2D spatial RoPE.
    /// Runs Stage-1 embeddings + layers `[0..end)` on the inner non-autodiff backend so
    /// distributed validation never retains autodiff tapes or leaks Metal/WGPU activation memory.
    pub fn forward_stage1_no_grad(&self, tokens: &[u32], end: usize) -> Result<Vec<f32>, String> {
        self.forward_stage1_batched_no_grad(tokens, 1, tokens.len(), end)
    }

    pub fn forward_stage1_batched_no_grad(
        &self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
        end: usize,
    ) -> Result<Vec<f32>, String> {
        if batch_size == 0
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || tokens.len() != batch_size * seq_len
        {
            return Err("Invalid evaluation token batch".into());
        }
        let eval_device = self.device.clone().inner();
        let param = |name: &str| -> Result<Tensor<2>, String> {
            self.params
                .get(name)
                .ok_or_else(|| format!("Missing parameter {name}"))
                .map(|t| t.clone().without_autodiff())
        };
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(
                tokens.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [tokens.len()],
            ),
            &eval_device,
        );
        let x = param("token_embeddings")?.select(0, ids);
        let hidden = forward_layers_prefix_vlm_with(
            &self.config,
            &eval_device,
            x,
            batch_size,
            seq_len,
            0,
            end,
            0,
            None,
            &param,
        )?;
        values(hidden)
    }

    pub fn forward_stage_loss_masked_prefix_vlm_no_grad(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        start: usize,
        end: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, String> {
        self.forward_stage_loss_masked_prefix_vlm_batched_no_grad(
            activations,
            masked_targets,
            1,
            seq_len,
            start,
            end,
            prefix_len,
            vlm_grid,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_stage_loss_masked_prefix_vlm_batched_no_grad(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        start: usize,
        end: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, String> {
        let total_rows = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Eval batch overflow".to_string())?;
        if batch_size == 0
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != total_rows * self.config.d_model
            || masked_targets.len() != total_rows
        {
            return Err("Invalid evaluation batch".into());
        }
        let mut valid_tokens = 0usize;
        let mut safe_ids = Vec::with_capacity(masked_targets.len());
        let mut mask = Vec::with_capacity(masked_targets.len());
        for &target in masked_targets {
            if target == IGNORE_INDEX {
                safe_ids.push(0i64);
                mask.push(0.0f32);
            } else {
                if target < 0 || (target as usize) >= self.config.vocab_size {
                    return Err("Invalid evaluation batch: out-of-vocabulary target".into());
                }
                valid_tokens += 1;
                safe_ids.push(target);
                mask.push(1.0f32);
            }
        }
        if valid_tokens == 0 {
            return Err(
                "All target tokens are masked (-100); cannot compute cross-entropy loss".into(),
            );
        }
        let eval_device = self.device.clone().inner();
        let param = |name: &str| -> Result<Tensor<2>, String> {
            self.params
                .get(name)
                .ok_or_else(|| format!("Missing parameter {name}"))
                .map(|t| t.clone().without_autodiff())
        };
        let x = Tensor::<2>::from_data(
            TensorData::new(activations.to_vec(), [total_rows, self.config.d_model]),
            &eval_device,
        );
        let hidden = forward_layers_prefix_vlm_with(
            &self.config,
            &eval_device,
            x,
            batch_size,
            seq_len,
            start,
            end,
            prefix_len,
            vlm_grid,
            &param,
        )?;
        let normed = run_norm(hidden, param("final_norm.gamma")?, self.config.rms_norm_eps);
        let lm_head = param("lm_head")?;
        let chunk_tokens = (CHUNKED_LOGITS_MAX_ELEMENTS / self.config.vocab_size.max(1)).max(1);
        let loss = if total_rows <= chunk_tokens {
            let logits = normed.matmul(lm_head);
            let ids =
                Tensor::<1, Int>::from_data(TensorData::new(safe_ids, [total_rows]), &eval_device)
                    .unsqueeze_dim::<2>(1);
            let nll = -activation::log_softmax(logits, 1).gather(1, ids);
            if valid_tokens == total_rows {
                nll.sum() / valid_tokens as f32
            } else {
                let mask_t =
                    Tensor::<1>::from_data(TensorData::new(mask, [total_rows]), &eval_device)
                        .unsqueeze_dim::<2>(1);
                (nll * mask_t).sum() / valid_tokens as f32
            }
        } else {
            let d_model = self.config.d_model;
            let inv_valid = 1.0_f32 / (valid_tokens as f32);
            let mut acc: Option<Tensor<1>> = None;
            for chunk_start in (0..total_rows).step_by(chunk_tokens) {
                let chunk_end = (chunk_start + chunk_tokens).min(total_rows);
                let chunk_len = chunk_end - chunk_start;
                let ids_c = Tensor::<1, Int>::from_data(
                    TensorData::new(safe_ids[chunk_start..chunk_end].to_vec(), [chunk_len]),
                    &eval_device,
                )
                .unsqueeze_dim::<2>(1);
                let logits_c = normed
                    .clone()
                    .slice([chunk_start..chunk_end, 0..d_model])
                    .matmul(lm_head.clone());
                let nll_c = -activation::log_softmax(logits_c, 1).gather(1, ids_c);
                let chunk_loss = if valid_tokens == total_rows {
                    nll_c.sum().mul_scalar(inv_valid)
                } else {
                    let mask_c = Tensor::<1>::from_data(
                        TensorData::new(mask[chunk_start..chunk_end].to_vec(), [chunk_len]),
                        &eval_device,
                    )
                    .unsqueeze_dim::<2>(1);
                    (nll_c * mask_c).sum().mul_scalar(inv_valid)
                };
                acc = Some(match acc {
                    Some(prev) => prev + chunk_loss,
                    None => chunk_loss,
                });
            }
            acc.ok_or_else(|| "Missing chunked eval loss".to_string())?
        };
        values(loss)?
            .first()
            .copied()
            .ok_or_else(|| "Missing scalar loss".into())
    }
    pub fn gradients(&self, loss: Tensor<1>) -> Result<Weights, String> {
        let mut grads = loss.backward();
        let mut result = Weights::with_capacity(self.params.len());
        for (name, tensor) in &self.params {
            if let Some(gradient) = tensor.grad_remove(&mut grads) {
                result.insert(
                    name.clone(),
                    values(gradient).map_err(|e| format!("Gradient {name}: {e}"))?,
                );
            }
        }
        drop(grads);
        Ok(result)
    }
}

impl Drop for DifferentiableModel {
    fn drop(&mut self) {
        // 1. Release all parameter tensor handles first
        self.params.clear();
        // 2. Synchronize pending GPU execution streams and reclaim pooled VRAM pages
        let _ = self.device.sync();
        self.device.memory_cleanup();
    }
}

fn run_norm(x: Tensor<2>, gamma: Tensor<2>, eps: f32) -> Tensor<2> {
    let inv = ((x.clone() * x.clone()).mean_dim(1) + eps).sqrt().recip();
    x * inv * gamma
}

fn build_rope_tables(
    config: &TransformerConfig,
    device: &Device,
    batch_size: usize,
    seq: usize,
) -> (Tensor<4>, Tensor<4>) {
    let heads = config.num_heads;
    let pairs = config.d_model / heads / 2;
    // Keep two trigonometric buffers and two views regardless of model width.
    // Per-column tensors caused fusion kernels to exceed Metal's binding limit.
    let mut cos = Vec::with_capacity(seq * pairs);
    let mut sin = Vec::with_capacity(seq * pairs);
    for pos in 0..seq {
        for pair in 0..pairs {
            let theta = config.rope_theta.powf(-(pair as f32) / pairs as f32);
            let (s, c) = (pos as f32 * theta).sin_cos();
            cos.push(c);
            sin.push(s);
        }
    }
    let cos = Tensor::<4>::from_data(TensorData::new(cos, [seq, 1, pairs, 1]), device);
    let sin = Tensor::<4>::from_data(TensorData::new(sin, [seq, 1, pairs, 1]), device);
    if batch_size > 1 {
        (cos.repeat_dim(0, batch_size), sin.repeat_dim(0, batch_size))
    } else {
        (cos, sin)
    }
}

fn build_causal_mask(device: &Device, seq: usize) -> Tensor<4> {
    build_prefix_causal_mask(device, seq, 0)
}

/// Builds an additive attention mask for prefix-LM attention.
///
/// Tokens within the visual prefix (`0..prefix_len`) attend bidirectionally to all
/// other visual prefix tokens. Subsequent text tokens (`prefix_len..seq`) attend causally
/// to all prefix tokens and all preceding text tokens (`k <= q`).
///
/// Query `q` cannot attend to Key `k` if:
/// `!( (q < prefix_len && k < prefix_len) || (k <= q) )`
/// in which case `f32::NEG_INFINITY` is applied.
pub fn build_prefix_causal_mask(device: &Device, seq: usize, prefix_len: usize) -> Tensor<4> {
    let mask_data: Vec<f32> = (0..seq * seq)
        .map(|i| {
            let q = i / seq;
            let k = i % seq;
            let allowed = (q < prefix_len && k < prefix_len) || (k <= q);
            if allowed {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    Tensor::<4>::from_data(TensorData::new(mask_data, [1, 1, seq, seq]), device)
}

/// Builds 2D spatial RoPE tables for Vision-Language sequences.
///
/// For visual patch tokens `0..grid * grid`, pairs of rotary embeddings are split into
/// vertical ($y \in [0, grid)$) and horizontal ($x \in [0, grid)$) spatial frequencies.
/// For subsequent text tokens, standard 1D sequential RoPE positions (offset by `grid`)
/// are applied uniformly across all head pairs.
pub fn build_vlm_rope_tables(
    config: &TransformerConfig,
    device: &Device,
    batch_size: usize,
    grid: usize,
    text_seq: usize,
) -> (Tensor<4>, Tensor<4>) {
    let heads = config.num_heads;
    let pairs = config.d_model / heads / 2;
    let num_patches = grid * grid;
    let total_seq = num_patches + text_seq;
    let y_pairs = pairs / 2;
    let x_pairs = pairs.saturating_sub(y_pairs);

    let mut cos = Vec::with_capacity(total_seq * pairs);
    let mut sin = Vec::with_capacity(total_seq * pairs);

    // 1. Visual tokens with 2D spatial RoPE frequencies
    for patch_idx in 0..num_patches {
        let y_pos = (patch_idx / grid) as f32;
        let x_pos = (patch_idx % grid) as f32;

        // Vertical frequency pairs
        for p in 0..y_pairs {
            let theta = config.rope_theta.powf(-(p as f32) / pairs as f32);
            let (s, c) = (y_pos * theta).sin_cos();
            cos.push(c);
            sin.push(s);
        }
        // Horizontal frequency pairs
        for p in 0..x_pairs {
            let theta = config
                .rope_theta
                .powf(-((y_pairs + p) as f32) / pairs as f32);
            let (s, c) = (x_pos * theta).sin_cos();
            cos.push(c);
            sin.push(s);
        }
    }

    // 2. Text tokens with 1D sequential RoPE frequencies
    for text_pos in 0..text_seq {
        let pos = (grid + text_pos) as f32;
        for p in 0..pairs {
            let theta = config.rope_theta.powf(-(p as f32) / pairs as f32);
            let (s, c) = (pos * theta).sin_cos();
            cos.push(c);
            sin.push(s);
        }
    }

    let cos = Tensor::<4>::from_data(TensorData::new(cos, [total_seq, 1, pairs, 1]), device);
    let sin = Tensor::<4>::from_data(TensorData::new(sin, [total_seq, 1, pairs, 1]), device);
    if batch_size > 1 {
        (cos.repeat_dim(0, batch_size), sin.repeat_dim(0, batch_size))
    } else {
        (cos, sin)
    }
}

fn run_apply_rope_cached(
    config: &TransformerConfig,
    x: Tensor<2>,
    total_rows: usize,
    cos: &Tensor<4>,
    sin: &Tensor<4>,
) -> Tensor<2> {
    let heads = config.num_heads;
    let pairs = config.d_model / heads / 2;
    let x = x.reshape([total_rows, heads, pairs, 2]);
    let even = x.clone().slice([0..total_rows, 0..heads, 0..pairs, 0..1]);
    let odd = x.slice([0..total_rows, 0..heads, 0..pairs, 1..2]);
    let rotated_even = even.clone() * cos.clone() - odd.clone() * sin.clone();
    let rotated_odd = even * sin.clone() + odd * cos.clone();
    Tensor::cat(vec![rotated_even, rotated_odd], 3).reshape([total_rows, config.d_model])
}

#[allow(clippy::too_many_arguments)]
fn forward_layers_prefix_vlm_with<E>(
    config: &TransformerConfig,
    device: &Device,
    x: Tensor<2>,
    batch_size: usize,
    seq: usize,
    start: usize,
    end: usize,
    prefix_len: usize,
    vlm_grid: Option<usize>,
    param: &dyn Fn(&str) -> Result<Tensor<2>, E>,
) -> Result<Tensor<2>, E> {
    if start >= end {
        return Ok(x);
    }
    let (cos, sin) = if let Some(grid) = vlm_grid {
        let text_seq = seq.saturating_sub(grid * grid);
        build_vlm_rope_tables(config, device, batch_size, grid, text_seq)
    } else {
        build_rope_tables(config, device, batch_size, seq)
    };
    let mask = if prefix_len > 0 {
        build_prefix_causal_mask(device, seq, prefix_len)
    } else {
        build_causal_mask(device, seq)
    };
    forward_layers_with_tables(
        config, x, batch_size, seq, start, end, &cos, &sin, &mask, false, param,
    )
}

#[inline]
fn linear_matmul(a: Tensor<2>, b: Tensor<2>, amp_fp16: bool) -> Tensor<2> {
    if amp_fp16 {
        a.cast(DType::F16)
            .matmul(b.cast(DType::F16))
            .cast(DType::F32)
    } else {
        a.matmul(b)
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_layers_with_tables<E>(
    config: &TransformerConfig,
    mut x: Tensor<2>,
    batch_size: usize,
    seq: usize,
    start: usize,
    end: usize,
    cos: &Tensor<4>,
    sin: &Tensor<4>,
    mask: &Tensor<4>,
    amp_fp16: bool,
    param: &dyn Fn(&str) -> Result<Tensor<2>, E>,
) -> Result<Tensor<2>, E> {
    if start >= end {
        return Ok(x);
    }
    let [total_rows, dm] = x.dims();
    debug_assert_eq!(total_rows, batch_size * seq);
    let hd = dm / config.num_heads;
    let scale = (hd as f32).sqrt();
    for layer in start..end {
        let prefix = format!("layer_{layer}");
        let z = run_norm(
            x.clone(),
            param(&format!("{prefix}.norm1.gamma"))?,
            config.rms_norm_eps,
        );
        let q = run_apply_rope_cached(
            config,
            linear_matmul(z.clone(), param(&format!("{prefix}.attn.w_q"))?, amp_fp16),
            total_rows,
            cos,
            sin,
        );
        let k = run_apply_rope_cached(
            config,
            linear_matmul(z.clone(), param(&format!("{prefix}.attn.w_k"))?, amp_fp16),
            total_rows,
            cos,
            sin,
        );
        let v = linear_matmul(z, param(&format!("{prefix}.attn.w_v"))?, amp_fp16);
        let q = q
            .reshape([batch_size, seq, config.num_heads, hd])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch_size, seq, config.num_heads, hd])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch_size, seq, config.num_heads, hd])
            .swap_dims(1, 2);
        let scores = q.matmul(k.transpose()) / scale + mask.clone();
        let attention = activation::softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([total_rows, dm]);
        x = x + linear_matmul(attention, param(&format!("{prefix}.attn.w_out"))?, amp_fp16);
        let z = run_norm(
            x.clone(),
            param(&format!("{prefix}.norm2.gamma"))?,
            config.rms_norm_eps,
        );
        let gate = linear_matmul(z.clone(), param(&format!("{prefix}.mlp.w_gate"))?, amp_fp16);
        let up = linear_matmul(z, param(&format!("{prefix}.mlp.w_up"))?, amp_fp16);
        let hidden = gate.clone() * activation::sigmoid(gate) * up;
        x = x + linear_matmul(hidden, param(&format!("{prefix}.mlp.w_down"))?, amp_fp16);
    }
    Ok(x)
}

pub(crate) fn cat_1d_bounded(mut tensors: Vec<Tensor<1>>) -> Result<Tensor<1>, String> {
    if tensors.is_empty() {
        return Err("Cannot concatenate empty tensor list".into());
    }
    // Bound per-cat arity so Metal/Vulkan shaders stay well under storage-buffer binding caps.
    const MAX_CAT_ARITY: usize = 8;
    while tensors.len() > 1 {
        let mut next = Vec::with_capacity(tensors.len().div_ceil(MAX_CAT_ARITY));
        let mut iter = tensors.into_iter();
        loop {
            let chunk: Vec<Tensor<1>> = iter.by_ref().take(MAX_CAT_ARITY).collect();
            if chunk.is_empty() {
                break;
            }
            if chunk.len() == 1 {
                next.extend(chunk);
            } else {
                next.push(Tensor::cat(chunk, 0));
            }
        }
        tensors = next;
    }
    tensors
        .into_iter()
        .next()
        .ok_or_else(|| "Missing concatenated tensor".into())
}

/// Device-resident training stage keeping weights, optimizer moments, and
/// accumulated gradients on-device across micro-batches and optimizer steps.
pub struct DeviceResidentStage {
    pub base_device: Device,
    pub model: DifferentiableModel,
    pub pending_gradients: HashMap<String, Tensor<2>>,
    pub optimizer_m: HashMap<String, Tensor<2>>,
    pub optimizer_v: HashMap<String, Tensor<2>>,
    pub host_synced: bool,
}

impl DeviceResidentStage {
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_stage(
        config: &TransformerConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        base_device: Device,
        layer_range: std::ops::Range<usize>,
        include_embeddings: bool,
        include_head: bool,
    ) -> Result<Self, String> {
        Self::new_for_stage_with_checkpointing(
            config,
            weights,
            host_optimizer_m,
            host_optimizer_v,
            base_device,
            layer_range,
            include_embeddings,
            include_head,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_for_stage_with_checkpointing(
        config: &TransformerConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        base_device: Device,
        layer_range: std::ops::Range<usize>,
        include_embeddings: bool,
        include_head: bool,
        gradient_checkpointing: bool,
    ) -> Result<Self, String> {
        let base_device = base_device.inner();
        let model = DifferentiableModel::new_for_stage_with_checkpointing(
            config,
            weights,
            base_device.clone(),
            layer_range,
            include_embeddings,
            include_head,
            gradient_checkpointing,
        )?;
        let mut optimizer_m = HashMap::with_capacity(model.params.len());
        let mut optimizer_v = HashMap::with_capacity(model.params.len());
        for (name, param) in &model.params {
            let [rows, cols] = param.dims();
            let expected_len = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("Dimension overflow for {name}"))?;
            if let Some(m_vec) = host_optimizer_m.get(name) {
                if m_vec.len() != expected_len
                    || !crate::compute::zig_kernels::check_finite_f32(m_vec)
                {
                    return Err(format!("Invalid optimizer_m buffer for {name}"));
                }
                optimizer_m.insert(
                    name.clone(),
                    Tensor::from_data(TensorData::new(m_vec.clone(), [rows, cols]), &base_device),
                );
            }
            if let Some(v_vec) = host_optimizer_v.get(name) {
                if v_vec.len() != expected_len
                    || !crate::compute::zig_kernels::check_finite_f32(v_vec)
                {
                    return Err(format!("Invalid optimizer_v buffer for {name}"));
                }
                optimizer_v.insert(
                    name.clone(),
                    Tensor::from_data(TensorData::new(v_vec.clone(), [rows, cols]), &base_device),
                );
            }
        }
        let param_count = model.params.len();
        Ok(Self {
            base_device,
            model,
            pending_gradients: HashMap::with_capacity(param_count),
            optimizer_m,
            optimizer_v,
            host_synced: true,
        })
    }

    pub fn accumulate_gradients(&mut self, step_grads: HashMap<String, Tensor<2>>) {
        for (name, grad) in step_grads {
            let grad = grad.without_autodiff();
            if let Some(existing) = self.pending_gradients.remove(&name) {
                self.pending_gradients.insert(name, existing + grad);
            } else {
                self.pending_gradients.insert(name, grad);
            }
        }
    }

    pub fn average_pending_gradients(&mut self, divisor: f32) {
        if (divisor - 1.0).abs() <= f32::EPSILON {
            return;
        }
        let drained = std::mem::take(&mut self.pending_gradients);
        for (name, grad) in drained {
            self.pending_gradients
                .insert(name, grad.div_scalar(divisor));
        }
    }

    pub fn pending_grad_norm_sq_checked(&self) -> Result<(bool, f64), String> {
        if self.pending_gradients.is_empty() {
            return Ok((false, f64::NAN));
        }
        let mut names: Vec<&String> = self.pending_gradients.keys().collect();
        names.sort_unstable();
        let mut sq_sums = Vec::with_capacity(names.len());
        for name in names {
            let g = &self.pending_gradients[name];
            sq_sums.push((g.clone() * g.clone()).sum());
        }
        let combined = cat_1d_bounded(sq_sums)?;
        let per_param_sq = values(combined)?;
        for value in &per_param_sq {
            if !value.is_finite() {
                return Ok((false, f64::NAN));
            }
        }
        let total: f64 = per_param_sq.iter().map(|&v| f64::from(v)).sum();
        if total.is_finite() {
            Ok((true, total))
        } else {
            Ok((false, f64::NAN))
        }
    }

    pub fn clear_pending_gradients(&mut self) {
        self.pending_gradients.clear();
    }

    pub fn flush_memory(&self) {
        let _ = self.base_device.sync();
        self.base_device.memory_cleanup();
    }

    pub fn adamw_step(
        &mut self,
        config: &TrainerConfig,
        step: usize,
        scale: f32,
    ) -> Result<(), String> {
        if self.pending_gradients.is_empty()
            || !scale.is_finite()
            || scale <= 0.0
            || !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || !(0.0..1.0).contains(&config.beta1)
            || !(0.0..1.0).contains(&config.beta2)
            || !config.eps.is_finite()
            || config.eps <= 0.0
            || !config.weight_decay.is_finite()
            || config.weight_decay < 0.0
        {
            return Err("Invalid optimizer configuration or empty gradients".into());
        }
        for (name, grad) in &self.pending_gradients {
            let Some(param) = self.model.params.get(name) else {
                return Err(format!("Unknown parameter {name}"));
            };
            if grad.dims() != param.dims() {
                return Err(format!("Gradient dimension mismatch for {name}"));
            }
            if let Some(m_t) = self.optimizer_m.get(name) {
                if m_t.dims() != param.dims() {
                    return Err(format!("optimizer_m dimension mismatch for {name}"));
                }
            }
            if let Some(v_t) = self.optimizer_v.get(name) {
                if v_t.dims() != param.dims() {
                    return Err(format!("optimizer_v dimension mismatch for {name}"));
                }
            }
        }

        let b1 = config.beta1 as f32;
        let b2 = config.beta2 as f32;
        let one_minus_b1 = 1.0 - b1;
        let one_minus_b2 = 1.0 - b2;
        let inv_c1 = 1.0 / (1.0 - b1.powf((step + 1) as f32));
        let inv_c2 = 1.0 / (1.0 - b2.powf((step + 1) as f32));
        let lr = config.learning_rate as f32;
        let wd = config.weight_decay as f32;
        let eps = config.eps as f32;
        let apply_scale = (scale - 1.0).abs() > f32::EPSILON;
        let checkpoint_strategy = self.model.device.gradient_checkpointing_strategy();

        let pending = std::mem::take(&mut self.pending_gradients);
        for (name, raw_grad) in pending {
            let param = self
                .model
                .params
                .remove(&name)
                .ok_or_else(|| format!("Unknown parameter {name}"))?;
            let w_inner = param.without_autodiff();
            let g = if apply_scale {
                raw_grad.mul_scalar(scale)
            } else {
                raw_grad
            };
            let g_scaled = g.clone().mul_scalar(one_minus_b1);
            let new_m = match self.optimizer_m.remove(&name) {
                Some(prev_m) => prev_m.mul_scalar(b1) + g_scaled,
                None => g_scaled,
            };
            let g_sq_scaled = (g.clone() * g).mul_scalar(one_minus_b2);
            let new_v = match self.optimizer_v.remove(&name) {
                Some(prev_v) => prev_v.mul_scalar(b2) + g_sq_scaled,
                None => g_sq_scaled,
            };
            let denom = new_v.clone().mul_scalar(inv_c2).sqrt().add_scalar(eps);
            let adam_term = new_m.clone().mul_scalar(inv_c1) / denom;
            let update = if wd != 0.0 {
                adam_term + w_inner.clone().mul_scalar(wd)
            } else {
                adam_term
            };
            let new_w = w_inner - update.mul_scalar(lr);
            let mut next_param = new_w.autodiff();
            if let Some(strategy) = checkpoint_strategy {
                next_param = next_param.with_gradient_checkpointing_strategy(strategy);
            }
            self.model
                .params
                .insert(name.clone(), next_param.require_grad());
            self.optimizer_m.insert(name.clone(), new_m);
            self.optimizer_v.insert(name, new_v);
        }
        self.host_synced = false;
        // Reclaim dead pre-update weight, moment, and gradient buffers every step in tight-VRAM
        // checkpointing mode, or every 4th optimizer step when VRAM headroom allows.
        if checkpoint_strategy.is_some() || (step + 1).is_multiple_of(4) {
            self.flush_memory();
        }
        Ok(())
    }

    pub fn export_weights(&self) -> Result<Weights, String> {
        let mut weights = Weights::with_capacity(self.model.params.len());
        for (name, tensor) in &self.model.params {
            weights.insert(name.clone(), values(tensor.clone().without_autodiff())?);
        }
        Ok(weights)
    }

    pub fn export_optimizer_state(&self) -> Result<(Weights, Weights), String> {
        let mut m = Weights::with_capacity(self.optimizer_m.len());
        for (name, tensor) in &self.optimizer_m {
            m.insert(name.clone(), values(tensor.clone())?);
        }
        let mut v = Weights::with_capacity(self.optimizer_v.len());
        for (name, tensor) in &self.optimizer_v {
            v.insert(name.clone(), values(tensor.clone())?);
        }
        Ok((m, v))
    }

    pub fn evaluate_stage_loss(
        &self,
        activations: &[f32],
        target_tokens: &[u32],
        seq_len: usize,
        start: usize,
        end: usize,
    ) -> Result<f32, String> {
        self.model
            .forward_stage_loss_no_grad(activations, target_tokens, seq_len, start, end)
    }

    pub fn evaluate_stage1_boundary(&self, tokens: &[u32], end: usize) -> Result<Vec<f32>, String> {
        self.evaluate_stage1_boundary_batched(tokens, 1, tokens.len(), end)
    }

    pub fn evaluate_stage1_boundary_batched(
        &self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
        end: usize,
    ) -> Result<Vec<f32>, String> {
        let out = self
            .model
            .forward_stage1_batched_no_grad(tokens, batch_size, seq_len, end);
        self.flush_memory();
        out
    }

    pub fn evaluate_stage_loss_masked(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        start: usize,
        end: usize,
    ) -> Result<f32, String> {
        self.evaluate_stage_loss_masked_batched(activations, masked_targets, 1, seq_len, start, end)
    }

    pub fn evaluate_stage_loss_masked_batched(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        start: usize,
        end: usize,
    ) -> Result<f32, String> {
        self.model
            .forward_stage_loss_masked_prefix_vlm_batched_no_grad(
                activations,
                masked_targets,
                batch_size,
                seq_len,
                start,
                end,
                0,
                None,
            )
    }

    pub fn evaluate_stage_loss_masked_prefix_vlm(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        start: usize,
        end: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, String> {
        self.model.forward_stage_loss_masked_prefix_vlm_no_grad(
            activations,
            masked_targets,
            seq_len,
            start,
            end,
            prefix_len,
            vlm_grid,
        )
    }
}

impl Drop for DeviceResidentStage {
    fn drop(&mut self) {
        self.pending_gradients.clear();
        self.optimizer_m.clear();
        self.optimizer_v.clear();
        self.model.params.clear();
        let _ = self.base_device.sync();
        self.base_device.memory_cleanup();
    }
}

pub fn validate_batch(
    config: &TransformerConfig,
    tokens: &[u32],
    targets: &[u32],
) -> Result<(), String> {
    if tokens.is_empty()
        || tokens.len() != targets.len()
        || tokens.len() > config.max_seq_len
        || tokens
            .iter()
            .chain(targets)
            .any(|&t| t as usize >= config.vocab_size)
    {
        return Err("Invalid sequence length or out-of-vocabulary token".into());
    }
    Ok(())
}

/// Computes the squared global L2 norm of all gradient tensors in `gradients`.
pub fn grad_norm_sq(gradients: &Weights) -> f64 {
    gradients
        .values()
        .map(|v| crate::compute::zig_kernels::grad_norm_sq_f64(v))
        .sum::<f64>()
}

/// Single-pass finiteness and squared L2 norm computation over CPU gradients.
/// Returns `None` when `gradients` is empty or any element / squared term is non-finite.
pub fn checked_grad_norm_sq(gradients: &Weights) -> Option<f64> {
    if gradients.is_empty() {
        return None;
    }
    let mut total = 0.0_f64;
    for vals in gradients.values() {
        for &v in vals {
            let sq_f32 = v * v;
            if !v.is_finite() || !sq_f32.is_finite() {
                return None;
            }
            let vf = f64::from(v);
            total += vf * vf;
        }
    }
    total.is_finite().then_some(total)
}

/// Checks that `gradients` is non-empty and every element and its square are finite.
pub fn check_gradients_finite(gradients: &Weights) -> bool {
    !gradients.is_empty()
        && gradients
            .values()
            .all(|g| crate::compute::zig_kernels::check_grad_sq_finite_f32(g))
}

/// Computes the multiplicative clip scale factor for a pre-clip `global_norm`
/// against `max_norm`. Returns `1.0` when clipping is disabled or not triggered.
pub fn compute_grad_clip_scale(global_norm: f64, max_norm: f64) -> f32 {
    if max_norm > 0.0 && max_norm.is_finite() && global_norm > max_norm && global_norm.is_finite() {
        (max_norm / global_norm) as f32
    } else {
        1.0
    }
}

/// Scales every tensor in `gradients` in-place by `scale`.
pub fn scale_gradients(gradients: &mut Weights, scale: f32) {
    if (scale - 1.0).abs() <= f32::EPSILON {
        return;
    }
    for grad in gradients.values_mut() {
        crate::compute::zig_kernels::scale_f32(grad, scale);
    }
}

/// Validates optimizer configuration, parameter shapes, and buffer finiteness
/// before mutating any weights or optimizer moments.
pub fn validate_adamw_inputs(
    weights: &Weights,
    gradients: &Weights,
    m: &Weights,
    v: &Weights,
    config: &TrainerConfig,
) -> Result<(), String> {
    if gradients.is_empty()
        || config.learning_rate <= 0.0
        || !config.learning_rate.is_finite()
        || !(0.0..1.0).contains(&config.beta1)
        || !(0.0..1.0).contains(&config.beta2)
        || config.eps <= 0.0
        || !config.eps.is_finite()
        || !config.weight_decay.is_finite()
    {
        return Err("Invalid optimizer configuration or empty gradients".into());
    }
    for (name, g) in gradients {
        let w = weights
            .get(name)
            .ok_or_else(|| format!("Unknown parameter {name}"))?;
        if g.len() != w.len()
            || !crate::compute::zig_kernels::check_finite_f32(w)
            || !crate::compute::zig_kernels::check_grad_sq_finite_f32(g)
            || m.get(name).is_some_and(|b| {
                b.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(b)
            })
            || v.get(name).is_some_and(|b| {
                b.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(b)
            })
        {
            return Err(format!("Invalid gradient/optimizer buffer for {name}"));
        }
    }
    Ok(())
}

/// One optimizer implementation shared by local and split training. Validate the
/// entire update before changing any weights or optimizer buffers.
pub fn adamw(
    weights: &mut Weights,
    gradients: &Weights,
    m: &mut Weights,
    v: &mut Weights,
    config: &TrainerConfig,
    step: usize,
) -> Result<(), String> {
    validate_adamw_inputs(weights, gradients, m, v, config)?;
    let b1 = config.beta1 as f32;
    let b2 = config.beta2 as f32;
    let one_minus_b1 = 1.0 - b1;
    let one_minus_b2 = 1.0 - b2;
    let inv_c1 = 1.0 / (1.0 - b1.powf((step + 1) as f32));
    let inv_c2 = 1.0 / (1.0 - b2.powf((step + 1) as f32));
    let lr = config.learning_rate as f32;
    let wd = config.weight_decay as f32;
    let eps = config.eps as f32;
    for (name, g) in gradients {
        let Some(w) = weights.get_mut(name) else {
            return Err(format!("Unknown parameter {name}"));
        };
        let ms = m.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        let vs = v.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        crate::compute::zig_kernels::try_adamw_step_f32(
            w,
            g,
            ms,
            vs,
            b1,
            one_minus_b1,
            b2,
            one_minus_b2,
            inv_c1,
            inv_c2,
            lr,
            wd,
            eps,
        )?;
    }
    Ok(())
}

/// Clips the global L2 norm of `gradients` in-place to at most `max_norm` when
/// `max_norm` is positive and finite. Always returns the pre-clip global L2 norm.
pub fn clip_grad_norm(gradients: &mut Weights, max_norm: f64) -> f64 {
    let norm = grad_norm_sq(gradients).sqrt();
    let scale = compute_grad_clip_scale(norm, max_norm);
    scale_gradients(gradients, scale);
    norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::{TransformerConfig, TransformerLm};

    #[test]
    fn chunked_head_loss_and_backward_matches_single_shot() {
        let config = TransformerConfig {
            vocab_size: 32,
            d_model: 16,
            num_heads: 4,
            num_kv_heads: 4,
            num_layers: 2,
            d_ff: 32,
            max_seq_len: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let model = TransformerLm::new(config.clone());
        let weights = model.export_weights();
        let dev = Device::flex();
        let stage = DifferentiableModel::new_for_stage(&config, &weights, dev, 1..2, false, true)
            .expect("stage init");

        let seq_len = 8;
        let activations: Vec<f32> = (0..seq_len * config.d_model)
            .map(|i| ((i as f32) * 0.037).sin() * 0.25)
            .collect();
        // Includes a fully-masked chunk [3..6] and a partial final chunk [6..8].
        let targets: Vec<i64> = vec![
            3,
            7,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            19,
            2,
        ];

        let run_with_chunk = |chunk: usize| {
            let input = stage
                .tensor(&activations, seq_len, config.d_model)
                .require_grad();
            let hidden = stage.layers(input.clone(), 1, 2);
            let (loss_t, grad_in_t, grads) = stage
                .head_loss_masked_backward_chunked(hidden, &input, &targets, true, Some(chunk))
                .expect("forward/backward");
            let loss = values(loss_t).expect("loss")[0];
            let grad_in = values(grad_in_t.expect("grad_in")).expect("grad_in values");
            let mut param_grads = Weights::new();
            for (k, v) in grads {
                param_grads.insert(k, values(v).expect("param grad values"));
            }
            (loss, grad_in, param_grads)
        };

        let (loss_ref, gin_ref, g_ref) = run_with_chunk(seq_len);
        let (loss_chk, gin_chk, g_chk) = run_with_chunk(3);

        assert!(
            (loss_ref - loss_chk).abs() < 1e-5,
            "loss mismatch: ref={loss_ref} chk={loss_chk}"
        );
        assert_eq!(gin_ref.len(), gin_chk.len());
        for (i, (&a, &b)) in gin_ref.iter().zip(gin_chk.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "grad_input[{i}] mismatch: ref={a} chk={b}"
            );
        }
        assert_eq!(g_ref.len(), g_chk.len());
        for (name, ref_vals) in &g_ref {
            let chk_vals = g_chk.get(name).expect("missing param grad");
            assert_eq!(ref_vals.len(), chk_vals.len(), "len mismatch for {name}");
            for (i, (&a, &b)) in ref_vals.iter().zip(chk_vals.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "grad {name}[{i}] mismatch: ref={a} chk={b}"
                );
            }
        }
    }

    #[test]
    fn gradient_checkpointing_off_and_amp_fp16_match_reference() {
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            d_ff: 32,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = crate::training::TransformerLm::new_seeded(cfg.clone(), 123);
        let weights = lm.export_weights();
        let tokens = [1u32, 3, 5, 7, 9, 11];
        let targets = [3u32, 5, 7, 9, 11, 13];

        assert!(!should_enable_gradient_checkpointing(&cfg, 2, false, None));

        let run = |ckpt: bool, amp: bool| -> (f32, Vec<f32>) {
            let mut m = DifferentiableModel::new_for_stage_with_checkpointing(
                &cfg,
                &weights,
                Device::flex(),
                0..2,
                true,
                true,
                ckpt,
            )
            .expect("build model");
            m.amp_fp16 = amp;
            let h = m.layers(m.embeddings(&tokens), 0, 2);
            let logits = m.head(h);
            let loss_t = m.loss(logits, &targets);
            let loss = values(loss_t.clone()).expect("loss")[0];
            let mut grads = loss_t.backward();
            let g_wq = m
                .params
                .get("layer_0.attn.w_q")
                .and_then(|p| p.grad_remove(&mut grads))
                .expect("w_q grad");
            (loss, values(g_wq).expect("g_wq values"))
        };

        let (loss_on, g_on) = run(true, false);
        let (loss_off, g_off) = run(false, false);
        assert!(
            (loss_on - loss_off).abs() < 1e-5,
            "checkpointing off loss mismatch: {loss_on} vs {loss_off}"
        );
        for (i, (&a, &b)) in g_on.iter().zip(g_off.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "checkpointing off grad[{i}] mismatch: {a} vs {b}"
            );
        }

        let (loss_amp, g_amp) = run(false, true);
        assert!(loss_amp.is_finite(), "AMP FP16 loss must be finite");
        assert!(
            (loss_amp - loss_off).abs() < 5e-2,
            "AMP FP16 loss diverged: {loss_amp} vs {loss_off}"
        );
        assert!(
            g_amp.iter().all(|v| v.is_finite()),
            "AMP FP16 gradients must be finite"
        );
    }
}
