//! Converts Zigma training checkpoints (`.zigma` / ZGS2) into standalone deployable models:
//! - **GGUF (`Q8_0` / `F32`)** — Llama-architecture GGUF v3 loadable by Zigma Agent, Inference, llama.cpp & Ollama
//! - **HuggingFace Safetensors (`FP16` / `FP32`)** — `model.safetensors` + `config.json` + optional `tokenizer.json`
//! - **Standalone Inference `.zigma`** — stripped of AdamW optimizer state (3x smaller)

use crate::agent::permissions::suggest_non_destructive_path;
use crate::inference::gguf_loader::export_f32_tensors_to_gguf;
use crate::training::{CheckpointManager, TransformerConfig};
use candle::quantized::gguf_file;
use candle::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Target deployable model format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    GgufQ8_0,
    GgufF32,
    SafetensorsF16,
    SafetensorsF32,
    ZigmaInferenceClean,
}

impl ExportFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::GgufQ8_0 => "GGUF (Q8_0 Quantized — Recommended)",
            Self::GgufF32 => "GGUF (F32 Lossless)",
            Self::SafetensorsF16 => "HuggingFace Safetensors (FP16 Bundle)",
            Self::SafetensorsF32 => "HuggingFace Safetensors (FP32 Bundle)",
            Self::ZigmaInferenceClean => "Clean Inference .zigma (No Optimizer State)",
        }
    }

    pub fn default_extension(self) -> &'static str {
        match self {
            Self::GgufQ8_0 | Self::GgufF32 => "gguf",
            Self::SafetensorsF16 | Self::SafetensorsF32 => "",
            Self::ZigmaInferenceClean => "zigma",
        }
    }
}

/// Metadata preview of a checkpoint before conversion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointExportPreview {
    pub checkpoint_path: String,
    pub step: usize,
    pub loss: f32,
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub param_count: u64,
    pub est_gguf_q8_mib: f64,
    pub est_safetensors_f16_mib: f64,
    pub est_f32_mib: f64,
}

/// Request payload for converting a checkpoint into a deployable model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelExportRequest {
    pub checkpoint_path: PathBuf,
    pub output_path: PathBuf,
    pub model_name: String,
    pub format: ExportFormat,
    pub tokenizer_path: Option<PathBuf>,
    pub overwrite: bool,
}

/// Completed export report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelExportSummary {
    pub output_path: PathBuf,
    pub model_file_path: PathBuf,
    pub format: ExportFormat,
    pub tensor_count: usize,
    pub param_count: u64,
    pub output_bytes: u64,
    pub elapsed_ms: f64,
    pub tokenizer_copied: bool,
}

/// Transposes a row-major `[rows, cols]` matrix into `[cols, rows]`.
fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if data.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "Tensor length {} does not match [{rows}, {cols}]",
            data.len()
        ));
    }
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        let src_row = r * cols;
        for c in 0..cols {
            if let (Some(&val), Some(dst)) = (data.get(src_row + c), out.get_mut(c * rows + r)) {
                *dst = val;
            }
        }
    }
    Ok(out)
}

fn estimate_params(cfg: &TransformerConfig) -> u64 {
    let emb = (cfg.vocab_size as u64) * (cfg.d_model as u64);
    let lm_head = emb;
    let head_dim = cfg.d_model / cfg.num_heads.max(1);
    let kv_dim = (cfg.num_kv_heads as u64) * (head_dim as u64);
    let per_layer = 2 * (cfg.d_model as u64) * (cfg.d_model as u64)
        + 2 * (cfg.d_model as u64) * kv_dim
        + 3 * (cfg.d_model as u64) * (cfg.d_ff as u64)
        + 2 * (cfg.d_model as u64);
    emb + lm_head + (cfg.num_layers as u64) * per_layer + (cfg.d_model as u64)
}

/// Inspects a `.zigma` checkpoint and returns architecture + size estimates for export.
pub fn inspect_checkpoint_for_export(path: &Path) -> Result<CheckpointExportPreview, String> {
    let meta = CheckpointManager::load_metadata(path)
        .map_err(|e| format!("Failed loading checkpoint metadata {}: {e}", path.display()))?;
    let cfg = &meta.config;
    let params = estimate_params(cfg);
    let mib = 1024.0 * 1024.0;
    Ok(CheckpointExportPreview {
        checkpoint_path: path.display().to_string(),
        step: meta.step,
        loss: meta.loss,
        vocab_size: cfg.vocab_size,
        d_model: cfg.d_model,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads,
        d_ff: cfg.d_ff,
        max_seq_len: cfg.max_seq_len,
        param_count: params,
        est_gguf_q8_mib: (params as f64 * 1.07) / mib,
        est_safetensors_f16_mib: (params as f64 * 2.0) / mib,
        est_f32_mib: (params as f64 * 4.0) / mib,
    })
}

type NamedF32Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Builds Llama-standard `[out, in]` named tensors from Zigma `TransformerLm` weights.
fn build_llama_named_tensors(
    cfg: &TransformerConfig,
    weights: &HashMap<String, Vec<f32>>,
    gguf_naming: bool,
) -> Result<NamedF32Tensors, String> {
    let mut out = HashMap::new();
    let get = |k: &str| -> Result<&Vec<f32>, String> {
        weights
            .get(k)
            .ok_or_else(|| format!("Checkpoint missing required tensor '{k}'"))
    };

    let emb = get("token_embeddings")?;
    if emb.len() != cfg.vocab_size * cfg.d_model {
        return Err(format!(
            "token_embeddings length {} != {}x{}",
            emb.len(),
            cfg.vocab_size,
            cfg.d_model
        ));
    }
    let emb_key = if gguf_naming {
        "token_embd.weight"
    } else {
        "model.embed_tokens.weight"
    };
    out.insert(
        emb_key.into(),
        (vec![cfg.vocab_size, cfg.d_model], emb.clone()),
    );

    let norm_out = get("final_norm.gamma")?;
    let norm_key = if gguf_naming {
        "output_norm.weight"
    } else {
        "model.norm.weight"
    };
    out.insert(norm_key.into(), (vec![cfg.d_model], norm_out.clone()));

    // lm_head in Zigma is [d_model, vocab_size] -> transpose to [vocab_size, d_model]
    let lm_head_t = transpose_2d(get("lm_head")?, cfg.d_model, cfg.vocab_size)?;
    let lm_key = if gguf_naming {
        "output.weight"
    } else {
        "lm_head.weight"
    };
    out.insert(
        lm_key.into(),
        (vec![cfg.vocab_size, cfg.d_model], lm_head_t),
    );

    let head_dim = cfg.d_model / cfg.num_heads.max(1);
    let kv_dim = cfg.num_kv_heads * head_dim;

    for i in 0..cfg.num_layers {
        let n1 = get(&format!("layer_{i}.norm1.gamma"))?;
        let n2 = get(&format!("layer_{i}.norm2.gamma"))?;
        let wq = transpose_2d(
            get(&format!("layer_{i}.attn.w_q"))?,
            cfg.d_model,
            cfg.d_model,
        )?;
        let wk = transpose_2d(get(&format!("layer_{i}.attn.w_k"))?, cfg.d_model, kv_dim)?;
        let wv = transpose_2d(get(&format!("layer_{i}.attn.w_v"))?, cfg.d_model, kv_dim)?;
        let wo = transpose_2d(
            get(&format!("layer_{i}.attn.w_out"))?,
            cfg.d_model,
            cfg.d_model,
        )?;
        let wg = transpose_2d(
            get(&format!("layer_{i}.mlp.w_gate"))?,
            cfg.d_model,
            cfg.d_ff,
        )?;
        let wu = transpose_2d(get(&format!("layer_{i}.mlp.w_up"))?, cfg.d_model, cfg.d_ff)?;
        let wd = transpose_2d(
            get(&format!("layer_{i}.mlp.w_down"))?,
            cfg.d_ff,
            cfg.d_model,
        )?;

        if gguf_naming {
            out.insert(
                format!("blk.{i}.attn_norm.weight"),
                (vec![cfg.d_model], n1.clone()),
            );
            out.insert(
                format!("blk.{i}.ffn_norm.weight"),
                (vec![cfg.d_model], n2.clone()),
            );
            out.insert(
                format!("blk.{i}.attn_q.weight"),
                (vec![cfg.d_model, cfg.d_model], wq),
            );
            out.insert(
                format!("blk.{i}.attn_k.weight"),
                (vec![kv_dim, cfg.d_model], wk),
            );
            out.insert(
                format!("blk.{i}.attn_v.weight"),
                (vec![kv_dim, cfg.d_model], wv),
            );
            out.insert(
                format!("blk.{i}.attn_output.weight"),
                (vec![cfg.d_model, cfg.d_model], wo),
            );
            out.insert(
                format!("blk.{i}.ffn_gate.weight"),
                (vec![cfg.d_ff, cfg.d_model], wg),
            );
            out.insert(
                format!("blk.{i}.ffn_up.weight"),
                (vec![cfg.d_ff, cfg.d_model], wu),
            );
            out.insert(
                format!("blk.{i}.ffn_down.weight"),
                (vec![cfg.d_model, cfg.d_ff], wd),
            );
        } else {
            out.insert(
                format!("model.layers.{i}.input_layernorm.weight"),
                (vec![cfg.d_model], n1.clone()),
            );
            out.insert(
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                (vec![cfg.d_model], n2.clone()),
            );
            out.insert(
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                (vec![cfg.d_model, cfg.d_model], wq),
            );
            out.insert(
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                (vec![kv_dim, cfg.d_model], wk),
            );
            out.insert(
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                (vec![kv_dim, cfg.d_model], wv),
            );
            out.insert(
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                (vec![cfg.d_model, cfg.d_model], wo),
            );
            out.insert(
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                (vec![cfg.d_ff, cfg.d_model], wg),
            );
            out.insert(
                format!("model.layers.{i}.mlp.up_proj.weight"),
                (vec![cfg.d_ff, cfg.d_model], wu),
            );
            out.insert(
                format!("model.layers.{i}.mlp.down_proj.weight"),
                (vec![cfg.d_model, cfg.d_ff], wd),
            );
        }
    }
    Ok(out)
}

/// Converts a Zigma `.zigma` checkpoint into a standalone deployable model (GGUF, HF Safetensors, or clean `.zigma`).
pub fn export_checkpoint_to_model(req: &ModelExportRequest) -> Result<ModelExportSummary, String> {
    let t0 = std::time::Instant::now();
    let ckpt = CheckpointManager::load(&req.checkpoint_path).map_err(|e| {
        format!(
            "Failed loading source checkpoint {}: {e}",
            req.checkpoint_path.display()
        )
    })?;
    ckpt.config
        .validate()
        .map_err(|e| format!("Invalid checkpoint TransformerConfig: {e}"))?;

    let cfg = &ckpt.config;
    let param_count = estimate_params(cfg);
    let model_name = if req.model_name.trim().is_empty() {
        "zigma-model".to_string()
    } else {
        req.model_name.trim().to_string()
    };

    let target_path = if req.overwrite {
        req.output_path.clone()
    } else {
        suggest_non_destructive_path(&req.output_path)
    };

    let mut tokenizer_copied = false;

    match req.format {
        ExportFormat::GgufQ8_0 | ExportFormat::GgufF32 => {
            let quantize = req.format == ExportFormat::GgufQ8_0;
            let tensors = build_llama_named_tensors(cfg, &ckpt.weights, true)?;
            let head_dim = cfg.d_model / cfg.num_heads;
            let mut metadata: Vec<(&str, gguf_file::Value)> = vec![
                (
                    "general.architecture",
                    gguf_file::Value::String("llama".into()),
                ),
                ("general.name", gguf_file::Value::String(model_name)),
                (
                    "general.file_type",
                    gguf_file::Value::U32(if quantize { 7 } else { 0 }),
                ),
                (
                    "llama.context_length",
                    gguf_file::Value::U32(cfg.max_seq_len as u32),
                ),
                (
                    "llama.embedding_length",
                    gguf_file::Value::U32(cfg.d_model as u32),
                ),
                (
                    "llama.block_count",
                    gguf_file::Value::U32(cfg.num_layers as u32),
                ),
                (
                    "llama.feed_forward_length",
                    gguf_file::Value::U32(cfg.d_ff as u32),
                ),
                (
                    "llama.attention.head_count",
                    gguf_file::Value::U32(cfg.num_heads as u32),
                ),
                (
                    "llama.attention.head_count_kv",
                    gguf_file::Value::U32(cfg.num_kv_heads as u32),
                ),
                (
                    "llama.rope.dimension_count",
                    gguf_file::Value::U32(head_dim as u32),
                ),
                (
                    "llama.rope.freq_base",
                    gguf_file::Value::F32(cfg.rope_theta),
                ),
                (
                    "llama.attention.layer_norm_rms_epsilon",
                    gguf_file::Value::F32(cfg.rms_norm_eps),
                ),
                (
                    "llama.vocab_size",
                    gguf_file::Value::U32(cfg.vocab_size as u32),
                ),
            ];

            // Embed token list into GGUF if a tokenizer.json is supplied
            if let Some(ref tok_path) = req.tokenizer_path.as_ref().filter(|p| p.is_file()) {
                if let Ok(tok) = tokenizers::Tokenizer::from_file(tok_path) {
                    let vocab = tok.get_vocab(true);
                    let mut id_to_tok = vec![String::new(); cfg.vocab_size];
                    for (t_str, id) in vocab {
                        if let Some(slot) = id_to_tok.get_mut(id as usize) {
                            *slot = t_str;
                        }
                    }
                    let gguf_tokens: Vec<gguf_file::Value> = id_to_tok
                        .into_iter()
                        .map(gguf_file::Value::String)
                        .collect();
                    metadata.push((
                        "tokenizer.ggml.model",
                        gguf_file::Value::String("gpt2".into()),
                    ));
                    metadata.push((
                        "tokenizer.ggml.tokens",
                        gguf_file::Value::Array(gguf_tokens),
                    ));
                    tokenizer_copied = true;
                }
            }

            // Write atomically via sibling .tmp then rename
            let tmp_path = target_path.with_extension("gguf.tmp");
            let tensor_count =
                export_f32_tensors_to_gguf(&tmp_path, &metadata, &tensors, quantize)?;
            std::fs::rename(&tmp_path, &target_path).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("Failed finalizing GGUF {}: {e}", target_path.display())
            })?;
            // Also copy sibling tokenizer.json alongside GGUF if provided
            if let Some(ref tok_path) = req.tokenizer_path.as_ref().filter(|p| p.is_file()) {
                if let Some(parent) = target_path.parent() {
                    let sibling = parent.join("tokenizer.json");
                    if !sibling.exists() || req.overwrite {
                        let _ = std::fs::copy(tok_path, &sibling);
                    }
                }
            }
            let output_bytes = std::fs::metadata(&target_path)
                .map(|m| m.len())
                .unwrap_or(0);
            Ok(ModelExportSummary {
                output_path: target_path.clone(),
                model_file_path: target_path,
                format: req.format,
                tensor_count,
                param_count,
                output_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                tokenizer_copied,
            })
        }
        ExportFormat::SafetensorsF16 | ExportFormat::SafetensorsF32 => {
            std::fs::create_dir_all(&target_path).map_err(|e| {
                format!(
                    "Failed creating Safetensors model directory {}: {e}",
                    target_path.display()
                )
            })?;
            let dtype = if req.format == ExportFormat::SafetensorsF16 {
                DType::F16
            } else {
                DType::F32
            };
            let named = build_llama_named_tensors(cfg, &ckpt.weights, false)?;
            let mut candle_tensors: HashMap<String, Tensor> = HashMap::with_capacity(named.len());
            for (name, (dims, data)) in &named {
                let t = Tensor::from_slice(data, dims.as_slice(), &Device::Cpu)
                    .and_then(|x| {
                        if dtype != DType::F32 {
                            x.to_dtype(dtype)
                        } else {
                            Ok(x)
                        }
                    })
                    .map_err(|e| format!("Failed building tensor {name}: {e}"))?;
                candle_tensors.insert(name.clone(), t);
            }
            let model_file = target_path.join("model.safetensors");
            let tmp_model = target_path.join("model.safetensors.tmp");
            candle::safetensors::save(&candle_tensors, &tmp_model)
                .map_err(|e| format!("Failed saving safetensors {}: {e}", tmp_model.display()))?;
            std::fs::rename(&tmp_model, &model_file).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_model);
                format!("Failed finalizing {}: {e}", model_file.display())
            })?;

            let hf_config = serde_json::json!({
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.d_model,
                "intermediate_size": cfg.d_ff,
                "num_hidden_layers": cfg.num_layers,
                "num_attention_heads": cfg.num_heads,
                "num_key_value_heads": cfg.num_kv_heads,
                "max_position_embeddings": cfg.max_seq_len,
                "rms_norm_eps": cfg.rms_norm_eps,
                "rope_theta": cfg.rope_theta,
                "tie_word_embeddings": false,
                "torch_dtype": if dtype == DType::F16 { "float16" } else { "float32" },
                "zigma_model_name": model_name,
            });
            let cfg_bytes = serde_json::to_vec_pretty(&hf_config)
                .map_err(|e| format!("Failed serializing config.json: {e}"))?;
            crate::training::write_file_atomic(&target_path.join("config.json"), &cfg_bytes)
                .map_err(|e| format!("Failed writing config.json: {e}"))?;

            if let Some(ref tok_path) = req.tokenizer_path.as_ref().filter(|p| p.is_file()) {
                std::fs::copy(tok_path, target_path.join("tokenizer.json"))
                    .map_err(|e| format!("Failed copying tokenizer.json: {e}"))?;
                tokenizer_copied = true;
            }

            let output_bytes = std::fs::metadata(&model_file).map(|m| m.len()).unwrap_or(0);
            Ok(ModelExportSummary {
                output_path: target_path,
                model_file_path: model_file,
                format: req.format,
                tensor_count: candle_tensors.len(),
                param_count,
                output_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                tokenizer_copied,
            })
        }
        ExportFormat::ZigmaInferenceClean => {
            let parent_dir = target_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            std::fs::create_dir_all(parent_dir)
                .map_err(|e| format!("Failed creating output dir {}: {e}", parent_dir.display()))?;
            let mut clean = ckpt.clone();
            clean.optimizer_m.clear();
            clean.optimizer_v.clear();
            let mgr = CheckpointManager::new(parent_dir)
                .map_err(|e| format!("Failed opening CheckpointManager: {e}"))?;
            let saved_path = mgr.save(&clean).map_err(|e| {
                format!(
                    "Failed saving clean inference checkpoint {}: {e}",
                    target_path.display()
                )
            })?;
            if saved_path != target_path {
                std::fs::rename(&saved_path, &target_path).map_err(|e| {
                    format!(
                        "Failed renaming {} -> {}: {e}",
                        saved_path.display(),
                        target_path.display()
                    )
                })?;
            }
            if let Some(ref tok_path) = req.tokenizer_path.as_ref().filter(|p| p.is_file()) {
                let sibling = parent_dir.join("tokenizer.json");
                if !sibling.exists() || req.overwrite {
                    let _ = std::fs::copy(tok_path, &sibling);
                    tokenizer_copied = true;
                }
            }
            let output_bytes = std::fs::metadata(&target_path)
                .map(|m| m.len())
                .unwrap_or(0);
            Ok(ModelExportSummary {
                output_path: target_path.clone(),
                model_file_path: target_path,
                format: req.format,
                tensor_count: clean.weights.len(),
                param_count,
                output_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                tokenizer_copied,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{TrainingCheckpoint, TransformerLm};

    #[test]
    fn exports_zigma_checkpoint_to_gguf_safetensors_and_clean_zigma() {
        let dir =
            std::env::temp_dir().join(format!("zigma_model_export_test_{}", crate::db::now_ms()));
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = TransformerConfig::micro_config();
        let model = TransformerLm::new(cfg.clone());
        let ckpt = TrainingCheckpoint {
            resume: Default::default(),
            step: 10,
            epoch: 1,
            loss: 2.34,
            validation_loss: None,
            learning_rate: 1e-4,
            dataset_cursor: 0,
            config: cfg,
            weights: model.export_weights(),
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-02T00:00:00Z".into(),
        };
        let mgr = CheckpointManager::new(&dir).unwrap();
        let ckpt_path = mgr.save(&ckpt).unwrap();

        let preview = inspect_checkpoint_for_export(&ckpt_path).unwrap();
        assert_eq!(preview.step, 10);
        assert_eq!(preview.d_model, 64);

        // 1. Export to Q8_0 GGUF & verify header
        let gguf_out = dir.join("micro_q8.gguf");
        let gguf_sum = export_checkpoint_to_model(&ModelExportRequest {
            checkpoint_path: ckpt_path.clone(),
            output_path: gguf_out.clone(),
            model_name: "zigma-micro".into(),
            format: ExportFormat::GgufQ8_0,
            tokenizer_path: None,
            overwrite: true,
        })
        .unwrap();
        assert!(gguf_sum.model_file_path.is_file());
        let meta = crate::inference::gguf_loader::inspect_gguf_metadata(&gguf_out).unwrap();
        assert_eq!(meta.architecture, "llama");
        assert_eq!(meta.block_count, Some(2));

        // Verify exported GGUF actually loads into Candle's quantized_llama and runs a forward pass
        let gguf_file = std::fs::File::open(&gguf_out).unwrap();
        let mut reader = std::io::BufReader::new(gguf_file);
        let content = gguf_file::Content::read(&mut reader).unwrap();
        assert_eq!(
            content
                .metadata
                .get("llama.rope.dimension_count")
                .and_then(|v| v.to_u32().ok()),
            Some((preview.d_model / preview.num_heads) as u32)
        );
        let mut llama = candle_transformers::models::quantized_llama::ModelWeights::from_gguf(
            content,
            &mut reader,
            &Device::Cpu,
        )
        .expect("exported GGUF must load via quantized_llama::ModelWeights::from_gguf");
        let input = Tensor::new(&[1u32, 2u32], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let logits = llama
            .forward(&input, 0)
            .expect("exported GGUF forward pass must succeed");
        assert_eq!(logits.dim(logits.rank() - 1).unwrap(), preview.vocab_size);

        // 2. Export to HuggingFace Safetensors FP16 bundle
        let st_dir = dir.join("micro_hf");
        let st_sum = export_checkpoint_to_model(&ModelExportRequest {
            checkpoint_path: ckpt_path.clone(),
            output_path: st_dir.clone(),
            model_name: "zigma-micro-hf".into(),
            format: ExportFormat::SafetensorsF16,
            tokenizer_path: None,
            overwrite: true,
        })
        .unwrap();
        assert!(st_sum.model_file_path.is_file());
        assert!(st_dir.join("config.json").is_file());
        assert!(crate::inference::model_loader::is_llm_safetensors(
            &st_sum.model_file_path
        ));

        // 3. Export to Clean Inference .zigma
        let clean_out = dir.join("micro_clean.zigma");
        let clean_sum = export_checkpoint_to_model(&ModelExportRequest {
            checkpoint_path: ckpt_path,
            output_path: clean_out.clone(),
            model_name: "zigma-micro-clean".into(),
            format: ExportFormat::ZigmaInferenceClean,
            tokenizer_path: None,
            overwrite: true,
        })
        .unwrap();
        assert!(clean_sum.model_file_path.is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
