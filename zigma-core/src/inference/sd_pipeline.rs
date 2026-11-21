use candle::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    ddim::DDIMSchedulerConfig,
    euler_ancestral_discrete::EulerAncestralDiscreteSchedulerConfig,
    schedulers::{Scheduler, SchedulerConfig},
    unet_2d::UNet2DConditionModel,
    vae::AutoEncoderKL,
    StableDiffusionConfig,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, PaddingParams, PaddingStrategy, TruncationParams};

pub struct SdGenerationParams {
    pub model_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg_scale: f64,
    pub sampler: String,
    pub seed: u64,
    pub cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub worker_endpoint: Option<String>,
}

pub struct SdImageBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct SdGenerationOutput {
    pub image: SdImageBuffer,
    pub device_label: String,
    pub architecture: String,
}

fn select_candle_device() -> (Device, DType, &'static str) {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, DType::F16, "Apple M4 Metal (Candle FP16)");
        }
    }
    (Device::Cpu, DType::F32, "CPU (Candle FP32)")
}

pub fn select_worker_device() -> (Device, DType, &'static str) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, DType::F16, "NVIDIA CUDA (FP16)");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, DType::F16, "Apple Metal (FP16)");
        }
    }
    (Device::Cpu, DType::F32, "Worker CPU (FP32)")
}

pub fn sd15_unet_config(
) -> candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModelConfig {
    use candle_transformers::models::stable_diffusion::unet_2d::{
        BlockConfig, UNet2DConditionModelConfig,
    };
    UNet2DConditionModelConfig {
        blocks: vec![
            BlockConfig {
                out_channels: 320,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 640,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: None,
                attention_head_dim: 8,
            },
        ],
        center_input_sample: false,
        cross_attention_dim: 768,
        downsample_padding: 1,
        flip_sin_to_cos: true,
        freq_shift: 0.,
        layers_per_block: 2,
        mid_block_scale_factor: 1.,
        norm_eps: 1e-5,
        norm_num_groups: 32,
        sliced_attention_size: None,
        use_linear_projection: false,
    }
}

pub fn sdxl_unet_config(
    sliced_attention_size: Option<usize>,
) -> candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModelConfig {
    use candle_transformers::models::stable_diffusion::unet_2d::{
        BlockConfig, UNet2DConditionModelConfig,
    };
    UNet2DConditionModelConfig {
        blocks: vec![
            BlockConfig {
                out_channels: 320,
                use_cross_attn: None,
                attention_head_dim: 5,
            },
            BlockConfig {
                out_channels: 640,
                use_cross_attn: Some(2),
                attention_head_dim: 10,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: Some(10),
                attention_head_dim: 20,
            },
        ],
        center_input_sample: false,
        cross_attention_dim: 2048,
        downsample_padding: 1,
        flip_sin_to_cos: true,
        freq_shift: 0.,
        layers_per_block: 2,
        mid_block_scale_factor: 1.,
        norm_eps: 1e-5,
        norm_num_groups: 32,
        sliced_attention_size,
        use_linear_projection: true,
    }
}

fn remap_sdxl_unet_key(ldm_key: &str) -> String {
    let k = ldm_key
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(ldm_key);

    if let Some(rest) = k.strip_prefix("time_embed.0.") {
        return format!("time_embedding.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embed.2.") {
        return format!("time_embedding.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("input_blocks.0.0.") {
        return format!("conv_in.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.0.") {
        return format!("conv_norm_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.2.") {
        return format!("conv_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.0.") {
        return remap_unet_inner(&format!("mid_block.resnets.0.{rest}"));
    }
    if let Some(rest) = k.strip_prefix("middle_block.1.") {
        return format!("mid_block.attentions.0.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.2.") {
        return remap_unet_inner(&format!("mid_block.resnets.1.{rest}"));
    }

    if let Some(rest) = k.strip_prefix("input_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if (1..=8).contains(&idx) {
                    let block_id = (idx - 1) / 3;
                    let layer_id = (idx - 1) % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if layer_id == 2 && sub_str == "0" {
                            let tail = tail.strip_prefix("op.").unwrap_or(tail);
                            return format!("down_blocks.{block_id}.downsamplers.0.conv.{tail}");
                        } else if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "down_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            return format!("down_blocks.{block_id}.attentions.{layer_id}.{tail}");
                        }
                    }
                }
            }
        }
    }

    if let Some(rest) = k.strip_prefix("output_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx <= 8 {
                    let block_id = idx / 3;
                    let layer_id = idx % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "up_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            if block_id == 2 {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            } else if layer_id == 2 {
                                return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                            } else {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            }
                        } else if sub_str == "2" {
                            return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                        }
                    }
                }
            }
        }
    }

    remap_unet_inner(k)
}

fn insert_sdxl_clip2_tensor(
    map: &mut HashMap<String, Tensor>,
    raw_name: &str,
    t: Tensor,
) -> Result<(), String> {
    let Some(rest) = raw_name.strip_prefix("conditioner.embedders.1.model.") else {
        return Ok(());
    };
    if rest == "token_embedding.weight" {
        map.insert("text_model.embeddings.token_embedding.weight".into(), t);
    } else if rest == "positional_embedding" {
        map.insert("text_model.embeddings.position_embedding.weight".into(), t);
    } else if let Some(ln) = rest.strip_prefix("ln_final.") {
        map.insert(format!("text_model.final_layer_norm.{ln}"), t);
    } else if let Some(rb_rest) = rest.strip_prefix("transformer.resblocks.") {
        if let Some((layer_str, tail)) = rb_rest.split_once('.') {
            let prefix = format!("text_model.encoder.layers.{layer_str}");
            if let Some(ln) = tail.strip_prefix("ln_1.") {
                map.insert(format!("{prefix}.layer_norm1.{ln}"), t);
            } else if let Some(ln) = tail.strip_prefix("ln_2.") {
                map.insert(format!("{prefix}.layer_norm2.{ln}"), t);
            } else if let Some(fc) = tail.strip_prefix("mlp.c_fc.") {
                map.insert(format!("{prefix}.mlp.fc1.{fc}"), t);
            } else if let Some(fc) = tail.strip_prefix("mlp.c_proj.") {
                map.insert(format!("{prefix}.mlp.fc2.{fc}"), t);
            } else if let Some(out) = tail.strip_prefix("attn.out_proj.") {
                map.insert(format!("{prefix}.self_attn.out_proj.{out}"), t);
            } else if tail == "attn.in_proj_weight" || tail == "attn.in_proj_bias" {
                let suffix = if tail.ends_with("weight") {
                    "weight"
                } else {
                    "bias"
                };
                let chunks = t.chunk(3, 0).map_err(|e| e.to_string())?;
                if chunks.len() == 3 {
                    map.insert(
                        format!("{prefix}.self_attn.q_proj.{suffix}"),
                        chunks[0].clone(),
                    );
                    map.insert(
                        format!("{prefix}.self_attn.k_proj.{suffix}"),
                        chunks[1].clone(),
                    );
                    map.insert(
                        format!("{prefix}.self_attn.v_proj.{suffix}"),
                        chunks[2].clone(),
                    );
                }
            }
        }
    }
    Ok(())
}

pub fn load_unet_from_safetensors(
    model_path: &Path,
    lora_path: Option<&Path>,
    lora_scale: f32,
    device: &Device,
    dtype: DType,
) -> Result<UNet2DConditionModel, String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(model_path) }
        .map_err(|e| format!("Failed to mmap safetensors {}: {e}", model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let mut unet_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let tensor = mmap.load(name, device).map_err(|e| e.to_string())?;
            let mut t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            let mapped = if is_sdxl {
                if (name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight"))
                    && t.rank() == 4
                {
                    if let Ok((oc, ic, 1, 1)) = t.dims4() {
                        t = t.reshape((oc, ic)).map_err(|e| e.to_string())?;
                    }
                }
                remap_sdxl_unet_key(name)
            } else {
                remap_unet_key(name)
            };
            unet_map.insert(mapped, t);
        }
    }
    if unet_map.is_empty() {
        return Err(format!(
            "No model.diffusion_model.* tensors in {}",
            model_path.display()
        ));
    }
    if let Some(lora) = lora_path {
        if lora.is_file() {
            let mut empty_clip = HashMap::new();
            let _ = apply_lora_to_maps(
                lora,
                lora_scale,
                &mut empty_clip,
                &mut unet_map,
                device,
                dtype,
            )?;
        }
    }
    let vs_unet = VarBuilder::from_tensors(unet_map, dtype, device);
    let cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    UNet2DConditionModel::new(vs_unet, 4, 4, false, cfg)
        .map_err(|e| format!("Failed to build UNet2D: {e}"))
}

pub fn tensor_to_f32_le_bytes(t: &Tensor) -> Result<Vec<u8>, String> {
    let data = t
        .to_dtype(DType::F32)
        .and_then(|x| x.to_device(&Device::Cpu))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

pub fn f32_le_bytes_to_tensor(
    bytes: &[u8],
    shape: &[usize],
    device: &Device,
    dtype: DType,
) -> Result<Tensor, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("Invalid f32 byte buffer length".into());
    }
    let mut floats = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        floats.push(f32::from_le_bytes(*chunk));
    }
    Tensor::from_vec(floats, shape, device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| e.to_string())
}

fn load_clip_tokenizer() -> Result<tokenizers::Tokenizer, String> {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::var_os("ZIGMA_CLIP_TOKENIZER_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(PathBuf::from("assets/clip_tokenizer"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        candidates.push(PathBuf::from(ws).join("assets/clip_tokenizer"));
    }
    let dir = candidates
        .into_iter()
        .find(|d| d.join("vocab.json").is_file() && d.join("merges.txt").is_file())
        .ok_or_else(|| {
            "CLIP tokenizer vocab.json / merges.txt not found in assets/clip_tokenizer".to_string()
        })?;

    let bpe = BPE::from_file(
        &dir.join("vocab.json").to_string_lossy(),
        &dir.join("merges.txt").to_string_lossy(),
    )
    .build()
    .map_err(|e| format!("Failed to build CLIP BPE tokenizer: {e}"))?;

    let mut tok = tokenizers::Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tok.add_special_tokens(&[
        AddedToken::from("<|startoftext|>", true),
        AddedToken::from("<|endoftext|>", true),
    ]);
    let _ = tok.with_truncation(Some(TruncationParams {
        max_length: 75,
        ..Default::default()
    }));
    tok.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::Fixed(77),
        pad_id: 49407,
        pad_token: "<|endoftext|>".into(),
        ..Default::default()
    }));
    Ok(tok)
}

fn encode_clip_prompt(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    device: &Device,
) -> Result<Tensor, String> {
    let bos = 49406u32;
    let eos = 49407u32;
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("CLIP encode error: {e}"))?;
    let mut ids = Vec::with_capacity(77);
    ids.push(bos);
    for &id in enc.get_ids().iter().take(75) {
        ids.push(id);
    }
    while ids.len() < 77 {
        ids.push(eos);
    }
    let input = Tensor::new(ids.as_slice(), device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("CLIP tensor error: {e}"))?;
    clip.forward(&input)
        .map_err(|e| format!("CLIP forward error: {e}"))
}

fn remap_vae_key(ldm_key: &str) -> String {
    let mut k = ldm_key
        .strip_prefix("first_stage_model.")
        .unwrap_or(ldm_key)
        .to_string();
    k = k.replace("encoder.norm_out.", "encoder.conv_norm_out.");
    k = k.replace("decoder.norm_out.", "decoder.conv_norm_out.");
    k = k.replace(".nin_shortcut.", ".conv_shortcut.");

    // Mid blocks
    for prefix in ["encoder.mid", "decoder.mid"] {
        k = k.replace(
            &format!("{prefix}.block_1."),
            &format!("{prefix}_block.resnets.0."),
        );
        k = k.replace(
            &format!("{prefix}.block_2."),
            &format!("{prefix}_block.resnets.1."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.norm."),
            &format!("{prefix}_block.attentions.0.group_norm."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.q."),
            &format!("{prefix}_block.attentions.0.to_q."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.k."),
            &format!("{prefix}_block.attentions.0.to_k."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.v."),
            &format!("{prefix}_block.attentions.0.to_v."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.proj_out."),
            &format!("{prefix}_block.attentions.0.to_out.0."),
        );
    }

    // Encoder down blocks
    for i in 0..4 {
        k = k.replace(
            &format!("encoder.down.{i}.block."),
            &format!("encoder.down_blocks.{i}.resnets."),
        );
        k = k.replace(
            &format!("encoder.down.{i}.downsample."),
            &format!("encoder.down_blocks.{i}.downsamplers.0."),
        );
    }

    // Decoder up blocks (LDM reverses order 3..0 -> Diffusers 0..3)
    for i in 0..4 {
        let rev = 3 - i;
        k = k.replace(
            &format!("decoder.up.{i}.block."),
            &format!("decoder.up_blocks.{rev}.resnets."),
        );
        k = k.replace(
            &format!("decoder.up.{i}.upsample."),
            &format!("decoder.up_blocks.{rev}.upsamplers.0."),
        );
    }

    k
}

fn remap_unet_inner(s: &str) -> String {
    s.replace(".in_layers.0.", ".norm1.")
        .replace(".in_layers.2.", ".conv1.")
        .replace(".out_layers.0.", ".norm2.")
        .replace(".out_layers.3.", ".conv2.")
        .replace(".emb_layers.1.", ".time_emb_proj.")
        .replace(".skip_connection.", ".conv_shortcut.")
}

fn remap_unet_key(ldm_key: &str) -> String {
    let k = ldm_key
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(ldm_key);

    if let Some(rest) = k.strip_prefix("time_embed.0.") {
        return format!("time_embedding.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embed.2.") {
        return format!("time_embedding.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("input_blocks.0.0.") {
        return format!("conv_in.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.0.") {
        return format!("conv_norm_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.2.") {
        return format!("conv_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.0.") {
        return remap_unet_inner(&format!("mid_block.resnets.0.{rest}"));
    }
    if let Some(rest) = k.strip_prefix("middle_block.1.") {
        return format!("mid_block.attentions.0.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.2.") {
        return remap_unet_inner(&format!("mid_block.resnets.1.{rest}"));
    }

    if let Some(rest) = k.strip_prefix("input_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if (1..=11).contains(&idx) {
                    let block_id = (idx - 1) / 3;
                    let layer_id = (idx - 1) % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if layer_id == 2 && sub_str == "0" {
                            let tail = tail.strip_prefix("op.").unwrap_or(tail);
                            return format!("down_blocks.{block_id}.downsamplers.0.conv.{tail}");
                        } else if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "down_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            return format!("down_blocks.{block_id}.attentions.{layer_id}.{tail}");
                        }
                    }
                }
            }
        }
    }

    if let Some(rest) = k.strip_prefix("output_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx <= 11 {
                    let block_id = idx / 3;
                    let layer_id = idx % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "up_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            if block_id == 0 {
                                return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                            } else {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            }
                        } else if sub_str == "2" {
                            return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                        }
                    }
                }
            }
        }
    }

    remap_unet_inner(k)
}

fn apply_lora_to_maps(
    lora_path: &Path,
    scale: f32,
    clip_map: &mut HashMap<String, Tensor>,
    unet_map: &mut HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<usize, String> {
    if scale.abs() < 1e-6 {
        return Ok(0);
    }
    let lora_tensors = candle::safetensors::load(lora_path, device)
        .map_err(|e| format!("Failed to load LoRA {}: {e}", lora_path.display()))?;

    let mut applied = 0usize;
    let mut bases = Vec::new();
    for k in lora_tensors.keys() {
        if let Some(base) = k.strip_suffix(".lora_down.weight") {
            bases.push(base.to_string());
        }
    }

    for base in bases {
        let Some(down) = lora_tensors.get(&format!("{base}.lora_down.weight")) else {
            continue;
        };
        let Some(up) = lora_tensors.get(&format!("{base}.lora_up.weight")) else {
            continue;
        };
        let rank = down.dims()[0].max(1) as f64;
        let alpha = lora_tensors
            .get(&format!("{base}.alpha"))
            .and_then(|t| t.to_dtype(DType::F32).ok())
            .and_then(|t| t.to_scalar::<f32>().ok())
            .map(f64::from)
            .unwrap_or(rank);
        let factor = (alpha / rank) * f64::from(scale);

        // Compute delta = (up @ down) * factor
        let delta = if up.rank() == 2 && down.rank() == 2 {
            up.to_dtype(DType::F32)
                .and_then(|u| u.matmul(&down.to_dtype(DType::F32)?))
                .and_then(|d| d * factor)
                .and_then(|d| d.to_dtype(dtype))
        } else if up.rank() == 4 && down.rank() == 4 {
            let (out_c, r, k1, k2) = up.dims4().map_err(|e| e.to_string())?;
            let (_, in_c, dk1, dk2) = down.dims4().map_err(|e| e.to_string())?;
            if k1 == 1 && k2 == 1 && dk1 == 1 && dk2 == 1 {
                let u2 = up.reshape((out_c, r)).map_err(|e| e.to_string())?;
                let d2 = down.reshape((r, in_c)).map_err(|e| e.to_string())?;
                u2.to_dtype(DType::F32)
                    .and_then(|u| u.matmul(&d2.to_dtype(DType::F32)?))
                    .and_then(|m| m * factor)
                    .and_then(|m| m.reshape((out_c, in_c, 1, 1)))
                    .and_then(|m| m.to_dtype(dtype))
            } else {
                continue;
            }
        } else {
            continue;
        };
        let Ok(delta) = delta else {
            continue;
        };

        // Match Diffusers-style or LDM-style Kohya LoRA keys
        let target_key = if let Some(rest) = base.strip_prefix("lora_unet_") {
            let candidate = rest
                .replace("_resnets_", ".resnets.")
                .replace("_attentions_", ".attentions.")
                .replace("_transformer_blocks_", ".transformer_blocks.")
                .replace("_downsamplers_0_", ".downsamplers.0.")
                .replace("_upsamplers_0_", ".upsamplers.0.")
                .replace("down_blocks_", "down_blocks.")
                .replace("mid_block_", "mid_block.")
                .replace("up_blocks_", "up_blocks.")
                .replace("_attn1_", ".attn1.")
                .replace("_attn2_", ".attn2.")
                .replace("_ff_net_", ".ff.net.")
                .replace("_to_out_0", ".to_out.0");
            let w_key = format!("{candidate}.weight");
            if unet_map.contains_key(&w_key) {
                if let Some(orig) = unet_map.get_mut(&w_key) {
                    if orig.dims() == delta.dims() {
                        if let Ok(updated) = orig.broadcast_add(&delta) {
                            *orig = updated;
                            applied += 1;
                        }
                    }
                }
                continue;
            }
            w_key
        } else if let Some(rest) = base.strip_prefix("lora_te_text_model_") {
            let candidate = format!(
                "text_model.{}",
                rest.replace("encoder_layers_", "encoder.layers.")
                    .replace("_self_attn_", ".self_attn.")
                    .replace("_mlp_", ".mlp.")
            );
            let w_key = format!("{candidate}.weight");
            if let Some(orig) = clip_map.get_mut(&w_key) {
                if orig.dims() == delta.dims() {
                    if let Ok(updated) = orig.broadcast_add(&delta) {
                        *orig = updated;
                        applied += 1;
                    }
                }
            }
            continue;
        } else {
            continue;
        };
        let _ = target_key;
    }

    Ok(applied)
}

fn latent_to_quick_preview(latent: &Tensor) -> Result<SdImageBuffer, String> {
    let lat = latent
        .i(0)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_device(&Device::Cpu))
        .map_err(|e| e.to_string())?;
    let (_, lh, lw) = lat.dims3().map_err(|e| e.to_string())?;
    let flat = lat
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let plane = lh * lw;

    let mut rgba = Vec::with_capacity(lh * lw * 4);
    for y in 0..lh {
        for x in 0..lw {
            let idx = y * lw + x;
            let c0 = flat[idx];
            let c1 = flat[plane + idx];
            let c2 = flat[2 * plane + idx];
            let c3 = flat[3 * plane + idx];

            let r =
                ((0.298 * c0 + 0.187 * c1 - 0.158 * c2 - 0.184 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            let g =
                ((0.207 * c0 + 0.286 * c1 + 0.189 * c2 - 0.271 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            let b =
                ((0.208 * c0 + 0.173 * c1 + 0.264 * c2 - 0.473 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            rgba.push((r * 255.0) as u8);
            rgba.push((g * 255.0) as u8);
            rgba.push((b * 255.0) as u8);
            rgba.push(255);
        }
    }

    Ok(SdImageBuffer {
        width: lw as u32,
        height: lh as u32,
        rgba,
    })
}

fn tensor_to_rgba(img: &Tensor) -> Result<SdImageBuffer, String> {
    let img = img
        .i(0)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_device(&Device::Cpu))
        .map_err(|e| e.to_string())?;
    let (c, h, w) = img.dims3().map_err(|e| e.to_string())?;
    if c < 3 {
        return Err(format!("Expected 3 RGB channels from VAE, got {c}"));
    }
    let data = img
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let plane = h * w;
    let mut rgba = Vec::with_capacity(h * w * 4);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let r = ((data[idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            let g = ((data[plane + idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            let b = ((data[2 * plane + idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            rgba.push(r);
            rgba.push(g);
            rgba.push(b);
            rgba.push(255);
        }
    }
    Ok(SdImageBuffer {
        width: w as u32,
        height: h as u32,
        rgba,
    })
}

pub fn run_safetensors_sd_pipeline<F>(
    params: &SdGenerationParams,
    mut on_step: F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(usize, usize, f64, Option<SdImageBuffer>),
{
    if !params.model_path.is_file() {
        return Err(format!(
            "Model file not found: {}",
            params.model_path.display()
        ));
    }
    let (device, dtype, device_label) = select_candle_device();

    // Memory-map .safetensors and auto-detect SDXL vs SD 1.5
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&params.model_path) }.map_err(
        |e| {
            format!(
                "Failed to mmap safetensors {}: {e}",
                params.model_path.display()
            )
        },
    )?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let mut clip_map = HashMap::new();
    let mut clip2_map = HashMap::new();
    for name in &all_names {
        if let Some(rest) = name
            .strip_prefix("cond_stage_model.transformer.")
            .or_else(|| name.strip_prefix("conditioner.embedders.0.transformer."))
        {
            let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
            let t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            clip_map.insert(rest.to_string(), t);
        } else if is_sdxl && name.starts_with("conditioner.embedders.1.model.") {
            let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
            let t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
        }
    }

    let has_unet = all_names
        .iter()
        .any(|n| n.starts_with("model.diffusion_model."));
    let has_vae = all_names
        .iter()
        .any(|n| n.starts_with("first_stage_model."));
    if !has_unet || !has_vae || clip_map.is_empty() || (is_sdxl && clip2_map.is_empty()) {
        return Err(format!(
            "Checkpoint {} is missing LDM components (is_sdxl={}, clip1={}, clip2={}, vae={}, unet={}).",
            params.model_path.display(),
            is_sdxl,
            clip_map.len(),
            clip2_map.len(),
            has_vae,
            has_unet
        ));
    }

    let width = (params.width / 8).max(32) * 8;
    let height = (params.height / 8).max(32) * 8;
    let sd_cfg = if is_sdxl {
        StableDiffusionConfig::sdxl(Some(1), Some(height), Some(width))
    } else {
        StableDiffusionConfig::v1_5(None, Some(height), Some(width))
    };

    // 1. CLIP Text Encode (and drop CLIP weights immediately to save RAM/VRAM)
    let tokenizer = load_clip_tokenizer()?;
    let vs_clip = VarBuilder::from_tensors(clip_map, dtype, &device);
    let clip_model = ClipTextTransformer::new(vs_clip, &sd_cfg.clip)
        .map_err(|e| format!("Failed to build CLIP transformer: {e}"))?;
    let mut pos_emb = encode_clip_prompt(&tokenizer, &clip_model, &params.prompt, &device)?;
    let mut neg_emb =
        encode_clip_prompt(&tokenizer, &clip_model, &params.negative_prompt, &device)?;
    drop(clip_model);

    if is_sdxl {
        if let Some(ref clip2_cfg) = sd_cfg.clip2 {
            let vs_clip2 = VarBuilder::from_tensors(clip2_map, dtype, &device);
            let clip2_model = ClipTextTransformer::new(vs_clip2, clip2_cfg)
                .map_err(|e| format!("Failed to build SDXL OpenCLIP-2: {e}"))?;
            let pos2 = encode_clip_prompt(&tokenizer, &clip2_model, &params.prompt, &device)?;
            let neg2 =
                encode_clip_prompt(&tokenizer, &clip2_model, &params.negative_prompt, &device)?;
            drop(clip2_model);
            pos_emb = Tensor::cat(&[&pos_emb, &pos2], candle::D::Minus1)
                .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
            neg_emb = Tensor::cat(&[&neg_emb, &neg2], candle::D::Minus1)
                .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        }
    }
    let text_embeddings =
        Tensor::cat(&[&neg_emb, &pos_emb], 0).map_err(|e| format!("CLIP concat error: {e}"))?;

    // 2. Stream UNet from mmap & Build
    let mut unet_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
            let mut t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            let mapped = if is_sdxl {
                if (name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight"))
                    && t.rank() == 4
                {
                    if let Ok((oc, ic, 1, 1)) = t.dims4() {
                        t = t.reshape((oc, ic)).map_err(|e| e.to_string())?;
                    }
                }
                remap_sdxl_unet_key(name)
            } else {
                remap_unet_key(name)
            };
            unet_map.insert(mapped, t);
        }
    }
    if let Some(ref lora) = params.lora_path {
        if lora.is_file() {
            let mut empty_clip = HashMap::new();
            let _ = apply_lora_to_maps(
                lora,
                params.lora_scale,
                &mut empty_clip,
                &mut unet_map,
                &device,
                dtype,
            )?;
        }
    }
    let vs_unet = VarBuilder::from_tensors(unet_map, dtype, &device);
    let unet_cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    let unet = UNet2DConditionModel::new(vs_unet, 4, 4, false, unet_cfg)
        .map_err(|e| format!("Failed to build UNet2D: {e}"))?;

    // Optional Remote Worker CFG Split (SD 1.5: Unconditional branch on GTX 1070, Conditional on M4 Metal)
    let mut final_device_label = device_label.to_string();
    let rt = if !is_sdxl {
        params.worker_endpoint.as_ref().and_then(|_| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .ok()
        })
    } else {
        None
    };
    let mut remote_session: Option<(
        crate::training::distributed::DistributedCoordinatorClient,
        String,
    )> = None;
    if let (Some(ep), Some(runtime)) = (&params.worker_endpoint, &rt) {
        if let Ok(neg_bytes) = tensor_to_f32_le_bytes(&neg_emb) {
            let sid = format!("diff_{}", params.seed);
            let model_str = params.model_path.to_string_lossy().to_string();
            let lora_str = params
                .lora_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let res: Result<_, String> = runtime.block_on(async {
                let mut client =
                    crate::training::distributed::DistributedCoordinatorClient::connect(ep.clone())
                        .await
                        .map_err(|e| e.to_string())?;
                let resp = client
                    .init_diffusion_worker(
                        &sid,
                        &model_str,
                        &lora_str,
                        params.lora_scale,
                        neg_bytes,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                Ok((client, sid, resp))
            });
            if let Ok((client, sid, resp)) = res {
                if resp.ready {
                    final_device_label = format!("{device_label} + {}", resp.device_label);
                    remote_session = Some((client, sid));
                }
            }
        }
    }

    let mut scheduler: Box<dyn Scheduler> = match params.sampler.as_str() {
        "euler_ancestral" => EulerAncestralDiscreteSchedulerConfig::default()
            .build(params.steps)
            .map_err(|e| format!("Scheduler error: {e}"))?,
        _ => DDIMSchedulerConfig::default()
            .build(params.steps)
            .map_err(|e| format!("Scheduler error: {e}"))?,
    };
    let timesteps = scheduler.timesteps().to_vec();

    // 3. Seeded Initial Latents (Box-Muller Gaussian noise)
    let lh = height / 8;
    let lw = width / 8;
    let n_elems = 4 * lh * lw;
    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut noise_vec = Vec::with_capacity(n_elems);
    while noise_vec.len() < n_elems {
        let u1: f32 = rng.gen::<f32>().max(1e-7);
        let u2: f32 = rng.gen::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * std::f32::consts::PI * u2;
        noise_vec.push(mag * angle.cos());
        if noise_vec.len() < n_elems {
            noise_vec.push(mag * angle.sin());
        }
    }
    let mut latents = Tensor::from_vec(noise_vec, (1, 4, lh, lw), &device)
        .and_then(|t| t * scheduler.init_noise_sigma())
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| format!("Latent init error: {e}"))?;

    // 4. Denoising Loop
    let total_steps = timesteps.len().max(1);
    for (idx, &t) in timesteps.iter().enumerate() {
        if params
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err("Generation cancelled by user.".into());
        }
        let step_t0 = std::time::Instant::now();
        let (noise_uncond, noise_text) =
            if let (Some((ref mut client, ref sid)), Some(runtime)) = (&mut remote_session, &rt) {
                let scaled_single = scheduler
                    .scale_model_input(latents.clone(), t)
                    .map_err(|e| e.to_string())?;
                let lat_bytes = tensor_to_f32_le_bytes(&scaled_single)?;

                let (remote_res, local_res) = std::thread::scope(|s| {
                    let r_handle = s.spawn(|| {
                        runtime.block_on(client.step_diffusion_unet(
                            sid, t as f64, 1, 4, lh as u32, lw as u32, lat_bytes,
                        ))
                    });
                    let l_res = unet.forward(&scaled_single, t as f64, &pos_emb);
                    let r_res = r_handle.join().unwrap_or_else(|_| {
                        Err(crate::training::distributed::DistributedError::Worker(
                            "remote thread panicked".into(),
                        ))
                    });
                    (r_res, l_res)
                });

                match (remote_res, local_res) {
                    (Ok(resp), Ok(text_pred)) => {
                        let uncond_pred = f32_le_bytes_to_tensor(
                            &resp.noise_pred_f32,
                            &[1, 4, lh, lw],
                            &device,
                            dtype,
                        )?;
                        (uncond_pred, text_pred)
                    }
                    _ => {
                        // Fallback to local batched CFG if worker dropped mid-run
                        remote_session = None;
                        let latent_model_input =
                            Tensor::cat(&[&latents, &latents], 0).map_err(|e| e.to_string())?;
                        let latent_model_input = scheduler
                            .scale_model_input(latent_model_input, t)
                            .map_err(|e| e.to_string())?;
                        let noise_pred = unet
                            .forward(&latent_model_input, t as f64, &text_embeddings)
                            .map_err(|e| format!("UNet forward error at step {idx}: {e}"))?;
                        let chunks = noise_pred.chunk(2, 0).map_err(|e| e.to_string())?;
                        (chunks[0].clone(), chunks[1].clone())
                    }
                }
            } else {
                let latent_model_input =
                    Tensor::cat(&[&latents, &latents], 0).map_err(|e| e.to_string())?;
                let latent_model_input = scheduler
                    .scale_model_input(latent_model_input, t)
                    .map_err(|e| e.to_string())?;
                let noise_pred = unet
                    .forward(&latent_model_input, t as f64, &text_embeddings)
                    .map_err(|e| format!("UNet forward error at step {idx}: {e}"))?;
                let chunks = noise_pred.chunk(2, 0).map_err(|e| e.to_string())?;
                (chunks[0].clone(), chunks[1].clone())
            };

        let diff = (&noise_text - &noise_uncond).map_err(|e| e.to_string())?;
        let guided = (&noise_uncond + (diff * params.cfg_scale).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        latents = scheduler
            .step(&guided, t, &latents)
            .map_err(|e| format!("Scheduler step error: {e}"))?;

        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let preview = if idx % 2 == 0 || idx + 1 == total_steps {
            latent_to_quick_preview(&latents).ok()
        } else {
            None
        };
        on_step(idx + 1, total_steps, step_ms, preview);
    }
    drop(unet);
    if let (Some((mut client, sid)), Some(runtime)) = (remote_session, &rt) {
        let _ = runtime.block_on(client.terminate_diffusion_worker(&sid));
    }

    // 5. Stream VAE from mmap & Decode (drop UNet already done above)
    let mut vae_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("first_stage_model.") {
            let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
            let t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            vae_map.insert(remap_vae_key(name), t);
        }
    }
    let vae_cfg = candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig {
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        latent_channels: 4,
        norm_num_groups: 32,
        use_quant_conv: true,
        use_post_quant_conv: true,
    };
    let vs_vae = VarBuilder::from_tensors(vae_map, dtype, &device);
    let vae = AutoEncoderKL::new(vs_vae, 3, 3, vae_cfg)
        .map_err(|e| format!("Failed to build VAE: {e}"))?;
    let vae_scale = if is_sdxl { 0.13025 } else { 0.18215 };
    let scaled_latents = (&latents / vae_scale).map_err(|e| e.to_string())?;
    let decoded = vae
        .decode(&scaled_latents)
        .map_err(|e| format!("VAE decode error: {e}"))?;
    let image = tensor_to_rgba(&decoded)?;

    Ok(SdGenerationOutput {
        image,
        device_label: final_device_label,
        architecture: if is_sdxl {
            "SDXL (Candle)".into()
        } else {
            "SD1.5 (Candle)".into()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_test_cyberrealistic_fp16_two_steps() {
        let Some(model_path) = std::env::var_os("ZIGMA_TEST_SD_MODEL").map(PathBuf::from) else {
            return;
        };
        if !model_path.is_file() {
            return;
        }
        let params = SdGenerationParams {
            model_path,
            lora_path: None,
            lora_scale: 0.85,
            prompt: "a glowing neon cyberpunk city street at night, reflections".into(),
            negative_prompt: "blurry, low quality".into(),
            width: 512,
            height: 512,
            steps: 2,
            cfg_scale: 7.0,
            sampler: "euler_ancestral".into(),
            seed: 42,
            cancel_flag: None,
            worker_endpoint: None,
        };
        let out = run_safetensors_sd_pipeline(&params, |step, total, ms, _| {
            println!("step {step}/{total} ({ms:.1} ms)");
        })
        .expect("SD1.5 pipeline should load and run 2 steps cleanly");
        assert_eq!(out.image.width, 512);
        assert_eq!(out.image.height, 512);
        assert_eq!(out.image.rgba.len(), 512 * 512 * 4);
    }
}
