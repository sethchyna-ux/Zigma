//! SDXL-capable UNet2DConditionModel with `add_embedding` + `time_ids` + pooled
//! OpenCLIP-2 conditioning (`label_emb.0.{0,2}` -> `add_embedding.linear_{1,2}`).
//!
//! `candle-transformers 0.11.1`'s built-in `UNet2DConditionModel` omits SDXL's
//! `add_embedding` projection; this wrapper reuses Candle's public UNet blocks
//! while injecting the exact SDXL micro-conditioning (`pooled_text_embeds` +
//! 256-dim sinusoidal `time_ids`) into `emb`.

use candle::{Module, Result, Tensor};
use candle_nn as nn;
use candle_transformers::models::stable_diffusion::{
    embeddings::{TimestepEmbedding, Timesteps},
    unet_2d::{BlockConfig, UNet2DConditionModelConfig},
    unet_2d_blocks::{
        CrossAttnDownBlock2D, CrossAttnDownBlock2DConfig, CrossAttnUpBlock2D,
        CrossAttnUpBlock2DConfig, DownBlock2D, DownBlock2DConfig, UNetMidBlock2DCrossAttn,
        UNetMidBlock2DCrossAttnConfig, UpBlock2D, UpBlock2DConfig,
    },
};

enum DownBlock {
    Basic(DownBlock2D),
    CrossAttn(CrossAttnDownBlock2D),
}

enum UpBlock {
    Basic(UpBlock2D),
    CrossAttn(CrossAttnUpBlock2D),
}

/// Maps a UNet-level `sliced_attention_size` onto one attention block.
///
/// `Some(0)` keeps Candle's automatic rule (half a head per slice).  Callers
/// that must bound peak attention memory pass an explicit slice size instead;
/// note that Candle drops the remainder when `batch * heads` is not a multiple
/// of the slice size, so `Some(1)` is the only always-safe low-memory choice.
fn sliced_attention_size_for(
    config: &UNet2DConditionModelConfig,
    attention_head_dim: usize,
) -> Option<usize> {
    match config.sliced_attention_size {
        Some(0) => Some((attention_head_dim / 2).max(1)),
        other => other,
    }
}

pub struct SdxlUNet2D {
    conv_in: nn::Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    down_blocks: Vec<DownBlock>,
    mid_block: UNetMidBlock2DCrossAttn,
    up_blocks: Vec<UpBlock>,
    conv_norm_out: nn::GroupNorm,
    conv_out: nn::Conv2d,
    config: UNet2DConditionModelConfig,
}

impl SdxlUNet2D {
    pub fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        out_channels: usize,
        use_flash_attn: bool,
        with_add_embedding: bool,
        config: UNet2DConditionModelConfig,
    ) -> Result<Self> {
        let n_blocks = config.blocks.len();
        if n_blocks == 0 {
            candle::bail!("UNet config must contain at least one block");
        }
        let b_channels = config.blocks[0].out_channels;
        let last_block = config.blocks[n_blocks - 1];
        let bl_channels = last_block.out_channels;
        let bl_attention_head_dim = last_block.attention_head_dim;
        let time_embed_dim = b_channels * 4;
        let conv_cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = nn::conv2d(in_channels, b_channels, 3, conv_cfg, vs.pp("conv_in"))?;

        let time_proj = Timesteps::new(b_channels, config.flip_sin_to_cos, config.freq_shift);
        let time_embedding =
            TimestepEmbedding::new(vs.pp("time_embedding"), b_channels, time_embed_dim)?;

        let (add_time_proj, add_embedding) = if with_add_embedding {
            // SDXL base: 1280 pooled OpenCLIP-2 + 6 * 256 sinusoidal time_ids = 2816 -> 1280
            let proj = Timesteps::new(256, config.flip_sin_to_cos, config.freq_shift);
            let emb = TimestepEmbedding::new(vs.pp("add_embedding"), 2816, time_embed_dim)?;
            (Some(proj), Some(emb))
        } else {
            (None, None)
        };

        let vs_db = vs.pp("down_blocks");
        let down_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[i];
                let sliced_attention_size = sliced_attention_size_for(&config, attention_head_dim);
                let in_ch = if i > 0 {
                    config.blocks[i - 1].out_channels
                } else {
                    b_channels
                };
                let db_cfg = DownBlock2DConfig {
                    num_layers: config.layers_per_block,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_downsample: i < n_blocks - 1,
                    downsample_padding: config.downsample_padding,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let cfg = CrossAttnDownBlock2DConfig {
                        downblock: db_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        sliced_attention_size,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let block = CrossAttnDownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_ch,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        cfg,
                    )?;
                    Ok(DownBlock::CrossAttn(block))
                } else {
                    let block = DownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_ch,
                        out_channels,
                        Some(time_embed_dim),
                        db_cfg,
                    )?;
                    Ok(DownBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mid_transformer_layers = last_block.use_cross_attn.unwrap_or(1);
        // Candle leaves the mid block unsliced (`..Default::default()`), yet it
        // attends over the lowest-resolution feature map, which is the largest
        // self-attention in SDXL.  Carry the slice size through here too.
        let mid_sliced_attention_size = sliced_attention_size_for(&config, bl_attention_head_dim);
        let mid_cfg = UNetMidBlock2DCrossAttnConfig {
            resnet_eps: config.norm_eps,
            output_scale_factor: config.mid_block_scale_factor,
            cross_attn_dim: config.cross_attention_dim,
            attn_num_head_channels: bl_attention_head_dim,
            resnet_groups: Some(config.norm_num_groups),
            sliced_attention_size: mid_sliced_attention_size,
            use_linear_projection: config.use_linear_projection,
            transformer_layers_per_block: mid_transformer_layers,
            ..Default::default()
        };
        let mid_block = UNetMidBlock2DCrossAttn::new(
            vs.pp("mid_block"),
            bl_channels,
            Some(time_embed_dim),
            use_flash_attn,
            mid_cfg,
        )?;

        let vs_ub = vs.pp("up_blocks");
        let up_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[n_blocks - 1 - i];
                let sliced_attention_size = sliced_attention_size_for(&config, attention_head_dim);
                let prev_out_channels = if i > 0 {
                    config.blocks[n_blocks - i].out_channels
                } else {
                    bl_channels
                };
                let in_ch = {
                    let index = if i == n_blocks - 1 {
                        0
                    } else {
                        n_blocks - i - 2
                    };
                    config.blocks[index].out_channels
                };
                let ub_cfg = UpBlock2DConfig {
                    num_layers: config.layers_per_block + 1,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_upsample: i < n_blocks - 1,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let cfg = CrossAttnUpBlock2DConfig {
                        upblock: ub_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        sliced_attention_size,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let block = CrossAttnUpBlock2D::new(
                        vs_ub.pp(i.to_string()),
                        in_ch,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        cfg,
                    )?;
                    Ok(UpBlock::CrossAttn(block))
                } else {
                    let block = UpBlock2D::new(
                        vs_ub.pp(i.to_string()),
                        in_ch,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        ub_cfg,
                    )?;
                    Ok(UpBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let conv_norm_out = nn::group_norm(
            config.norm_num_groups,
            b_channels,
            config.norm_eps,
            vs.pp("conv_norm_out"),
        )?;
        let conv_out = nn::conv2d(b_channels, out_channels, 3, conv_cfg, vs.pp("conv_out"))?;

        Ok(Self {
            conv_in,
            time_proj,
            time_embedding,
            add_time_proj,
            add_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            config,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        added_cond: Option<(&Tensor, &Tensor)>,
    ) -> Result<Tensor> {
        let (bsize, _channels, height, width) = xs.dims4()?;
        let device = xs.device();
        let n_blocks = self.config.blocks.len();
        let num_upsamplers = n_blocks.saturating_sub(1);
        let default_overall_up_factor = 2usize.pow(num_upsamplers as u32);
        let forward_upsample_size =
            height % default_overall_up_factor != 0 || width % default_overall_up_factor != 0;

        let xs = if self.config.center_input_sample {
            ((xs * 2.0)? - 1.0)?
        } else {
            xs.clone()
        };

        let emb = (Tensor::ones(bsize, xs.dtype(), device)? * timestep)?;
        let emb = self.time_proj.forward(&emb)?;
        let mut emb = self.time_embedding.forward(&emb)?;

        if let (Some(add_time_proj), Some(add_embedding), Some((pooled_text, time_ids))) =
            (&self.add_time_proj, &self.add_embedding, added_cond)
        {
            let flat_ids = time_ids.flatten_all()?.to_dtype(xs.dtype())?;
            let time_embeds = add_time_proj
                .forward(&flat_ids)?
                .reshape((bsize, 6 * 256))?
                .to_dtype(xs.dtype())?;
            let pooled = pooled_text.to_dtype(xs.dtype())?;
            let aug_input = Tensor::cat(&[&pooled, &time_embeds], 1)?;
            let aug_emb = add_embedding.forward(&aug_input)?;
            emb = (&emb + &aug_emb)?;
        }

        let mut xs = self.conv_in.forward(&xs)?;
        let mut down_block_res_xs = vec![xs.clone()];
        for down_block in &self.down_blocks {
            let (next_xs, res_xs) = match down_block {
                DownBlock::Basic(b) => b.forward(&xs, Some(&emb))?,
                DownBlock::CrossAttn(b) => {
                    b.forward(&xs, Some(&emb), Some(encoder_hidden_states))?
                }
            };
            down_block_res_xs.extend(res_xs);
            xs = next_xs;
        }

        xs = self
            .mid_block
            .forward(&xs, Some(&emb), Some(encoder_hidden_states))?;

        let mut upsample_size = None;
        for (i, up_block) in self.up_blocks.iter().enumerate() {
            let n_resnets = match up_block {
                UpBlock::Basic(b) => b.resnets.len(),
                UpBlock::CrossAttn(b) => b.upblock.resnets.len(),
            };
            let split_at = down_block_res_xs.len().saturating_sub(n_resnets);
            let res_xs = down_block_res_xs.split_off(split_at);
            if i < n_blocks - 1 && forward_upsample_size {
                if let Some(last) = down_block_res_xs.last() {
                    let (_, _, h, w) = last.dims4()?;
                    upsample_size = Some((h, w));
                }
            }
            xs = match up_block {
                UpBlock::Basic(b) => b.forward(&xs, &res_xs, Some(&emb), upsample_size)?,
                UpBlock::CrossAttn(b) => b.forward(
                    &xs,
                    &res_xs,
                    Some(&emb),
                    upsample_size,
                    Some(encoder_hidden_states),
                )?,
            };
        }

        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModelConfig;

    fn config_with_slice(sliced_attention_size: Option<usize>) -> UNet2DConditionModelConfig {
        UNet2DConditionModelConfig {
            sliced_attention_size,
            ..Default::default()
        }
    }

    #[test]
    fn sliced_attention_size_keeps_configured_values_and_safes_automatic_mode() {
        assert_eq!(
            sliced_attention_size_for(&config_with_slice(None), 10),
            None,
            "unsliced inference must stay unsliced"
        );
        assert_eq!(
            sliced_attention_size_for(&config_with_slice(Some(0)), 10),
            Some(5),
            "0 keeps Candle's half-a-head automatic rule"
        );
        assert_eq!(
            sliced_attention_size_for(&config_with_slice(Some(0)), 1),
            Some(1),
            "automatic slicing must never request zero heads per slice"
        );
        assert_eq!(
            sliced_attention_size_for(&config_with_slice(Some(1)), 10),
            Some(1),
            "explicit slice sizes are forwarded unchanged"
        );
        assert_eq!(
            sliced_attention_size_for(&config_with_slice(Some(3)), 10),
            Some(3)
        );
    }
}
