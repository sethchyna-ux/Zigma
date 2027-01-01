use crate::args::Args;
use anyhow::Result;
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, Arc};
use zigma_core::training::corpus_bpe::CorpusBpeTokenizer;
use zigma_core::training::image_scratch::{
    generate_scratch_dit, train_scratch_dit, train_scratch_dit_distributed,
    DistributedScratchDitMode, ScratchDitConfig, ScratchDitTrainParams,
};
use zigma_core::training::Tokenizer;

type TextEncoderFn = Box<dyn Fn(&str) -> Vec<u32>>;

fn build_encoder(args: &Args) -> Result<(usize, TextEncoderFn)> {
    if let Some(tok_path) = args.effective_tokenizer_path() {
        let tok = CorpusBpeTokenizer::from_file(tok_path).map_err(anyhow::Error::msg)?;
        let vocab = tok.vocab_size();
        let encoder = move |text: &str| tok.encode_ids(text).unwrap_or_default();
        return Ok((vocab, Box::new(encoder)));
    }
    let encoder = |text: &str| text.bytes().map(|b| b as u32).collect();
    Ok((256, Box::new(encoder)))
}

pub(crate) async fn run(args: &Args) -> Result<bool> {
    if args.train_image_scratch {
        let data_dir = args
            .image_dir
            .clone()
            .or_else(|| args.vision_data.clone())
            .ok_or_else(|| anyhow::anyhow!("--image-dir or --vision-data is required"))?;
        let val_dir = args.val_vision_data.clone();
        let (vocab_size, encoder) = build_encoder(args)?;
        let config = ScratchDitConfig {
            image_size: args.scratch_image_size,
            patch_size: args.scratch_patch_size,
            dim: args.scratch_dim,
            layers: args.scratch_layers,
            heads: args.scratch_heads,
            vocab_size,
            max_text_len: 64,
            text_layers: args.scratch_text_layers.max(1),
            latent_channels: args.scratch_latent_channels,
            vae_downsample: if args.scratch_latent_channels > 0 {
                args.scratch_vae_downsample.max(2)
            } else {
                1
            },
            latent_scale: 1.0,
        };
        let prefer_metal = !args.training_backend.eq_ignore_ascii_case("cpu");
        let params = ScratchDitTrainParams {
            config,
            data_dir,
            val_dir,
            steps: args.steps,
            batch_size: args.batch_size.max(1),
            learning_rate: args.learning_rate,
            grad_clip: args.grad_clip,
            caption_dropout: args.caption_dropout,
            eval_interval: args.eval_interval,
            eval_steps: args.eval_steps.max(1),
            checkpoint_interval: args.checkpoint_interval,
            checkpoint_dir: args
                .checkpoint_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("checkpoints/zigma_image_scratch")),
            warm_start: args.warm_start.clone(),
            seed: args.seed,
            prefer_metal,
            vae_steps: args.scratch_vae_steps,
            vae_path: args.scratch_vae.clone(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_sig = Arc::clone(&cancel);
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                let mut sigterm =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                tokio::select! {
                    res = tokio::signal::ctrl_c() => {
                        if res.is_ok() {
                            eprintln!("\n[ZIGMA] Caught SIGINT; stopping Scratch DiT training cleanly...");
                            cancel_sig.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    _ = async {
                        if let Some(ref mut s) = sigterm {
                            s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {
                        eprintln!("\n[ZIGMA] Caught SIGTERM; stopping Scratch DiT training cleanly...");
                        cancel_sig.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            }
            #[cfg(not(unix))]
            {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_sig.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }
        });
        let report = if let Some(ref worker_ep) = args.arch_worker {
            let mode = match args.split_mode {
                zigma_core::compute::SplitMode::Row => DistributedScratchDitMode::DataParallel,
                zigma_core::compute::SplitMode::Layer => DistributedScratchDitMode::Pipeline {
                    split_layer: args.stage_split_layer.unwrap_or(args.scratch_layers / 2),
                },
            };
            train_scratch_dit_distributed(&params, mode, worker_ep, encoder, Some(&cancel))
                .await
                .map_err(anyhow::Error::msg)?
        } else {
            train_scratch_dit(&params, encoder, Some(&cancel)).map_err(anyhow::Error::msg)?
        };
        println!(
            "From-scratch Flow-Matching DiT finished: final_loss={:.4}, best_val={:?}, checkpoint={}",
            report.final_loss,
            report.best_val_loss,
            report.final_checkpoint.display()
        );
        return Ok(true);
    }

    if args.generate_image_scratch {
        let ckpt_dir = args
            .checkpoint
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--checkpoint is required"))?;
        let (_vocab, encoder) = build_encoder(args)?;
        let out_png = args
            .scratch_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("scratch_dit_output.png"));
        let prefer_metal = !args.training_backend.eq_ignore_ascii_case("cpu");
        generate_scratch_dit(
            ckpt_dir,
            encoder,
            &args.prompt,
            "",
            args.steps.max(1),
            args.scratch_cfg_scale,
            args.seed,
            &out_png,
            prefer_metal,
        )
        .map_err(anyhow::Error::msg)?;
        println!("Generated image saved to {}", out_png.display());
        return Ok(true);
    }

    Ok(false)
}
