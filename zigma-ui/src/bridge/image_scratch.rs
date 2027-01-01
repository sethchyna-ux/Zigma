use super::UiEvent;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex, OnceLock,
};

fn scratch_train_run_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}
use zigma_core::training::corpus_bpe::CorpusBpeTokenizer;
use zigma_core::training::image_scratch::{
    generate_scratch_dit, train_scratch_dit, train_scratch_dit_distributed,
    DistributedScratchDitMode, ScratchDitConfig, ScratchDitTrainParams,
};
use zigma_core::training::Tokenizer;

#[derive(Debug, Clone)]
pub struct ScratchDitTrainLaunch {
    pub data_dir: PathBuf,
    pub val_dir: Option<PathBuf>,
    pub tokenizer_path: Option<PathBuf>,
    pub checkpoint_dir: PathBuf,
    pub warm_start: Option<PathBuf>,
    pub image_size: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub text_layers: usize,
    pub latent_channels: usize,
    pub vae_downsample: usize,
    pub vae_steps: usize,
    pub vae_path: Option<PathBuf>,
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub grad_clip: f64,
    pub caption_dropout: f64,
    pub eval_interval: usize,
    pub checkpoint_interval: usize,
    pub prefer_metal: bool,
    pub dist_mode: String,
    pub worker_endpoint: String,
    pub split_layer: usize,
}

#[derive(Debug, Clone)]
pub struct ScratchDitGenLaunch {
    pub checkpoint_dir: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub prompt: String,
    pub steps: usize,
    pub cfg_scale: f64,
    pub seed: u64,
    pub out_path: PathBuf,
    pub prefer_metal: bool,
}

type ScratchTextEncoder = Box<dyn Fn(&str) -> Vec<u32>>;

fn build_encoder(tokenizer_path: Option<&PathBuf>) -> Result<(usize, ScratchTextEncoder), String> {
    if let Some(tok_path) = tokenizer_path {
        let tok = CorpusBpeTokenizer::from_file(tok_path)?;
        let vocab = tok.vocab_size();
        let encoder = move |text: &str| tok.encode_ids(text).unwrap_or_default();
        return Ok((vocab, Box::new(encoder)));
    }
    let encoder = |text: &str| text.bytes().map(|b| b as u32).collect();
    Ok((256, Box::new(encoder)))
}

pub(super) fn handle_start_scratch_dit(
    launch: Box<ScratchDitTrainLaunch>,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    // Runs on its own dedicated `cancel_flag` and serializes via `scratch_train_run_lock` so a
    // restarted training run waits for the prior cancelled run to release GPU/checkpoint files.
    std::thread::spawn(move || {
        let _run_guard = match scratch_train_run_lock().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if cancel_flag.load(Ordering::SeqCst) {
            return;
        }
        let (vocab_size, encoder) = match build_encoder(launch.tokenizer_path.as_ref()) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(UiEvent::ScratchDitError(e));
                return;
            }
        };
        let params = ScratchDitTrainParams {
            config: ScratchDitConfig {
                image_size: launch.image_size,
                patch_size: launch.patch_size,
                dim: launch.dim,
                layers: launch.layers,
                heads: launch.heads,
                vocab_size,
                max_text_len: 64,
                text_layers: launch.text_layers.max(1),
                latent_channels: launch.latent_channels,
                vae_downsample: if launch.latent_channels > 0 {
                    launch.vae_downsample.max(2)
                } else {
                    1
                },
                latent_scale: 1.0,
            },
            data_dir: launch.data_dir,
            val_dir: launch.val_dir,
            steps: launch.steps,
            batch_size: launch.batch_size.max(1),
            learning_rate: launch.learning_rate,
            grad_clip: launch.grad_clip,
            caption_dropout: launch.caption_dropout,
            eval_interval: launch.eval_interval,
            eval_steps: 4,
            checkpoint_interval: launch.checkpoint_interval,
            checkpoint_dir: launch.checkpoint_dir,
            warm_start: launch.warm_start,
            seed: 42,
            prefer_metal: launch.prefer_metal,
            vae_steps: launch.vae_steps,
            vae_path: launch.vae_path,
        };
        let res = if launch.dist_mode == "pipeline" || launch.dist_mode == "data_parallel" {
            let mode = if launch.dist_mode == "data_parallel" {
                DistributedScratchDitMode::DataParallel
            } else {
                DistributedScratchDitMode::Pipeline {
                    split_layer: launch.split_layer,
                }
            };
            match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt.block_on(train_scratch_dit_distributed(
                    &params,
                    mode,
                    &launch.worker_endpoint,
                    encoder,
                    Some(&cancel_flag),
                )),
                Err(e) => Err(format!("Failed to create tokio runtime: {e}")),
            }
        } else {
            train_scratch_dit(&params, encoder, Some(&cancel_flag))
        };
        match res {
            Ok(report) => {
                let _ = tx.send(UiEvent::ScratchDitFinished {
                    final_loss: report.final_loss,
                    best_val_loss: report.best_val_loss,
                    checkpoint: report.final_checkpoint,
                });
            }
            Err(e) => {
                let _ = tx.send(UiEvent::ScratchDitError(e));
            }
        }
    });
}

pub(super) fn handle_generate_scratch_dit(
    launch: Box<ScratchDitGenLaunch>,
    tx: mpsc::Sender<UiEvent>,
) {
    std::thread::spawn(move || {
        let (_vocab, encoder) = match build_encoder(launch.tokenizer_path.as_ref()) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(UiEvent::ScratchDitError(e));
                return;
            }
        };
        match generate_scratch_dit(
            &launch.checkpoint_dir,
            encoder,
            &launch.prompt,
            "",
            launch.steps.max(1),
            launch.cfg_scale,
            launch.seed,
            &launch.out_path,
            launch.prefer_metal,
        ) {
            Ok(()) => match std::fs::read(&launch.out_path) {
                Ok(png_bytes) => {
                    let _ = tx.send(UiEvent::ScratchDitImageReady {
                        path: launch.out_path,
                        png_bytes,
                    });
                }
                Err(e) => {
                    let _ = tx.send(UiEvent::ScratchDitError(format!(
                        "Generated {} but failed to read PNG: {e}",
                        launch.out_path.display()
                    )));
                }
            },
            Err(e) => {
                let _ = tx.send(UiEvent::ScratchDitError(e));
            }
        }
    });
}
