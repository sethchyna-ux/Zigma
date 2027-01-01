use super::inference::{execute_model_generation, SamplingParams};
use super::{ImageWorkflowLaunch, UiEvent};
use crate::image_graph::NodeLifecycleState;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;
use zigma_core::db::ZirconDb;
use zigma_core::security::SecretGuardrail;
use zigma_core::training::{
    resolve_inference_tokenizer, CheckpointManager, DistributedCoordinatorClient,
    InferenceTokenizerSpec, TransformerLm,
};

/// Content-addressed artifact stored in the bounded workflow LRU cache.
/// Large image buffers use `Arc<[u8]>` so cache hits never deep-clone multi-MiB payloads under
/// the global cache mutex.
#[derive(Debug, Clone)]
pub(crate) enum CachedArtifact {
    ExpandedPrompt(String),
    StageMarker {
        label: String,
    },
    DecodedImage {
        width: u32,
        height: u32,
        rgba: Arc<[u8]>,
        png_bytes: Arc<[u8]>,
    },
}

impl CachedArtifact {
    fn approx_bytes(&self) -> usize {
        match self {
            CachedArtifact::ExpandedPrompt(s) => s.capacity().max(16) + 64,
            CachedArtifact::StageMarker { label } => label.capacity().max(16) + 64,
            CachedArtifact::DecodedImage {
                rgba, png_bytes, ..
            } => rgba.len() + png_bytes.len() + 96,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArtifactCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub used_bytes: usize,
    pub entries: usize,
}

struct CacheSlot {
    artifact: CachedArtifact,
    bytes: usize,
    last_touch: u64,
}

/// Thread-safe, memory-accounted bounded LRU cache keyed by `(stage_tag, node_digest_hex)`.
pub(crate) struct WorkflowArtifactCache {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    slots: HashMap<String, CacheSlot>,
}

impl WorkflowArtifactCache {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024),
            used_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            slots: HashMap::new(),
        }
    }

    pub(crate) fn get(&mut self, key: &str) -> Option<CachedArtifact> {
        self.clock = self.clock.wrapping_add(1);
        if let Some(slot) = self.slots.get_mut(key) {
            slot.last_touch = self.clock;
            self.hits = self.hits.saturating_add(1);
            Some(slot.artifact.clone())
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert(&mut self, key: String, artifact: CachedArtifact) {
        let bytes = artifact.approx_bytes() + key.capacity();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.slots.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        while self.used_bytes + bytes > self.max_bytes && !self.slots.is_empty() {
            let oldest_key = self
                .slots
                .iter()
                .min_by_key(|(_, slot)| slot.last_touch)
                .map(|(k, _)| k.clone());
            if let Some(evict_k) = oldest_key {
                if let Some(evicted) = self.slots.remove(&evict_k) {
                    self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
                }
            } else {
                break;
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.used_bytes += bytes;
        self.slots.insert(
            key,
            CacheSlot {
                artifact,
                bytes,
                last_touch: self.clock,
            },
        );
    }

    pub(crate) fn clear(&mut self) -> usize {
        let count = self.slots.len();
        self.slots.clear();
        self.slots.shrink_to_fit();
        self.used_bytes = 0;
        count
    }

    pub(crate) fn stats(&self) -> ArtifactCacheStats {
        ArtifactCacheStats {
            hits: self.hits,
            misses: self.misses,
            used_bytes: self.used_bytes,
            entries: self.slots.len(),
        }
    }
}

fn global_artifact_cache() -> &'static Mutex<WorkflowArtifactCache> {
    static CACHE: OnceLock<Mutex<WorkflowArtifactCache>> = OnceLock::new();
    // Bounded 256 MiB LRU cache for intermediate workflow artifacts.
    CACHE.get_or_init(|| Mutex::new(WorkflowArtifactCache::new(256 * 1024 * 1024)))
}

pub(crate) fn clear_workflow_artifact_cache() -> usize {
    global_artifact_cache()
        .lock()
        .map(|mut g| g.clear())
        .unwrap_or(0)
}

pub(crate) fn workflow_artifact_cache_stats() -> ArtifactCacheStats {
    global_artifact_cache()
        .lock()
        .map(|g| g.stats())
        .unwrap_or_default()
}

fn cache_get(key: &str) -> Option<CachedArtifact> {
    global_artifact_cache().lock().ok()?.get(key)
}

fn cache_insert(key: String, artifact: CachedArtifact) {
    if let Ok(mut guard) = global_artifact_cache().lock() {
        guard.insert(key, artifact);
    }
}

fn image_gen_run_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn validate_no_parent_traversal(path: &Path) -> Result<(), String> {
    if path.to_string_lossy().contains('\0') {
        return Err("LoRA dataset path contains NUL byte".into());
    }
    if path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "LoRA dataset path '{}' must not contain '..' traversal segments",
            path.display()
        ));
    }
    Ok(())
}

/// Resolves a graph-supplied `StageToLoraDataset` directory strictly within the current workspace
/// root so untrusted workflow JSON or agent mutations cannot write outside the workspace.
pub(crate) fn resolve_safe_lora_dataset_dir(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    let rel = if trimmed.is_empty() {
        PathBuf::from("data/staged_lora")
    } else {
        PathBuf::from(trimmed)
    };
    validate_no_parent_traversal(&rel)?;
    let ws_root = std::env::current_dir()
        .and_then(std::fs::canonicalize)
        .map_err(|e| format!("Failed resolving workspace root: {e}"))?;
    let candidate = if rel.is_absolute() {
        rel
    } else {
        ws_root.join(rel)
    };
    // Verify containment against the nearest existing ancestor (the leaf may not exist yet).
    let mut probe = candidate.as_path();
    while !probe.exists() {
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    let canon_ancestor = std::fs::canonicalize(probe)
        .map_err(|e| format!("Failed canonicalizing dataset path ancestor: {e}"))?;
    if !canon_ancestor.starts_with(&ws_root) {
        return Err(format!(
            "Refusing to stage LoRA dataset outside workspace root ({}): {}",
            ws_root.display(),
            candidate.display()
        ));
    }
    Ok(candidate)
}

/// Computes a compact 16-hex-char fingerprint of LLM-relevant prompt expansion inputs so
/// XY sweeps overriding prompt/temperature don't collide while image-only seed edits keep
/// the expanded prompt cached.
fn compute_llm_item_digest(launch: &ImageWorkflowLaunch) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!(
        "temp={:.4}|model={}|llm={}|p={}",
        launch.temperature,
        launch.model_path.trim(),
        launch
            .llm_checkpoint
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        launch.prompt,
    ));
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Computes a compact 16-hex-char fingerprint of all mutable per-item launch parameters
/// (batch seeds, XY-sweep overrides, prompts, dimensions, img2img path) so batch items and
/// XY-sweep cells never collide on the same pre-computed `node_digests` cache key.
fn compute_launch_item_digest(launch: &ImageWorkflowLaunch) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!(
        "seed={}|steps={}|cfg={:.4}|{}x{}|den={:.4}|temp={:.4}|samp={}|sched={}|lora={:.4}|llm={}|f={}|fps={}|ms={:.4}|cam={}|init={}|p={}|np={}",
        launch.seed,
        launch.steps,
        launch.cfg_scale,
        launch.width,
        launch.height,
        launch.denoise,
        launch.temperature,
        launch.sampler,
        launch.scheduler,
        launch.lora_scale,
        launch.use_llm_expander,
        launch.num_frames,
        launch.fps,
        launch.motion_scale,
        launch.camera_motion,
        launch
            .init_image_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        launch.prompt,
        launch.negative_prompt,
    ));
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Stages an approved Image Studio RGBA render and its caption sidecar into a Kohya/Zigma LoRA
/// dataset directory, validating the written PNG dimensions for closed-loop LoRA curation.
pub(crate) fn stage_image_to_lora_dataset(
    rgba: &image::RgbaImage,
    dataset_dir: &Path,
    caption: &str,
) -> Result<(PathBuf, PathBuf), String> {
    static STAGED_SEQ: AtomicU64 = AtomicU64::new(0);
    if rgba.width() < 16 || rgba.height() < 16 {
        return Err(format!(
            "Image dimensions {}x{} are too small for LoRA dataset staging",
            rgba.width(),
            rgba.height()
        ));
    }
    let dir = if dataset_dir.as_os_str().is_empty() {
        PathBuf::from("data/staged_lora")
    } else {
        dataset_dir.to_path_buf()
    };
    validate_no_parent_traversal(&dir)?;
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating LoRA dataset dir {}: {e}", dir.display()))?;
    let seq = STAGED_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = format!("staged_{}_{}", zigma_core::db::now_ms(), seq);
    let img_path = dir.join(format!("{stem}.png"));
    let cap_path = dir.join(format!("{stem}.txt"));
    rgba.save(&img_path)
        .map_err(|e| format!("Failed writing staged PNG {}: {e}", img_path.display()))?;
    let (vw, vh) = image::image_dimensions(&img_path)
        .map_err(|e| format!("Staged PNG validation failed: {e}"))?;
    if vw != rgba.width() || vh != rgba.height() {
        return Err("Staged PNG dimensions mismatch".into());
    }
    let clean_caption = if caption.trim().is_empty() {
        "high quality studio photograph".to_string()
    } else {
        caption.trim().to_string()
    };
    std::fs::write(&cap_path, format!("{clean_caption}\n"))
        .map_err(|e| format!("Failed writing caption sidecar {}: {e}", cap_path.display()))?;
    Ok((img_path, cap_path))
}

/// Converts a full-resolution launch into a low-latency fast-draft preview launch used during
/// interactive slider drags (reduced steps, halved 8px-aligned resolution, fast sampler, no disk save).
pub(crate) fn build_draft_launch(base: &ImageWorkflowLaunch) -> ImageWorkflowLaunch {
    let mut draft = base.clone();
    draft.is_draft = true;
    draft.batch_count = 1;
    draft.compiled.save_to_disk = false;
    draft.steps = (base.steps / 3).clamp(4, 8);
    draft.width = (((base.width / 2).max(256)) / 8) * 8;
    draft.height = (((base.height / 2).max(256)) / 8) * 8;
    if !base.workflow_mode.eq_ignore_ascii_case("ltx") {
        draft.sampler = "euler".into();
        draft.scheduler = "karras".into();
    }
    draft
}

fn validate_motion_module_path(path: Option<&PathBuf>) -> Result<Option<PathBuf>, String> {
    match path {
        Some(p) if !p.as_os_str().is_empty() => {
            if !p.is_file() {
                return Err(format!(
                    "Motion module checkpoint not found: {}. Use Browse… to select a valid .safetensors file or leave empty for zero-init temporal weights.",
                    p.display()
                ));
            }
            Ok(Some(p.clone()))
        }
        _ => Ok(None),
    }
}

fn is_explicit_remote_target(target: &str) -> bool {
    matches!(
        target.trim().to_ascii_lowercase().as_str(),
        "remote" | "remote-full" | "remote-split" | "worker-gtx1070"
    )
}

fn supports_current_remote_image_route(launch: &ImageWorkflowLaunch) -> bool {
    let is_ltx = launch.workflow_mode.eq_ignore_ascii_case("ltx");
    if is_ltx {
        return launch.compiled.motion_module_node_id.is_none();
    }
    if launch.compiled.motion_module_node_id.is_some() {
        return true;
    }
    launch.compiled.motion_module_node_id.is_none() && !launch.compiled.i2v_anchor_mode
}

fn classify_remote_preflight_error(error: &str) -> &'static str {
    let lower = error.to_ascii_lowercase();
    if lower.contains("unauthenticated")
        || lower.contains("missing authorization")
        || lower.contains("permissiondenied")
        || lower.contains("token")
    {
        "authentication"
    } else if lower.contains("certificate") || lower.contains("tls") {
        "tls"
    } else if lower.contains("not found")
        || lower.contains("allowlist")
        || lower.contains("checkpoint")
        || lower.contains("model")
    {
        "asset"
    } else if lower.contains("connect")
        || lower.contains("transport")
        || lower.contains("timed out")
        || lower.contains("dns")
    {
        "connectivity"
    } else {
        "worker"
    }
}

fn preflight_remote_worker(
    endpoint: &str,
    cancel_flag: &Arc<AtomicBool>,
) -> Result<String, String> {
    if cancel_flag.load(Ordering::SeqCst) {
        return Err("Generation cancelled by user.".into());
    }
    let endpoint = endpoint.trim();
    let endpoint = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        endpoint.to_string()
    } else {
        format!("http://{endpoint}")
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("failed creating probe runtime: {error}"))?;
    let cancel_watch = Arc::clone(cancel_flag);
    runtime.block_on(async {
        let cancel_fut = async {
            loop {
                if cancel_watch.load(Ordering::SeqCst) {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        };
        let probe_fut = async {
            let mut client = DistributedCoordinatorClient::connect_with_token(
                endpoint.clone(),
                crate::rpc_token::get(),
            )
            .await
            .map_err(|error| error.to_string())?;
            let info = client
                .probe_worker()
                .await
                .map_err(|error| error.to_string())?;
            Ok::<String, String>(format!(
                "{} / {} / gpu={} / vram={:.1} GiB / image routes={}",
                info.node_id,
                info.backend,
                if info.gpu_arch.trim().is_empty() {
                    "unknown"
                } else {
                    info.gpu_arch.as_str()
                },
                info.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                if info.supported_image_routes.is_empty() {
                    "unknown".into()
                } else {
                    info.supported_image_routes.join(",")
                }
            ))
        };
        tokio::select! {
            _ = cancel_fut => Err("Generation cancelled by user.".into()),
            res = tokio::time::timeout(std::time::Duration::from_secs(8), probe_fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err(format!("timed out connecting to worker {endpoint} after 8s")),
            }
        }
    })
}

fn run_remote_ltx_video(
    launch: &ImageWorkflowLaunch,
    model_path: &Path,
    prompt: &str,
    worker_endpoint: &str,
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
    total_steps: usize,
) -> Result<zigma_core::inference::video_pipeline::VideoGenerationOutput, String> {
    let endpoint =
        if worker_endpoint.starts_with("http://") || worker_endpoint.starts_with("https://") {
            worker_endpoint.to_string()
        } else {
            format!("http://{worker_endpoint}")
        };
    let inline_i2v_image = if let Some(path) = launch.i2v_source_image_path.as_ref() {
        if !path.is_file() {
            return Err(format!("I2V source image not found: {}", path.display()));
        }
        Some(std::fs::read(path).map_err(|error| {
            format!(
                "Failed reading I2V source image {}: {error}",
                path.display()
            )
        })?)
    } else {
        None
    };
    let i2v_filename = launch
        .i2v_source_image_path
        .as_ref()
        .and_then(|path| path.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or("source.png")
        .to_string();
    let job_id = format!("ui-ltx-{}-{}", zigma_core::db::now_ms(), launch.seed);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("failed creating remote LTX runtime: {error}"))?;
    let tx = tx.clone();
    let cancel_flag = Arc::clone(cancel_flag);
    runtime.block_on(async move {
        let mut client = DistributedCoordinatorClient::connect_with_token(
            endpoint.clone(),
            crate::rpc_token::get(),
        )
        .await
        .map_err(|error| format!("Failed connecting to LTX worker {endpoint}: {error}"))?;
        let mut cancel_client = client.clone();
        let cancel_job_id = job_id.clone();
        let cancel_watch = Arc::clone(&cancel_flag);
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_watch = Arc::clone(&done_flag);
        tokio::spawn(async move {
            while !done_watch.load(Ordering::Relaxed) {
                if cancel_watch.load(Ordering::SeqCst) {
                    let _ = cancel_client.cancel_ltx_video(&cancel_job_id).await;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
        });

        let mut stream = client
            .generate_ltx_video(zigma_core::zgeneration::GenerateLtxVideoRequest {
                job_id: job_id.clone(),
                model_path: zigma_core::training::logical_worker_asset_reference(model_path),
                vae_path: launch
                    .ltx_vae_path
                    .as_ref()
                    .map(|path| zigma_core::training::logical_worker_asset_reference(path))
                    .unwrap_or_default(),
                t5_path: launch
                    .ltx_t5_path
                    .as_ref()
                    .map(|path| zigma_core::training::logical_worker_asset_reference(path))
                    .unwrap_or_default(),
                t5_tokenizer_path: String::new(),
                prompt: prompt.to_string(),
                negative_prompt: launch.negative_prompt.clone(),
                width: launch.width,
                height: launch.height,
                num_frames: (launch.num_frames as usize).clamp(9, 65) as u32,
                fps: launch.fps.clamp(1, 60),
                steps: total_steps as u32,
                cfg_scale: f64::from(launch.cfg_scale),
                stg_scale: launch.ltx_stg_scale.max(0.0),
                seed: launch.seed,
                inline_i2v_image: inline_i2v_image.unwrap_or_default(),
                inline_i2v_filename: i2v_filename,
            })
            .await
            .map_err(|error| format!("Failed starting remote LTX generation: {error}"))?;

        let mut frames = Vec::new();
        let mut frames_png = Vec::new();
        let mut device_label = String::new();
        let mut architecture = "LTX-Video 2B (remote worker)".to_string();
        while let Some(event) = stream
            .message()
            .await
            .map_err(|error| format!("Remote LTX stream failed: {error}"))?
        {
            let kind = event.kind;
            if kind == zigma_core::zgeneration::LtxVideoEventKind::LtxVideoEventStage as i32 {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: 0,
                    total_steps,
                    ms_per_step: 0.0,
                    status: format!("Remote LTX: {}", event.status),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind == zigma_core::zgeneration::LtxVideoEventKind::LtxVideoEventStep as i32 {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: event.step as usize,
                    total_steps: event.total_steps.max(total_steps as u32) as usize,
                    ms_per_step: event.step_ms,
                    status: format!(
                        "Remote LTX-Video step {}/{} ({:.1} ms/step)",
                        event.step, event.total_steps, event.step_ms
                    ),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind == zigma_core::zgeneration::LtxVideoEventKind::LtxVideoEventFrame as i32
            {
                let image = image::load_from_memory(&event.frame_png)
                    .map_err(|error| format!("Remote LTX frame decode failed: {error}"))?
                    .to_rgba8();
                frames.push(zigma_core::inference::sd_pipeline::SdImageBuffer {
                    width: image.width(),
                    height: image.height(),
                    rgba: image.into_raw(),
                });
                frames_png.push(event.frame_png);
                if !event.device_label.is_empty() {
                    device_label = event.device_label;
                }
                if !event.architecture.is_empty() {
                    architecture = event.architecture;
                }
            } else if kind
                == zigma_core::zgeneration::LtxVideoEventKind::LtxVideoEventCompleted as i32
            {
                if !event.device_label.is_empty() {
                    device_label = event.device_label;
                }
                if !event.architecture.is_empty() {
                    architecture = event.architecture;
                }
            } else if kind == zigma_core::zgeneration::LtxVideoEventKind::LtxVideoEventError as i32
            {
                return Err(event.status);
            }
        }
        done_flag.store(true, Ordering::Relaxed);
        if frames.is_empty() {
            return Err("Remote LTX worker returned no frames".into());
        }
        Ok(
            zigma_core::inference::video_pipeline::VideoGenerationOutput {
                frames,
                frames_png,
                device_label,
                architecture,
                stage_timings: zigma_core::inference::sd_pipeline::SdStageTimings::default(),
            },
        )
    })
}

fn run_remote_dit_image(
    launch: &ImageWorkflowLaunch,
    model_path: &Path,
    prompt: &str,
    worker_endpoint: &str,
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
    total_steps: usize,
) -> Result<zigma_core::inference::sd_pipeline::SdGenerationOutput, String> {
    let endpoint =
        if worker_endpoint.starts_with("http://") || worker_endpoint.starts_with("https://") {
            worker_endpoint.to_string()
        } else {
            format!("http://{worker_endpoint}")
        };
    let job_id = format!("ui-dit-{}-{}", zigma_core::db::now_ms(), launch.seed);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("failed creating remote DiT runtime: {error}"))?;
    let tx = tx.clone();
    let cancel_flag = Arc::clone(cancel_flag);
    runtime.block_on(async move {
        let mut client = DistributedCoordinatorClient::connect_with_token(
            endpoint.clone(),
            crate::rpc_token::get(),
        )
        .await
        .map_err(|error| format!("Failed connecting to DiT worker {endpoint}: {error}"))?;
        let mut cancel_client = client.clone();
        let cancel_job_id = job_id.clone();
        let cancel_watch = Arc::clone(&cancel_flag);
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_watch = Arc::clone(&done_flag);
        tokio::spawn(async move {
            while !done_watch.load(Ordering::Relaxed) {
                if cancel_watch.load(Ordering::SeqCst) {
                    let _ = cancel_client.cancel_dit_image(&cancel_job_id).await;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
        });
        let mut stream = client
            .generate_dit_image(zigma_core::zgeneration::GenerateDitImageRequest {
                job_id: job_id.clone(),
                model_path: zigma_core::training::logical_worker_asset_reference(model_path),
                text_encoder_path: launch
                    .ltx_t5_path
                    .as_ref()
                    .map(|path| zigma_core::training::logical_worker_asset_reference(path))
                    .unwrap_or_default(),
                vae_path: launch
                    .ltx_vae_path
                    .as_ref()
                    .map(|path| zigma_core::training::logical_worker_asset_reference(path))
                    .unwrap_or_default(),
                prompt: prompt.to_string(),
                negative_prompt: launch.negative_prompt.clone(),
                width: launch.width,
                height: launch.height,
                steps: total_steps as u32,
                cfg_scale: f64::from(launch.cfg_scale),
                seed: launch.seed,
            })
            .await
            .map_err(|error| format!("Failed starting remote DiT generation: {error}"))?;
        let mut image = None;
        let mut device_label = String::new();
        let mut architecture = "DiT GGUF (remote worker)".to_string();
        while let Some(event) = stream
            .message()
            .await
            .map_err(|error| format!("Remote DiT stream failed: {error}"))?
        {
            let kind = event.kind;
            if kind == zigma_core::zgeneration::DitImageEventKind::DitImageEventStage as i32 {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: 0,
                    total_steps,
                    ms_per_step: 0.0,
                    status: format!("Remote DiT: {}", event.status),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind == zigma_core::zgeneration::DitImageEventKind::DitImageEventStep as i32 {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: event.step as usize,
                    total_steps: event.total_steps.max(total_steps as u32) as usize,
                    ms_per_step: event.step_ms,
                    status: format!(
                        "Remote DiT step {}/{} ({:.1} ms/step)",
                        event.step, event.total_steps, event.step_ms
                    ),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind
                == zigma_core::zgeneration::DitImageEventKind::DitImageEventCompleted as i32
            {
                let decoded = image::load_from_memory(&event.image_png)
                    .map_err(|error| format!("Remote DiT image decode failed: {error}"))?
                    .to_rgba8();
                image = Some(zigma_core::inference::sd_pipeline::SdImageBuffer {
                    width: decoded.width(),
                    height: decoded.height(),
                    rgba: decoded.into_raw(),
                });
                if !event.device_label.is_empty() {
                    device_label = event.device_label;
                }
                if !event.architecture.is_empty() {
                    architecture = event.architecture;
                }
            } else if kind == zigma_core::zgeneration::DitImageEventKind::DitImageEventError as i32
            {
                return Err(event.status);
            }
        }
        done_flag.store(true, Ordering::Relaxed);
        let image = image.ok_or_else(|| "Remote DiT worker returned no image".to_string())?;
        Ok(zigma_core::inference::sd_pipeline::SdGenerationOutput {
            image,
            device_label,
            architecture,
            stage_timings: zigma_core::inference::sd_pipeline::SdStageTimings::default(),
            fallback_events: Vec::new(),
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn run_remote_motion_video(
    launch: &ImageWorkflowLaunch,
    model_path: &Path,
    motion_module_path: &Path,
    prompt: &str,
    worker_endpoint: &str,
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
    total_steps: usize,
) -> Result<zigma_core::inference::video_pipeline::VideoGenerationOutput, String> {
    let endpoint =
        if worker_endpoint.starts_with("http://") || worker_endpoint.starts_with("https://") {
            worker_endpoint.to_string()
        } else {
            format!("http://{worker_endpoint}")
        };
    let inline_i2v_image = if launch.compiled.i2v_anchor_mode {
        if let Some(path) = launch.i2v_source_image_path.as_ref() {
            if !path.is_file() {
                return Err(format!("I2V source image not found: {}", path.display()));
            }
            Some(std::fs::read(path).map_err(|error| {
                format!(
                    "Failed reading I2V source image {}: {error}",
                    path.display()
                )
            })?)
        } else {
            None
        }
    } else {
        None
    };
    let inline_i2v_filename = launch
        .i2v_source_image_path
        .as_ref()
        .and_then(|path| path.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or("source.png")
        .to_string();
    let job_id = format!("ui-motion-{}-{}", zigma_core::db::now_ms(), launch.seed);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("failed creating remote motion-video runtime: {error}"))?;
    let tx = tx.clone();
    let cancel_flag = Arc::clone(cancel_flag);
    runtime.block_on(async move {
        let mut client = DistributedCoordinatorClient::connect_with_token(
            endpoint.clone(),
            crate::rpc_token::get(),
        )
        .await
        .map_err(|error| format!("Failed connecting to motion-video worker {endpoint}: {error}"))?;
        let mut cancel_client = client.clone();
        let cancel_job_id = job_id.clone();
        let cancel_watch = Arc::clone(&cancel_flag);
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_watch = Arc::clone(&done_flag);
        tokio::spawn(async move {
            while !done_watch.load(Ordering::Relaxed) {
                if cancel_watch.load(Ordering::SeqCst) {
                    let _ = cancel_client.cancel_motion_video(&cancel_job_id).await;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
        });
        let mut stream = client
            .generate_motion_video(zigma_core::zgeneration::GenerateMotionVideoRequest {
                job_id: job_id.clone(),
                model_path: zigma_core::training::logical_worker_asset_reference(model_path),
                motion_module_path: zigma_core::training::logical_worker_asset_reference(
                    motion_module_path,
                ),
                lora_path: launch
                    .lora_path
                    .as_ref()
                    .map(|path| {
                        zigma_core::training::logical_worker_asset_reference(Path::new(path))
                    })
                    .unwrap_or_default(),
                lora_scale: launch.lora_scale,
                prompt: prompt.to_string(),
                negative_prompt: launch.negative_prompt.clone(),
                width: launch.width,
                height: launch.height,
                num_frames: (launch.num_frames as usize).clamp(2, 64) as u32,
                fps: launch.fps.clamp(1, 30),
                steps: total_steps as u32,
                cfg_scale: f64::from(launch.cfg_scale),
                motion_scale: launch.motion_scale,
                temporal_noise_alpha: 0.1,
                seed: launch.seed,
                i2v_noise_aug: launch.i2v_noise_aug,
                sampler: launch.sampler.clone(),
                scheduler: launch.scheduler.clone(),
                inline_i2v_image: inline_i2v_image.unwrap_or_default(),
                inline_i2v_filename,
            })
            .await
            .map_err(|error| format!("Failed starting remote motion-video generation: {error}"))?;
        let mut frames = Vec::new();
        let mut frames_png = Vec::new();
        let mut device_label = String::new();
        let mut architecture = "MotionModule video (remote worker)".to_string();
        while let Some(event) = stream
            .message()
            .await
            .map_err(|error| format!("Remote motion-video stream failed: {error}"))?
        {
            let kind = event.kind;
            if kind == zigma_core::zgeneration::MotionVideoEventKind::MotionVideoEventStage as i32 {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: 0,
                    total_steps,
                    ms_per_step: 0.0,
                    status: format!("Remote MotionModule: {}", event.status),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind
                == zigma_core::zgeneration::MotionVideoEventKind::MotionVideoEventStep as i32
            {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: event.step as usize,
                    total_steps: event.total_steps.max(total_steps as u32) as usize,
                    ms_per_step: event.step_ms,
                    status: format!(
                        "Remote MotionModule step {}/{} ({:.1} ms/step)",
                        event.step, event.total_steps, event.step_ms
                    ),
                    expanded_prompt: None,
                    preview_png: None,
                });
            } else if kind
                == zigma_core::zgeneration::MotionVideoEventKind::MotionVideoEventFrame as i32
            {
                let decoded = image::load_from_memory(&event.frame_png)
                    .map_err(|error| format!("Remote motion-video frame decode failed: {error}"))?
                    .to_rgba8();
                frames.push(zigma_core::inference::sd_pipeline::SdImageBuffer {
                    width: decoded.width(),
                    height: decoded.height(),
                    rgba: decoded.into_raw(),
                });
                frames_png.push(event.frame_png);
                if !event.device_label.is_empty() {
                    device_label = event.device_label;
                }
                if !event.architecture.is_empty() {
                    architecture = event.architecture;
                }
            } else if kind
                == zigma_core::zgeneration::MotionVideoEventKind::MotionVideoEventCompleted as i32
            {
                if !event.device_label.is_empty() {
                    device_label = event.device_label;
                }
                if !event.architecture.is_empty() {
                    architecture = event.architecture;
                }
            } else if kind
                == zigma_core::zgeneration::MotionVideoEventKind::MotionVideoEventError as i32
            {
                return Err(event.status);
            }
        }
        done_flag.store(true, Ordering::Relaxed);
        if frames.is_empty() {
            return Err("Remote MotionModule worker returned no frames".into());
        }
        Ok(
            zigma_core::inference::video_pipeline::VideoGenerationOutput {
                frames,
                frames_png,
                device_label,
                architecture,
                stage_timings: zigma_core::inference::sd_pipeline::SdStageTimings::default(),
            },
        )
    })
}

fn run_scratch_dit_node_workflow(
    launch: ImageWorkflowLaunch,
    ckpt_dir: &Path,
    compiled: crate::image_graph::CompiledImageGraph,
    tx: mpsc::Sender<UiEvent>,
    started: Instant,
    batch_done: bool,
) -> bool {
    let total_steps = launch.steps.max(1);
    let _ = tx.send(UiEvent::ImageNodeProgress {
        node_id: Some(compiled.sampler_node_id),
        step: 0,
        total_steps,
        ms_per_step: 0.0,
        status: format!(
            "Sampling Scratch DiT (No SDXL) from {}…",
            ckpt_dir.display()
        ),
        expanded_prompt: None,
        preview_png: None,
    });

    type ScratchPromptEncoder = Box<dyn Fn(&str) -> Vec<u32>>;
    let tok_path = Path::new("data/master_v3/tokenizer-zigma-z2.json");
    let encoder: ScratchPromptEncoder = if tok_path.is_file() {
        match zigma_core::training::corpus_bpe::CorpusBpeTokenizer::from_file(tok_path) {
            Ok(tok) => Box::new(move |text: &str| tok.encode_ids(text).unwrap_or_default()),
            Err(_) => Box::new(|text: &str| text.bytes().map(|b| b as u32).collect()),
        }
    } else {
        Box::new(|text: &str| text.bytes().map(|b| b as u32).collect())
    };

    let job_id = format!("scratch_dit_{}_{}", zigma_core::db::now_ms(), launch.seed);
    let out_dir = PathBuf::from(".zigma/outputs");
    let _ = std::fs::create_dir_all(&out_dir);
    let out_path = out_dir.join(format!("{job_id}.png"));
    let prefer_metal = !launch.backend.eq_ignore_ascii_case("cpu");

    if let Err(e) = zigma_core::training::image_scratch::generate_scratch_dit(
        ckpt_dir,
        encoder,
        &launch.prompt,
        &launch.negative_prompt,
        total_steps,
        f64::from(launch.cfg_scale),
        launch.seed,
        &out_path,
        prefer_metal,
    ) {
        let _ = tx.send(UiEvent::Error(format!(
            "Scratch DiT generation failed: {e}"
        )));
        return false;
    }

    let png_bytes = match std::fs::read(&out_path) {
        Ok(b) => b,
        Err(e) => {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to read generated {}: {e}",
                out_path.display()
            )));
            return false;
        }
    };
    let (w, h) = image::load_from_memory(&png_bytes)
        .map(|im| (im.width(), im.height()))
        .unwrap_or((64, 64));
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = total_ms / total_steps as f64;

    let row = zigma_core::db::ImageGenerationRow {
        job_id,
        prompt: launch.prompt,
        expanded_prompt: String::new(),
        negative_prompt: launch.negative_prompt,
        model_path: launch.model_path,
        lora_path: None,
        lora_scale: 0.0,
        width: w,
        height: h,
        steps: total_steps as u32,
        cfg_scale: f64::from(launch.cfg_scale),
        seed: launch.seed,
        sampler: "flow_match_euler".into(),
        backend: if prefer_metal {
            "ScratchDiT (Metal)".into()
        } else {
            "ScratchDiT (CPU)".into()
        },
        total_ms,
        ms_per_step,
        output_png_path: out_path.display().to_string(),
        workflow_json: launch.workflow_json,
        created_at_ms: zigma_core::db::now_ms(),
    };

    if compiled.save_to_disk {
        if let Ok(db) = ZirconDb::open_default() {
            let _ = db.insert_image_generation(&row);
        }
    }

    let _ = tx.send(UiEvent::ImageWorkflowFinished {
        row: Box::new(row),
        png_bytes,
        video_frames_png: Vec::new(),
        node_timings: Vec::new(),
        batch_done,
    });
    true
}

pub(crate) fn apply_param_override_to_launch(
    item: &mut ImageWorkflowLaunch,
    ov: &crate::image_graph::ResolvedParamOverride,
) {
    if let Some(steps) = ov.steps {
        item.steps = steps.clamp(1, 150);
    }
    if let Some(cfg_scale) = ov.cfg_scale {
        item.cfg_scale = cfg_scale.clamp(0.5, 30.0);
    }
    if let Some(denoise) = ov.denoise {
        item.denoise = denoise.clamp(0.0, 1.0);
    }
    if let Some(seed) = ov.seed {
        item.seed = seed;
    }
    if let Some(width) = ov.width {
        item.width = width.clamp(256, 2048);
    }
    if let Some(height) = ov.height {
        item.height = height.clamp(256, 2048);
    }
    if let Some(lora_scale) = ov.lora_scale {
        item.lora_scale = lora_scale.clamp(-2.0, 2.0);
    }
    if let Some(temperature) = ov.temperature {
        item.temperature = temperature.clamp(0.0, 2.0);
    }
    if let Some(motion_scale) = ov.motion_scale {
        item.motion_scale = motion_scale.clamp(0.1, 2.5);
    }
    if let Some(num_frames) = ov.num_frames {
        item.num_frames = num_frames.clamp(2, 65);
    }
    if let Some(fps) = ov.fps {
        item.fps = fps.clamp(1, 60);
    }
    if let Some(ref sampler) = ov.sampler {
        item.sampler = sampler.clone();
    }
    if let Some(ref scheduler) = ov.scheduler {
        item.scheduler = scheduler.clone();
    }
    if let Some(ref prompt) = ov.prompt {
        item.prompt = prompt.clone();
    }
    if let Some(ref negative_prompt) = ov.negative_prompt {
        item.negative_prompt = negative_prompt.clone();
    }
}

pub(crate) fn apply_device_overrides_to_launch(item: &mut ImageWorkflowLaunch) {
    // Respect explicit top-level Local device selection so stale per-node `peer:...` overrides
    // saved in older profiles never silently hijack local Metal runs back to a remote worker.
    if item.backend.eq_ignore_ascii_case("local-m4") || item.backend.eq_ignore_ascii_case("local") {
        item.worker_endpoint = None;
        return;
    }
    let preferred_node_ids = [
        Some(item.compiled.sampler_node_id),
        item.compiled.checkpoint_node_id,
        Some(item.compiled.vae_node_id),
    ];
    let selected_override = preferred_node_ids.into_iter().flatten().find_map(|nid| {
        item.compiled
            .device_overrides
            .iter()
            .find(|(id, _)| *id == nid)
            .map(|(_, dev)| dev.as_str())
    });
    let Some(dev) = selected_override else {
        return;
    };
    let trimmed = dev.trim();
    if trimmed.eq_ignore_ascii_case("metal") || trimmed.eq_ignore_ascii_case("local") {
        item.backend = "local-m4".into();
        item.worker_endpoint = None;
    } else if trimmed.eq_ignore_ascii_case("cuda") {
        item.backend = "worker-gtx1070".into();
    } else if let Some(peer_url) = trimmed
        .strip_prefix("peer:")
        .or_else(|| trimmed.strip_prefix("http://").map(|_| trimmed))
        .or_else(|| trimmed.strip_prefix("https://").map(|_| trimmed))
    {
        let peer_clean = peer_url.trim();
        if !peer_clean.is_empty() {
            item.backend = "remote".into();
            item.worker_endpoint = Some(peer_clean.to_string());
        }
    }
}

pub(super) fn handle_queue_image_workflow(
    launch: Box<ImageWorkflowLaunch>,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    if cancel_flag.load(Ordering::SeqCst) {
        return;
    }
    let tx_clone = tx.clone();
    let _ = thread::Builder::new()
        .name("zigma-image-gen".into())
        .spawn(move || {
            // Acquire the run serialization lock cooperatively so cancellation works immediately
            // and the UI clearly reports when waiting for a previous run to release GPU/worker.
            let mut notified_waiting = false;
            let _run_guard = loop {
                if cancel_flag.load(Ordering::SeqCst) {
                    return;
                }
                match image_gen_run_lock().try_lock() {
                    Ok(g) => break g,
                    Err(std::sync::TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        if !notified_waiting {
                            notified_waiting = true;
                            let _ = tx_clone.send(UiEvent::ImageNodeProgress {
                                node_id: None,
                                step: 0,
                                total_steps: launch.steps.max(1),
                                ms_per_step: 0.0,
                                status: "Waiting for previous generation to finish releasing GPU/worker…".into(),
                                expanded_prompt: None,
                                preview_png: None,
                            });
                        }
                        thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            };
            if cancel_flag.load(Ordering::SeqCst) {
                return;
            }
            let panic_tx = tx_clone.clone();
            let panic_cancel = Arc::clone(&cancel_flag);
            let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let sweep_runs = launch.compiled.resolved_runs.clone();
                if sweep_runs.len() > 1 {
                    let total_cells = sweep_runs.len();
                    for (cell_idx, ov) in sweep_runs.iter().enumerate() {
                        if cell_idx > 0 && cancel_flag.load(Ordering::SeqCst) {
                            break;
                        }
                        let mut item = (*launch).clone();
                        apply_param_override_to_launch(&mut item, ov);
                        apply_device_overrides_to_launch(&mut item);
                        if let Some(ref tag) = ov.label {
                            let _ = tx_clone.send(UiEvent::ImageNodeProgress {
                                node_id: Some(item.compiled.sampler_node_id),
                                step: 0,
                                total_steps: item.steps,
                                ms_per_step: 0.0,
                                status: format!(
                                    "XY Sweep [{}/{}]: {}",
                                    cell_idx + 1,
                                    total_cells,
                                    tag
                                ),
                                expanded_prompt: None,
                                preview_png: None,
                            });
                        }
                        let batch_done = cell_idx + 1 == total_cells;
                        let ok = run_image_workflow(
                            item,
                            tx_clone.clone(),
                            Arc::clone(&cancel_flag),
                            batch_done,
                        );
                        if !ok {
                            break;
                        }
                    }
                    return;
                }

                let total_batch = launch.batch_count.clamp(1, 4);
                let base_seed = launch.seed;
                let single_override = sweep_runs.first().cloned();
                for b_idx in 0..total_batch {
                    if b_idx > 0 && cancel_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut item = (*launch).clone();
                    if let Some(ref ov) = single_override {
                        apply_param_override_to_launch(&mut item, ov);
                        if ov.seed.is_none() {
                            item.seed = base_seed.wrapping_add(b_idx as u64);
                        } else if b_idx > 0 {
                            item.seed = item.seed.wrapping_add(b_idx as u64);
                        }
                    } else {
                        item.seed = base_seed.wrapping_add(b_idx as u64);
                    }
                    apply_device_overrides_to_launch(&mut item);
                    let batch_done = b_idx + 1 == total_batch;
                    let ok = run_image_workflow(
                        item,
                        tx_clone.clone(),
                        Arc::clone(&cancel_flag),
                        batch_done,
                    );
                    if !ok {
                        break;
                    }
                }
            }));
            if let Err(payload) = run_result {
                if !panic_cancel.load(Ordering::SeqCst) {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unexpected internal panic".to_string());
                    let _ = panic_tx.send(UiEvent::Error(format!(
                        "Image generation worker aborted: {msg}"
                    )));
                }
            }
        });
}

pub(super) fn run_image_workflow(
    mut launch: ImageWorkflowLaunch,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
    batch_done: bool,
) -> bool {
    let started = Instant::now();
    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }
    let guardrail = SecretGuardrail::new();
    if let Err(violation) = guardrail.validate_prompt_template(&launch.prompt) {
        let _ = tx.send(UiEvent::Error(format!(
            "Day-Zero Security Guardrail blocked prompt: {violation}"
        )));
        return false;
    }

    let compiled = launch.compiled.clone();
    let emit_lifecycle = |node_id: usize, state: NodeLifecycleState, elapsed_ms: Option<f64>| {
        let _ = tx.send(UiEvent::ImageNodeLifecycle {
            node_id,
            state,
            elapsed_ms,
        });
    };
    let emit_cache_stats = || {
        let stats = workflow_artifact_cache_stats();
        let _ = tx.send(UiEvent::ImageCacheTelemetry {
            hits: stats.hits,
            misses: stats.misses,
            used_bytes: stats.used_bytes,
            entries: stats.entries,
        });
    };
    for &nid in &compiled.execution_order {
        emit_lifecycle(nid, NodeLifecycleState::Queued, None);
    }
    for &nid in &compiled.bypassed_node_ids {
        emit_lifecycle(nid, NodeLifecycleState::Bypassed, None);
    }
    for &nid in &compiled.muted_node_ids {
        emit_lifecycle(nid, NodeLifecycleState::Muted, None);
    }

    let mut node_timings: Vec<(usize, f64)> = Vec::new();
    let mut record_node_timing = |node_id: usize, ms: f64| {
        if let Some((_, existing)) = node_timings.iter_mut().find(|(id, _)| *id == node_id) {
            *existing += ms;
        } else {
            node_timings.push((node_id, ms));
        }
    };

    let item_digest = compute_launch_item_digest(&launch);
    let llm_item_digest = compute_llm_item_digest(&launch);

    let ckpt_dir = PathBuf::from(launch.model_path.trim());
    if ckpt_dir.is_dir()
        && ckpt_dir.join("config.json").is_file()
        && ckpt_dir.join("model.safetensors").is_file()
    {
        return run_scratch_dit_node_workflow(launch, &ckpt_dir, compiled, tx, started, batch_done);
    }

    let explicit_remote = is_explicit_remote_target(&launch.backend);
    if explicit_remote && launch.worker_endpoint.is_none() {
        let _ = tx.send(UiEvent::Error(
            "Remote image generation was selected, but no worker endpoint is configured.".into(),
        ));
        return false;
    }
    if explicit_remote && !supports_current_remote_image_route(&launch) {
        let _ = tx.send(UiEvent::Error(
            "Remote image generation supports safetensors SD/SDXL, standalone DiT/Flux GGUF, LTX-Video, and MotionModule video routes; anchor-only non-LTX I2V still requires local execution. Select Auto or Local for that workflow.".into(),
        ));
        return false;
    }
    if let Some(endpoint) = launch
        .worker_endpoint
        .clone()
        .filter(|_| explicit_remote || supports_current_remote_image_route(&launch))
    {
        let _ = tx.send(UiEvent::ImageNodeProgress {
            node_id: None,
            step: 0,
            total_steps: launch.steps,
            ms_per_step: 0.0,
            status: format!("Checking remote worker {endpoint} before generation…"),
            expanded_prompt: None,
            preview_png: None,
        });
        match preflight_remote_worker(&endpoint, &cancel_flag) {
            Ok(worker) => {
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: 0,
                    total_steps: launch.steps,
                    ms_per_step: 0.0,
                    status: format!("Remote worker ready: {worker}"),
                    expanded_prompt: None,
                    preview_png: None,
                });
            }
            Err(error) => {
                if cancel_flag.load(Ordering::SeqCst) {
                    return false;
                }
                let category = classify_remote_preflight_error(&error);
                let detail =
                    format!("Remote worker preflight failed ({category}) for {endpoint}: {error}");
                if explicit_remote {
                    let _ = tx.send(UiEvent::Error(format!(
                        "{detail}. Remote target was selected, so local fallback is disabled."
                    )));
                    return false;
                }
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: None,
                    step: 0,
                    total_steps: launch.steps,
                    ms_per_step: 0.0,
                    status: format!("{detail}; Auto mode will continue locally."),
                    expanded_prompt: None,
                    preview_png: None,
                });
                launch.worker_endpoint = None;
            }
        }
    }

    // Optional Zigma / Cora LLM Prompt Expander node (only when wired & active in graph)
    let mut final_prompt = launch.prompt.clone();
    let mut prompt_was_expanded = false;
    let model_is_cora_llm = zigma_core::inference::model_loader::is_llm_safetensors(Path::new(
        launch.model_path.trim(),
    ));
    let effective_llm_ckpt = if model_is_cora_llm {
        Some(PathBuf::from(launch.model_path.trim()))
    } else {
        launch.llm_checkpoint.clone()
    };
    if let Some(llm_node_id) = compiled.llm_expander_node_id {
        if launch.use_llm_expander {
            let llm_cache_key = launch
                .node_digests
                .get(&llm_node_id)
                .map(|d| format!("llm:{d}:{llm_item_digest}"));
            if let Some(CachedArtifact::ExpandedPrompt(cached_prompt)) =
                llm_cache_key.as_deref().and_then(cache_get)
            {
                final_prompt = cached_prompt;
                prompt_was_expanded = final_prompt != launch.prompt;
                record_node_timing(llm_node_id, 0.1);
                emit_lifecycle(llm_node_id, NodeLifecycleState::Cached, Some(0.1));
                emit_cache_stats();
            } else {
                let t_llm = Instant::now();
                emit_lifecycle(llm_node_id, NodeLifecycleState::Running, None);
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: Some(llm_node_id),
                    step: 0,
                    total_steps: launch.steps,
                    ms_per_step: 0.0,
                    status: "Expanding prompt with Cora / Zigma LLM checkpoint...".into(),
                    expanded_prompt: None,
                    preview_png: None,
                });
                if let Some(ref ckpt_path) = effective_llm_ckpt {
                    if zigma_core::inference::model_loader::is_llm_safetensors(ckpt_path) {
                        let director_sys = "You are a visual prompt director. Convert the user's idea into a concise comma-separated visual prompt describing subject, composition, setting, and lighting. Output ONLY comma-separated visual tags.";
                        let llm_params =
                            zigma_core::inference::model_loader::SafetensorsLlmParams {
                                model_path: ckpt_path.clone(),
                                tokenizer_path: None,
                                prompt: format!("Scene idea: {}\nVisual tags:", launch.prompt),
                                system_prompt: Some(director_sys.to_string()),
                                max_new_tokens: 48,
                                temperature: launch.temperature,
                                top_k: 40,
                                top_p: 0.9,
                                seed: launch.seed,
                                stop_sequence: Some("\n".to_string()),
                                repeat_penalty: 1.12,
                            };
                        if let Ok(out) =
                            zigma_core::inference::model_loader::run_safetensors_llm_generation(
                                &llm_params,
                                |_| {},
                            )
                        {
                            let cleaned = out.text.trim();
                            if !cleaned.is_empty() {
                                final_prompt = cleaned.to_string();
                            }
                        }
                    } else if let Ok(ckpt) = CheckpointManager::load(ckpt_path) {
                        let mut model = TransformerLm::new(ckpt.config);
                        model.load_weights(&ckpt.weights);
                        let ckpt_trainer = ckpt.resume.trainer.as_ref();
                        if let Ok(tok) = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                            explicit_path: None,
                            explicit_strategy: None,
                            checkpoint_path: Some(ckpt_path),
                            model_vocab_size: model.config.vocab_size,
                            checkpoint_tokenizer_id: ckpt_trainer
                                .and_then(|t| t.tokenizer_id.as_deref()),
                            checkpoint_tokenizer_sha256: ckpt_trainer
                                .and_then(|t| t.tokenizer_sha256.as_deref()),
                        }) {
                            let params = SamplingParams {
                                prompt: &launch.prompt,
                                tokens: 18,
                                temperature: launch.temperature,
                                top_k: 30,
                                top_p: 0.9,
                                repeat_penalty: 1.1,
                                seed: launch.seed,
                            };
                            if let Ok(out) = execute_model_generation(
                                &model,
                                &params,
                                None,
                                None,
                                false,
                                tok.as_ref(),
                                None,
                                |_| {},
                            ) {
                                let expanded = out.text.trim();
                                if !expanded.is_empty() {
                                    final_prompt = expanded.to_string();
                                }
                            }
                        }
                    }
                }
                prompt_was_expanded = final_prompt != launch.prompt;
                let llm_ms = t_llm.elapsed().as_secs_f64() * 1000.0;
                record_node_timing(llm_node_id, llm_ms);
                // Only cache successful expansions so transient LLM load errors never poison the cache.
                if prompt_was_expanded {
                    if let Some(key) = llm_cache_key {
                        cache_insert(key, CachedArtifact::ExpandedPrompt(final_prompt.clone()));
                    }
                }
                emit_lifecycle(llm_node_id, NodeLifecycleState::Idle, Some(llm_ms));
                emit_cache_stats();
            }
        }
    }

    // Phase 6: Execute any active Governed MCP Tool nodes feeding conditioning prompts.
    if !compiled.mcp_tool_nodes.is_empty() {
        let _ = std::fs::create_dir_all(".zigma/audit");
        let recorder = zigma_core::governance::flight_recorder::FlightRecorder::from_file(
            ".zigma/audit/studio_mcp_flight_recorder.jsonl",
        )
        .unwrap_or_else(|_| zigma_core::governance::flight_recorder::FlightRecorder::in_memory());
        if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            for mcp_cfg in &compiled.mcp_tool_nodes {
                emit_lifecycle(mcp_cfg.node_id, NodeLifecycleState::Running, None);
                let mut breaker =
                    zigma_core::governance::circuit_breaker::DenialOfWalletCircuitBreaker::new(
                        zigma_core::governance::circuit_breaker::CircuitBreakerConfig {
                            task_id: format!("studio-mcp-{}", mcp_cfg.node_id),
                            max_iterations: 4,
                            max_tokens: Some(mcp_cfg.max_tokens.max(256)),
                            consecutive_failure_threshold: 2,
                            ..Default::default()
                        },
                    );
                let registry = zigma_core::mcp::runtime::InMemoryMcpRegistry::new();
                let prompt_copy = final_prompt.clone();
                let tool_name = mcp_cfg.tool_name.clone();
                let report_res = rt.block_on(async {
                    let def = zigma_core::mcp::protocol::McpToolDefinition::new(
                        &tool_name,
                        "Governed Image Studio MCP tool",
                        serde_json::json!({
                            "type": "object",
                            "properties": { "prompt": { "type": "string" } }
                        }),
                    );
                    registry
                        .register_tool(def.clone(), move |args| {
                            let fallback = prompt_copy.clone();
                            async move {
                                let p = args
                                    .get("prompt")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.trim().is_empty())
                                    .unwrap_or(&fallback);
                                Ok(zigma_core::mcp::protocol::McpToolResult::text(
                                    p.to_string(),
                                ))
                            }
                        })
                        .await;
                    let mut stub_node = crate::image_graph::mcp_tool_definition_to_node(
                        mcp_cfg.node_id,
                        &def,
                        [0.0, 0.0],
                    );
                    if let Some(p) = stub_node.params.iter_mut().find(|p| p.key == "prompt") {
                        p.value = crate::image_graph::ParamValue::Text(final_prompt.clone());
                    }
                    if let Some(p) = stub_node.params.iter_mut().find(|p| p.key == "timeout_ms") {
                        p.value = crate::image_graph::ParamValue::Int(mcp_cfg.timeout_ms as i64);
                    }
                    if let Some(p) = stub_node.params.iter_mut().find(|p| p.key == "redact_pii") {
                        p.value = crate::image_graph::ParamValue::Bool(mcp_cfg.redact_pii);
                    }
                    let runtime = zigma_core::mcp::runtime::DecoupledMcpRuntime::new()
                        .with_executor(Arc::new(registry));
                    crate::image_graph::execute_governed_mcp_node(
                        &runtime,
                        &stub_node,
                        &recorder,
                        &mut breaker,
                    )
                    .await
                });
                match report_res {
                    Ok(report) => {
                        if !report.output_text.trim().is_empty() {
                            final_prompt = report.output_text.clone();
                            prompt_was_expanded = true;
                        }
                        let ms = report.elapsed_ms as f64;
                        record_node_timing(mcp_cfg.node_id, ms);
                        emit_lifecycle(mcp_cfg.node_id, report.lifecycle_state, Some(ms));
                        if report.pii_redactions > 0 {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(mcp_cfg.node_id),
                                step: 0,
                                total_steps: launch.steps,
                                ms_per_step: 0.0,
                                status: format!(
                                    "MCP '{}' completed ({} PII item(s) redacted)",
                                    mcp_cfg.title, report.pii_redactions
                                ),
                                expanded_prompt: None,
                                preview_png: None,
                            });
                        }
                    }
                    Err(err) => {
                        emit_lifecycle(mcp_cfg.node_id, NodeLifecycleState::Error, None);
                        let _ = tx.send(UiEvent::ImageNodeProgress {
                            node_id: Some(mcp_cfg.node_id),
                            step: 0,
                            total_steps: launch.steps,
                            ms_per_step: 0.0,
                            status: format!("MCP node '{}' isolated failure: {err}", mcp_cfg.title),
                            expanded_prompt: None,
                            preview_png: None,
                        });
                    }
                }
            }
        }
    }

    // Track upstream CheckpointLoader & CLIP cache markers so downstream parameter edits report
    // cached upstream nodes cleanly over the bridge.
    for upstream_id in [
        compiled.checkpoint_node_id,
        compiled.clip_pos_node_id,
        compiled.clip_neg_node_id,
    ]
    .into_iter()
    .flatten()
    {
        if let Some(d) = launch.node_digests.get(&upstream_id) {
            let key = format!("stage:{upstream_id}:{d}");
            if cache_get(&key).is_some() {
                emit_lifecycle(upstream_id, NodeLifecycleState::Cached, Some(0.1));
            } else {
                emit_lifecycle(upstream_id, NodeLifecycleState::Running, None);
                cache_insert(
                    key,
                    CachedArtifact::StageMarker {
                        label: format!("node#{upstream_id}"),
                    },
                );
            }
        }
    }
    emit_cache_stats();

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    let ckpt_dir = PathBuf::from(launch.model_path.trim());
    if ckpt_dir.is_dir()
        && ckpt_dir.join("config.json").is_file()
        && ckpt_dir.join("model.safetensors").is_file()
    {
        return run_scratch_dit_node_workflow(launch, &ckpt_dir, compiled, tx, started, batch_done);
    }

    let total_steps = launch.steps.max(1);
    let t_sampler = Instant::now();
    let mut neural_video_frames_png: Option<Vec<Vec<u8>>> = None;
    let mut neural_video_rgba_frames: Option<
        Vec<zigma_core::inference::sd_pipeline::SdImageBuffer>,
    > = None;
    let vae_cache_key = (!launch.is_draft
        && !launch.workflow_mode.eq_ignore_ascii_case("ltx")
        && compiled.motion_module_node_id.is_none()
        && !compiled.i2v_anchor_mode)
        .then(|| {
            launch
                .node_digests
                .get(&compiled.vae_node_id)
                .map(|d| format!("vae:{d}:{item_digest}"))
        })
        .flatten();
    let cached_decoded = vae_cache_key.as_deref().and_then(cache_get);
    let mut cached_png_hit: Option<Arc<[u8]>> = None;

    let (base_rgba, sampler_ms, device_label) = if let Some(CachedArtifact::DecodedImage {
        width,
        height,
        rgba,
        png_bytes,
    }) = cached_decoded
    {
        if let Some(img) = image::RgbaImage::from_raw(width, height, rgba.to_vec()) {
            cached_png_hit = Some(png_bytes);
            emit_lifecycle(
                compiled.sampler_node_id,
                NodeLifecycleState::Cached,
                Some(0.1),
            );
            emit_lifecycle(compiled.vae_node_id, NodeLifecycleState::Cached, Some(0.1));
            record_node_timing(compiled.sampler_node_id, 0.1);
            record_node_timing(compiled.vae_node_id, 0.1);
            emit_cache_stats();
            let _ = tx.send(UiEvent::ImageNodeProgress {
                node_id: Some(compiled.vae_node_id),
                step: total_steps,
                total_steps,
                ms_per_step: 0.0,
                status: "Dirty-hash LRU cache hit — reused decoded image without reloading model"
                    .into(),
                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                preview_png: None,
            });
            (img, 0.1, "Dirty-Hash-Cache".to_string())
        } else {
            let _ = tx.send(UiEvent::Error(
                "Cached RGBA buffer dimensions mismatch".into(),
            ));
            return false;
        }
    } else if launch.workflow_mode.eq_ignore_ascii_case("ltx") {
        let model_file = PathBuf::from(launch.model_path.trim());
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "LTX-Video 2B checkpoint not found: {}. Use Browse… to pick an LTX .safetensors or .gguf file.",
                model_file.display()
            )));
            return false;
        }
        let mut step_times = Vec::new();
        let ltx_out = if let Some(endpoint) = launch.worker_endpoint.as_deref() {
            match run_remote_ltx_video(
                &launch,
                &model_file,
                &final_prompt,
                endpoint,
                &tx,
                &cancel_flag,
                total_steps,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(err));
                    return false;
                }
            }
        } else {
            let ltx_params = zigma_core::inference::ltx_pipeline::LtxGenerationParams {
                model_path: model_file,
                vae_path: launch.ltx_vae_path.clone(),
                t5_path: launch.ltx_t5_path.clone(),
                t5_tokenizer_path: None,
                i2v_source_image: launch.i2v_source_image_path.clone(),
                prompt: final_prompt.clone(),
                negative_prompt: launch.negative_prompt.clone(),
                width: launch.width as usize,
                height: launch.height as usize,
                num_frames: (launch.num_frames as usize).clamp(9, 65),
                fps: launch.fps.clamp(1, 60),
                steps: total_steps,
                cfg_scale: f64::from(launch.cfg_scale),
                stg_scale: launch.ltx_stg_scale.max(0.0),
                seed: launch.seed,
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            };
            match zigma_core::inference::ltx_pipeline::run_ltx_video_pipeline_with_events(
                &ltx_params,
                |event| {
                    use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                    match event {
                        SdPipelineEvent::StageStarted { status, .. } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step: 0,
                                total_steps,
                                ms_per_step: 0.0,
                                status,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                        SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps: tot,
                            step_ms,
                            ..
                        } => {
                            step_times.push(step_ms);
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step,
                                total_steps: tot,
                                ms_per_step: step_ms,
                                status: format!(
                                    "LTX-Video 2B FlowMatch step {step}/{tot} ({step_ms:.1} ms/step)"
                                ),
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                        _ => {}
                    }
                },
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(err));
                    return false;
                }
            }
        };
        let first_frame = match ltx_out.frames.first() {
            Some(buf) => {
                match image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba.clone()) {
                    Some(img) => img,
                    None => {
                        let _ = tx.send(UiEvent::Error(
                            "Failed to assemble LTX-Video first frame RGBA".into(),
                        ));
                        return false;
                    }
                }
            }
            None => {
                let _ = tx.send(UiEvent::Error("LTX-Video produced zero frames".into()));
                return false;
            }
        };
        neural_video_frames_png = Some(ltx_out.frames_png);
        neural_video_rgba_frames = Some(ltx_out.frames);
        let denoise_ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum()
        };
        (
            first_frame,
            denoise_ms,
            format!("{} — {}", ltx_out.architecture, ltx_out.device_label),
        )
    } else if compiled.motion_module_node_id.is_some() {
        let mut model_file = PathBuf::from(launch.model_path.trim());
        if zigma_core::inference::model_loader::is_llm_safetensors(&model_file) {
            let fallback = PathBuf::from("models/CyberRealistic_FINAL_FP16.safetensors");
            if fallback.is_file() {
                model_file = fallback;
            }
        }
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "Model checkpoint not found: {}. Use Browse… to pick a .safetensors SD checkpoint.",
                model_file.display()
            )));
            return false;
        }
        let motion_module_path =
            match validate_motion_module_path(launch.motion_module_path.as_ref()) {
                Ok(path) => path,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(err));
                    return false;
                }
            };
        let mut step_times = Vec::new();
        let vid_out = if let Some(endpoint) = launch.worker_endpoint.as_deref() {
            let Some(motion_module_path) = motion_module_path.as_ref() else {
                let _ = tx.send(UiEvent::Error(
                    "Remote MotionModule generation requires a valid motion module checkpoint. Use Browse… to select one.".into(),
                ));
                return false;
            };
            match run_remote_motion_video(
                &launch,
                &model_file,
                motion_module_path,
                &final_prompt,
                endpoint,
                &tx,
                &cancel_flag,
                total_steps,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(err));
                    return false;
                }
            }
        } else {
            let vid_params = zigma_core::inference::video_pipeline::VideoGenerationParams {
                model_path: model_file,
                motion_module_path,
                lora_path: compiled
                    .lora_node_id
                    .and(launch.lora_path.as_ref())
                    .map(PathBuf::from),
                lora_scale: launch.lora_scale,
                i2v_source_image: compiled
                    .i2v_anchor_mode
                    .then(|| launch.i2v_source_image_path.clone())
                    .flatten(),
                i2v_noise_aug: launch.i2v_noise_aug,
                prompt: final_prompt.clone(),
                negative_prompt: launch.negative_prompt.clone(),
                width: launch.width as usize,
                height: launch.height as usize,
                num_frames: (launch.num_frames as usize).clamp(2, 64),
                fps: launch.fps.clamp(1, 30),
                motion_scale: launch.motion_scale,
                temporal_noise_alpha: 0.1,
                steps: total_steps,
                cfg_scale: f64::from(launch.cfg_scale),
                sampler: launch.sampler.clone(),
                scheduler: launch.scheduler.clone(),
                seed: launch.seed,
                cancel_flag: Some(Arc::clone(&cancel_flag)),
            };
            let local_vid_out =
            match zigma_core::inference::video_pipeline::run_safetensors_video_pipeline_with_events(
                &vid_params,
                |event| {
                    if cancel_flag.load(Ordering::SeqCst) {
                        return;
                    }
                    use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                    match event {
                        SdPipelineEvent::StageStarted { status, .. } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: compiled.motion_module_node_id,
                                step: 0,
                                total_steps,
                                ms_per_step: 0.0,
                                status,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                        SdPipelineEvent::StageCompleted { elapsed_ms, .. } => {
                            if let Some(nid) = compiled.motion_module_node_id {
                                record_node_timing(nid, elapsed_ms);
                            }
                        }
                        SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps: tot,
                            step_ms,
                            preview,
                        } => {
                            step_times.push(step_ms);
                            let preview_png = preview.and_then(|buf| {
                                let img =
                                    image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba)?;
                                let mut bytes = Vec::new();
                                let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                                image::ImageEncoder::write_image(
                                    encoder,
                                    img.as_raw(),
                                    img.width(),
                                    img.height(),
                                    image::ExtendedColorType::Rgba8,
                                )
                                .ok()?;
                                Some(bytes)
                            });
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step,
                                total_steps: tot,
                                ms_per_step: step_ms,
                                status: format!(
                                    "Neural Video Diffusion ({}f) — step {}/{} ({:.1} ms/step)",
                                    vid_params.num_frames, step, tot, step_ms
                                ),
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png,
                            });
                        }
                        SdPipelineEvent::RemoteFallback { reason, .. } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step: step_times.len(),
                                total_steps,
                                ms_per_step: 0.0,
                                status: reason,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                    }
                },
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(format!(
                        "Neural Video Diffusion pipeline error: {err}"
                    )));
                    return false;
                }
            };
            local_vid_out
        };
        let first = match vid_out.frames.first() {
            Some(f) => match image::RgbaImage::from_raw(f.width, f.height, f.rgba.clone()) {
                Some(img) => img,
                None => {
                    let _ = tx.send(UiEvent::Error(
                        "Failed to construct RGBA buffer from neural video frame 0".into(),
                    ));
                    return false;
                }
            },
            None => {
                let _ = tx.send(UiEvent::Error(
                    "Neural video pipeline produced zero frames".into(),
                ));
                return false;
            }
        };
        let ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum::<f64>()
        };
        neural_video_frames_png = Some(vid_out.frames_png);
        neural_video_rgba_frames = Some(vid_out.frames);
        (first, ms, vid_out.device_label)
    } else if compiled.i2v_anchor_mode {
        let Some(ref anchor_path) = launch.i2v_source_image_path else {
            let _ = tx.send(UiEvent::Error(
                "LoadI2vImage node is active but no anchor image path was supplied".into(),
            ));
            return false;
        };
        let t_anchor = Instant::now();
        let anchor_rgba = match image::open(anchor_path) {
            Ok(img) => img.to_rgba8(),
            Err(err) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "Failed to open I2V source image {}: {err}",
                    anchor_path.display()
                )));
                return false;
            }
        };
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        record_node_timing(compiled.latent_node_id, anchor_ms);
        let _ = tx.send(UiEvent::ImageNodeProgress {
            node_id: Some(compiled.latent_node_id),
            step: total_steps,
            total_steps,
            ms_per_step: anchor_ms / total_steps as f64,
            status: format!(
                "Loaded 2D motion anchor ({}x{}) — skipping diffusion and applying {} bilinear camera frames...",
                anchor_rgba.width(),
                anchor_rgba.height(),
                launch.num_frames.clamp(4, 64)
            ),
            expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
            preview_png: None,
        });
        (anchor_rgba, anchor_ms.max(0.01), "2D-Anchor".to_string())
    } else {
        let mut model_file = PathBuf::from(launch.model_path.trim());
        if zigma_core::inference::model_loader::is_llm_safetensors(&model_file) {
            let mut sd_fallbacks = Vec::new();
            if let Some(explicit) = std::env::var_os("ZIGMA_DEFAULT_SD_MODEL") {
                if !explicit.is_empty() {
                    sd_fallbacks.push(PathBuf::from(explicit));
                }
            }
            sd_fallbacks.push(PathBuf::from(
                "models/CyberRealistic_FINAL_FP16.safetensors",
            ));
            if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
                if !ws.is_empty() {
                    sd_fallbacks.push(
                        PathBuf::from(ws).join("models/CyberRealistic_FINAL_FP16.safetensors"),
                    );
                }
            }
            for env_var in ["HOME", "USERPROFILE"] {
                if let Some(home) = std::env::var_os(env_var) {
                    if !home.is_empty() {
                        sd_fallbacks.push(
                            PathBuf::from(home)
                                .join("Zigma/models/CyberRealistic_FINAL_FP16.safetensors"),
                        );
                    }
                }
            }
            for sd_fallback in sd_fallbacks {
                if sd_fallback.is_file() {
                    model_file = sd_fallback;
                    break;
                }
            }
        }
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "Model checkpoint not found: {}. Use Browse… to pick a .safetensors or .gguf checkpoint.",
                model_file.display()
            )));
            return false;
        }

        let is_gguf_model = model_file
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));

        let sd_params = zigma_core::inference::sd_pipeline::SdGenerationParams {
            model_path: model_file,
            lora_path: compiled
                .lora_node_id
                .and(launch.lora_path.as_ref())
                .map(PathBuf::from),
            lora_scale: launch.lora_scale,
            extra_loras: if compiled.lora_node_id.is_some() {
                launch.extra_loras.clone()
            } else {
                Vec::new()
            },
            init_image: launch.init_image_path.clone(),
            inpaint_mask: launch.inpaint_mask.clone(),
            control_image: launch.control_image_path.clone(),
            control_mode: launch.control_mode.clone(),
            control_strength: launch.control_strength,
            denoise: launch.denoise,
            prompt: final_prompt.clone(),
            negative_prompt: launch.negative_prompt.clone(),
            width: launch.width as usize,
            height: launch.height as usize,
            steps: total_steps,
            cfg_scale: f64::from(launch.cfg_scale),
            sampler: launch.sampler.clone(),
            scheduler: launch.scheduler.clone(),
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            worker_endpoint: launch.worker_endpoint.clone(),
            require_remote_worker: explicit_remote,
        };

        let stage_to_node =
            |stage: zigma_core::inference::sd_pipeline::SdPipelineStage| -> Option<usize> {
                use zigma_core::inference::sd_pipeline::SdPipelineStage;
                match stage {
                    SdPipelineStage::CheckpointLoad | SdPipelineStage::UnetLoad => {
                        compiled.checkpoint_node_id
                    }
                    SdPipelineStage::LoraApply => compiled.lora_node_id,
                    SdPipelineStage::ClipPositive => compiled.clip_pos_node_id,
                    SdPipelineStage::ClipNegative => compiled.clip_neg_node_id,
                    SdPipelineStage::LatentInit => Some(compiled.latent_node_id),
                    SdPipelineStage::Denoise => Some(compiled.sampler_node_id),
                    SdPipelineStage::VaeDecode => Some(compiled.vae_node_id),
                }
            };

        let mut step_times = Vec::new();
        let mut active_device_banner = launch.backend.clone();
        let mut dispatch_event = |event: zigma_core::inference::sd_pipeline::SdPipelineEvent| {
            if cancel_flag.load(Ordering::SeqCst) {
                return;
            }
            use zigma_core::inference::sd_pipeline::SdPipelineEvent;
            match event {
                SdPipelineEvent::StageStarted { stage, status } => {
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: stage_to_node(stage),
                        step: 0,
                        total_steps,
                        ms_per_step: 0.0,
                        status,
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png: None,
                    });
                }
                SdPipelineEvent::StageCompleted { stage, elapsed_ms } => {
                    if let Some(nid) = stage_to_node(stage) {
                        record_node_timing(nid, elapsed_ms);
                    }
                }
                SdPipelineEvent::DenoiseStep {
                    step,
                    total_steps: tot,
                    step_ms,
                    preview,
                } => {
                    step_times.push(step_ms);
                    let preview_png = preview.and_then(|buf| {
                        let preview_w = (launch.width / 4).clamp(128, 320);
                        let preview_h = (launch.height / 4).clamp(128, 320);
                        let img = image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba)?;
                        let resized = image::imageops::resize(
                            &img,
                            preview_w,
                            preview_h,
                            image::imageops::FilterType::Triangle,
                        );
                        let mut bytes = Vec::new();
                        let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                        image::ImageEncoder::write_image(
                            encoder,
                            resized.as_raw(),
                            preview_w,
                            preview_h,
                            image::ExtendedColorType::Rgba8,
                        )
                        .ok()?;
                        Some(bytes)
                    });
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: Some(compiled.sampler_node_id),
                        step,
                        total_steps: tot,
                        ms_per_step: step_ms,
                        status: format!(
                            "KSampler ({} / {}) on {} — step {}/{} ({:.1} ms/step)",
                            launch.sampler,
                            launch.scheduler,
                            active_device_banner,
                            step,
                            tot,
                            step_ms
                        ),
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png,
                    });
                }
                SdPipelineEvent::RemoteFallback {
                    reason,
                    device_label,
                } => {
                    active_device_banner = device_label;
                    let _ = tx.send(UiEvent::ImageNodeProgress {
                        node_id: Some(compiled.sampler_node_id),
                        step: step_times.len(),
                        total_steps,
                        ms_per_step: 0.0,
                        status: format!("Worker fallback -> {active_device_banner}: {reason}"),
                        expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                        preview_png: None,
                    });
                }
            }
        };

        let pipeline_result = if is_gguf_model {
            if let Some(endpoint) = launch.worker_endpoint.as_deref() {
                run_remote_dit_image(
                    &launch,
                    &sd_params.model_path,
                    &sd_params.prompt,
                    endpoint,
                    &tx,
                    &cancel_flag,
                    total_steps,
                )
            } else {
                let dit_params = zigma_core::inference::dit_gguf_pipeline::DitGgufParams {
                    model_path: sd_params.model_path.clone(),
                    text_encoder_path: launch.ltx_t5_path.clone(),
                    vae_path: launch.ltx_vae_path.clone(),
                    prompt: sd_params.prompt.clone(),
                    negative_prompt: sd_params.negative_prompt.clone(),
                    width: sd_params.width,
                    height: sd_params.height,
                    steps: sd_params.steps,
                    cfg_scale: sd_params.cfg_scale,
                    seed: sd_params.seed,
                    cancel_flag: sd_params.cancel_flag.clone(),
                };
                zigma_core::inference::dit_gguf_pipeline::run_dit_gguf_pipeline(
                    &dit_params,
                    &mut dispatch_event,
                )
            }
        } else {
            zigma_core::inference::sd_pipeline::run_safetensors_sd_pipeline_with_events(
                &sd_params,
                &mut dispatch_event,
            )
        };

        let sd_out = match pipeline_result {
            Ok(out) => out,
            Err(err) => {
                if !cancel_flag.load(Ordering::SeqCst) {
                    let _ = tx.send(UiEvent::Error(format!(
                        "Image generation pipeline error: {err}"
                    )));
                }
                return false;
            }
        };

        if explicit_remote && !sd_out.fallback_events.is_empty() {
            let details = sd_out.fallback_events.join("; ");
            let _ = tx.send(UiEvent::Error(format!(
                "Remote image generation could not complete on the worker: {details}. Remote target was selected, so the local fallback result was discarded."
            )));
            return false;
        }

        let ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum::<f64>()
        };
        let Some(rgba) =
            image::RgbaImage::from_raw(sd_out.image.width, sd_out.image.height, sd_out.image.rgba)
        else {
            let _ = tx.send(UiEvent::Error(
                "Failed to construct RGBA buffer from SD output".into(),
            ));
            return false;
        };
        (rgba, ms, sd_out.device_label)
    };

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    let t_encode = Instant::now();
    let mut final_png = if let Some(cached_png) = cached_png_hit.as_ref() {
        cached_png.to_vec()
    } else {
        let mut png_buf = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png_buf);
        if let Err(err) = image::ImageEncoder::write_image(
            encoder,
            base_rgba.as_raw(),
            base_rgba.width(),
            base_rgba.height(),
            image::ExtendedColorType::Rgba8,
        ) {
            let _ = tx.send(UiEvent::Error(format!("Failed to encode final PNG: {err}")));
            return false;
        }
        if let Some(key) = vae_cache_key {
            cache_insert(
                key,
                CachedArtifact::DecodedImage {
                    width: base_rgba.width(),
                    height: base_rgba.height(),
                    rgba: Arc::from(base_rgba.as_raw().as_slice()),
                    png_bytes: Arc::from(png_buf.as_slice()),
                },
            );
            emit_cache_stats();
        }
        png_buf
    };

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    // Phase 4: Execute any active CustomWgsl GPU shader nodes downstream of VaeDecode.
    let mut base_rgba = base_rgba;
    if !compiled.custom_wgsl_nodes.is_empty() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("Failed creating WGSL runtime: {e}"));
        match rt {
            Ok(runtime) => {
                let engine_res = runtime.block_on(zigma_core::compute::WgpuEngine::new());
                match engine_res {
                    Ok(engine) => {
                        let w = base_rgba.width();
                        let h = base_rgba.height();
                        let resized_mask: Option<Vec<u8>> =
                            launch.inpaint_mask.as_ref().and_then(|(mw, mh, raw)| {
                                let mask_img = image::GrayImage::from_raw(*mw, *mh, raw.clone())?;
                                let scaled = image::imageops::resize(
                                    &mask_img,
                                    w,
                                    h,
                                    image::imageops::FilterType::Triangle,
                                );
                                Some(scaled.into_raw())
                            });
                        for wgsl_node in &compiled.custom_wgsl_nodes {
                            let t_shader = Instant::now();
                            emit_lifecycle(wgsl_node.node_id, NodeLifecycleState::Running, None);
                            let compiled_shader =
                                match zigma_core::compute::cubecl::wgsl::validate_raw_wgsl(
                                    &wgsl_node.source,
                                ) {
                                    Ok(c) => c,
                                    Err(diag) => {
                                        emit_lifecycle(
                                            wgsl_node.node_id,
                                            NodeLifecycleState::Error,
                                            None,
                                        );
                                        let _ = tx.send(UiEvent::Error(format!(
                                            "CustomWgsl '{}' compile error ({diag})",
                                            wgsl_node.title
                                        )));
                                        return false;
                                    }
                                };
                            let uniforms = zigma_core::compute::cubecl::wgsl::StudioUniforms {
                                width: w,
                                height: h,
                                channels: 4,
                                seed: wgsl_node.seed,
                                u: wgsl_node.uniforms,
                            };
                            match runtime.block_on(
                                zigma_core::compute::cubecl::wgsl::execute_studio_wgsl_rgba(
                                    &engine,
                                    &compiled_shader,
                                    base_rgba.as_raw(),
                                    resized_mask.as_deref(),
                                    w,
                                    h,
                                    uniforms,
                                ),
                            ) {
                                Ok(out_rgba) => {
                                    if let Some(next_img) =
                                        image::RgbaImage::from_raw(w, h, out_rgba)
                                    {
                                        base_rgba = next_img;
                                    }
                                    let shader_ms = t_shader.elapsed().as_secs_f64() * 1000.0;
                                    record_node_timing(wgsl_node.node_id, shader_ms);
                                    emit_lifecycle(
                                        wgsl_node.node_id,
                                        NodeLifecycleState::Idle,
                                        Some(shader_ms),
                                    );
                                }
                                Err(err) => {
                                    emit_lifecycle(
                                        wgsl_node.node_id,
                                        NodeLifecycleState::Error,
                                        None,
                                    );
                                    let _ = tx.send(UiEvent::Error(format!(
                                        "CustomWgsl '{}' GPU execution failed: {err}",
                                        wgsl_node.title
                                    )));
                                    return false;
                                }
                            }
                        }
                        // Re-encode final_png after GPU shader post-processing.
                        final_png.clear();
                        let encoder = image::codecs::png::PngEncoder::new(&mut final_png);
                        if let Err(err) = image::ImageEncoder::write_image(
                            encoder,
                            base_rgba.as_raw(),
                            base_rgba.width(),
                            base_rgba.height(),
                            image::ExtendedColorType::Rgba8,
                        ) {
                            let _ = tx.send(UiEvent::Error(format!(
                                "Failed to encode WGSL-processed PNG: {err}"
                            )));
                            return false;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(UiEvent::Error(format!(
                            "CustomWgsl requires a WGPU adapter: {err}"
                        )));
                        return false;
                    }
                }
            }
            Err(err) => {
                let _ = tx.send(UiEvent::Error(err));
                return false;
            }
        }
    }

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    // Phase 5: Execute StageToLoraDataset sink if wired into the post-decode chain.
    if let Some(ref sink_cfg) = compiled.stage_lora_sink {
        let t_stage = Instant::now();
        emit_lifecycle(sink_cfg.node_id, NodeLifecycleState::Running, None);
        let caption = if sink_cfg.caption_prefix.trim().is_empty() {
            final_prompt.clone()
        } else {
            format!("{}, {}", sink_cfg.caption_prefix.trim(), final_prompt)
        };
        let safe_dir = match resolve_safe_lora_dataset_dir(&sink_cfg.dataset_dir) {
            Ok(dir) => dir,
            Err(err) => {
                emit_lifecycle(sink_cfg.node_id, NodeLifecycleState::Error, None);
                let _ = tx.send(UiEvent::Error(format!("StageToLoraDataset blocked: {err}")));
                return false;
            }
        };
        match stage_image_to_lora_dataset(&base_rgba, &safe_dir, &caption) {
            Ok((staged_img, _)) => {
                let stage_ms = t_stage.elapsed().as_secs_f64() * 1000.0;
                record_node_timing(sink_cfg.node_id, stage_ms);
                emit_lifecycle(sink_cfg.node_id, NodeLifecycleState::Idle, Some(stage_ms));
                let _ = tx.send(UiEvent::ImageNodeProgress {
                    node_id: Some(sink_cfg.node_id),
                    step: total_steps,
                    total_steps,
                    ms_per_step: 0.0,
                    status: format!("Staged render to LoRA dataset -> {}", staged_img.display()),
                    expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                    preview_png: None,
                });
            }
            Err(err) => {
                emit_lifecycle(sink_cfg.node_id, NodeLifecycleState::Error, None);
                let _ = tx.send(UiEvent::Error(format!("StageToLoraDataset failed: {err}")));
                return false;
            }
        }
    }

    let is_video = compiled.export_2d_camera_motion || compiled.motion_module_node_id.is_some();
    let out_dir = PathBuf::from(".zigma/outputs");
    if compiled.save_to_disk {
        if let Err(err) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to create output directory {}: {err}",
                out_dir.display()
            )));
            return false;
        }
    }
    let prefix = if is_video { "vid" } else { "img" };
    let job_id = format!(
        "{prefix}_{}_{}",
        zigma_core::db::now_ms(),
        launch.seed % 10000
    );
    let (out_path_display, video_frames_png) = if let (Some(frames_png), Some(rgba_frames)) =
        (neural_video_frames_png, neural_video_rgba_frames)
    {
        let gif_path = out_dir.join(format!("{job_id}.gif"));
        let mp4_path = out_dir.join(format!("{job_id}.mp4"));
        if compiled.save_to_disk {
            let _ = zigma_core::inference::video_pipeline::export_video_frames_to_disk(
                &rgba_frames,
                launch.fps.clamp(1, 30),
                &gif_path,
                Some(&mp4_path),
            );
        }
        if let Some(first_frame) = frames_png.first() {
            final_png = first_frame.clone();
        }
        let path_str = if compiled.save_to_disk {
            gif_path.display().to_string()
        } else {
            "(preview only — save node bypassed)".into()
        };
        (path_str, frames_png)
    } else if is_video {
        let gif_path = out_dir.join(format!("{job_id}.gif"));
        let frames = build_temporal_video_frames_and_gif(
            &base_rgba,
            launch.num_frames,
            launch.fps,
            launch.motion_scale,
            launch.i2v_noise_aug,
            &launch.camera_motion,
            launch.seed,
            compiled.save_to_disk.then_some(gif_path.as_path()),
            Some(&cancel_flag),
        );
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = std::fs::remove_file(&gif_path);
            return false;
        }
        if compiled.save_to_disk {
            let mp4_path = out_dir.join(format!("{job_id}.mp4"));
            let _ = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    &gif_path.to_string_lossy(),
                    "-movflags",
                    "faststart",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    &mp4_path.to_string_lossy(),
                ])
                .output();
        }
        if let Some(first_frame) = frames.first() {
            final_png = first_frame.clone();
        }
        let path_str = if compiled.save_to_disk {
            gif_path.display().to_string()
        } else {
            "(preview only — save node bypassed)".into()
        };
        (path_str, frames)
    } else if compiled.save_to_disk {
        let png_path = out_dir.join(format!("{job_id}.png"));
        if let Err(err) = std::fs::write(&png_path, &final_png) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to save PNG {}: {err}",
                png_path.display()
            )));
            return false;
        }
        (png_path.display().to_string(), Vec::new())
    } else {
        ("(preview only — save node bypassed)".into(), Vec::new())
    };
    record_node_timing(
        compiled.output_node_id,
        t_encode.elapsed().as_secs_f64() * 1000.0,
    );

    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = sampler_ms / total_steps as f64;

    let row = zigma_core::db::ImageGenerationRow {
        job_id,
        prompt: launch.prompt,
        expanded_prompt: if prompt_was_expanded {
            final_prompt
        } else {
            String::new()
        },
        negative_prompt: launch.negative_prompt,
        model_path: launch.model_path,
        lora_path: compiled.lora_node_id.and(launch.lora_path),
        lora_scale: f64::from(launch.lora_scale),
        width: base_rgba.width(),
        height: base_rgba.height(),
        steps: total_steps as u32,
        cfg_scale: f64::from(launch.cfg_scale),
        seed: launch.seed,
        sampler: format!("{}_{}", launch.sampler, launch.scheduler),
        backend: device_label,
        total_ms,
        ms_per_step,
        output_png_path: out_path_display,
        workflow_json: launch.workflow_json,
        created_at_ms: zigma_core::db::now_ms(),
    };

    if cancel_flag.load(Ordering::SeqCst) {
        return false;
    }

    if compiled.save_to_disk {
        if let Ok(db) = ZirconDb::open_default() {
            let _ = db.insert_image_generation(&row);
        }
    }

    let _ = tx.send(UiEvent::ImageWorkflowFinished {
        row: Box::new(row),
        png_bytes: final_png,
        video_frames_png,
        node_timings,
        batch_done,
    });
    true
}

/// Generates an N-frame coherent 2D camera pan/zoom sequence from a base image using bilinear
/// sampling and streams animated `.gif` frames directly to disk when `out_gif_path` is provided
/// (avoiding holding all uncompressed RGBA frames simultaneously in RAM).
#[allow(clippy::too_many_arguments)]
fn build_temporal_video_frames_and_gif(
    base_rgba: &image::RgbaImage,
    num_frames: u32,
    fps: u32,
    motion_scale: f32,
    i2v_noise_aug: f32,
    camera_motion: &str,
    seed: u64,
    out_gif_path: Option<&std::path::Path>,
    cancel_flag: Option<&AtomicBool>,
) -> Vec<Vec<u8>> {
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::codecs::png::PngEncoder;
    use image::{Delay, Frame, ImageEncoder};

    let (w, h) = base_rgba.dimensions();
    let total_f = num_frames.clamp(4, 64);
    let mut frames_png = Vec::with_capacity(total_f as usize);
    let delay_ms = (1000 / fps.max(1)).max(20);
    let mut gif_enc = out_gif_path.and_then(|gif_path| {
        let file = std::fs::File::create(gif_path).ok()?;
        let mut enc = GifEncoder::new_with_speed(file, 10);
        let _ = enc.set_repeat(Repeat::Infinite);
        Some(enc)
    });

    for f_idx in 0..total_f {
        if cancel_flag.is_some_and(|f| f.load(Ordering::SeqCst)) {
            break;
        }
        let t = f_idx as f32 / (total_f.max(1) as f32);
        let phase = t * std::f32::consts::TAU;
        let mut frame_img = image::RgbaImage::new(w, h);

        let (zoom, pan_x, pan_y) = match camera_motion {
            "zoom_in" => (1.0 + 0.14 * t * motion_scale, 0.0, -0.02 * t * motion_scale),
            "pan_left" => (1.06, -0.08 * (t - 0.5) * motion_scale, 0.0),
            "pan_right" => (1.06, 0.08 * (t - 0.5) * motion_scale, 0.0),
            "orbit" => (
                1.08,
                0.045 * phase.sin() * motion_scale,
                0.025 * phase.cos() * motion_scale,
            ),
            _ => (1.0 + 0.04 * (phase * 0.5).sin() * motion_scale, 0.0, 0.0),
        };

        for y in 0..h {
            let yn = (y as f32 / h.max(1) as f32) - 0.5;
            for x in 0..w {
                let xn = (x as f32 / w.max(1) as f32) - 0.5;

                let ripple_x = if yn > 0.05 {
                    (yn * 28.0 + phase).sin() * 0.0045 * motion_scale
                } else {
                    (yn * 10.0 + phase).cos() * 0.0015 * motion_scale
                };
                let ripple_y = if yn > 0.05 {
                    (xn * 24.0 - phase).cos() * 0.0035 * motion_scale
                } else {
                    0.0
                };

                let src_xf = ((xn / zoom) + pan_x + ripple_x + 0.5) * (w.saturating_sub(1) as f32);
                let src_yf = ((yn / zoom) + pan_y + ripple_y + 0.5) * (h.saturating_sub(1) as f32);

                let px =
                    bilinear_sample_rgba(base_rgba, src_xf, src_yf, phase, i2v_noise_aug, seed);
                frame_img.put_pixel(x, y, px);
            }
        }

        let mut png_buf = Vec::new();
        let encoder = PngEncoder::new(&mut png_buf);
        let _ = encoder.write_image(frame_img.as_raw(), w, h, image::ExtendedColorType::Rgba8);
        frames_png.push(png_buf);

        if let Some(ref mut enc) = gif_enc {
            let delay = Delay::from_numer_denom_ms(delay_ms, 1);
            let _ = enc.encode_frame(Frame::from_parts(frame_img, 0, 0, delay));
        }
    }

    frames_png
}

fn bilinear_sample_rgba(
    img: &image::RgbaImage,
    x: f32,
    y: f32,
    phase: f32,
    i2v_noise_aug: f32,
    _seed: u64,
) -> image::Rgba<u8> {
    let (w, h) = img.dimensions();
    let x_clamped = x.clamp(0.0, (w.saturating_sub(1)) as f32);
    let y_clamped = y.clamp(0.0, (h.saturating_sub(1)) as f32);

    let x0 = x_clamped.floor() as u32;
    let y0 = y_clamped.floor() as u32;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));

    let fx = x_clamped - x0 as f32;
    let fy = y_clamped - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let shimmer_amp = (0.015 + 0.05 * i2v_noise_aug).clamp(0.005, 0.08);
    let shimmer = 1.0 + shimmer_amp * (phase + (x_clamped + y_clamped) * 0.03).sin();
    let mut out = [0u8; 4];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        let val = (top * (1.0 - fy) + bot * fy) * shimmer;
        out[c] = val.clamp(0.0, 255.0) as u8;
    }
    out[3] = 255;
    image::Rgba(out)
}

#[cfg(test)]
mod tests {
    use super::{
        apply_device_overrides_to_launch, apply_param_override_to_launch,
        validate_motion_module_path,
    };
    use crate::bridge::ImageWorkflowLaunch;
    use crate::image_graph::{compile_image_graph, ResolvedParamOverride};
    use crate::state::{default_comfy_graph_edges, default_comfy_graph_nodes};
    use std::path::PathBuf;

    #[test]
    fn empty_or_none_motion_module_path_allows_zero_init_local_fallback() {
        assert_eq!(validate_motion_module_path(None), Ok(None));
        assert_eq!(validate_motion_module_path(Some(&PathBuf::new())), Ok(None));
    }

    #[test]
    fn missing_non_empty_motion_module_path_returns_validation_error() {
        let missing = PathBuf::from("/nonexistent/zigma_missing_motion_module_test.safetensors");
        let err = validate_motion_module_path(Some(&missing))
            .expect_err("non-existent motion module path must be rejected instead of stripped");
        assert!(
            err.contains("Motion module checkpoint not found"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn existing_motion_module_file_is_preserved() {
        let path =
            std::env::temp_dir().join(format!("zigma_mm_test_{}.safetensors", std::process::id()));
        std::fs::write(&path, b"stub").expect("write temp motion module test file");
        let res = validate_motion_module_path(Some(&path));
        let _ = std::fs::remove_file(&path);
        assert_eq!(res, Ok(Some(path)));
    }

    #[test]
    fn scalar_and_device_overrides_apply_to_workflow_launch() {
        let mut nodes = default_comfy_graph_nodes();
        nodes[6].target_device = "peer:http://10.77.0.2:50051".into();
        let compiled =
            compile_image_graph(&nodes, &default_comfy_graph_edges(), &[]).expect("compile");

        let mut launch = ImageWorkflowLaunch {
            workflow_mode: "t2i".into(),
            prompt: "base".into(),
            negative_prompt: "bad".into(),
            model_path: "models/test.safetensors".into(),
            ltx_t5_path: None,
            ltx_vae_path: None,
            ltx_stg_scale: 1.0,
            motion_module_path: None,
            i2v_source_image_path: None,
            lora_path: None,
            lora_scale: 0.85,
            extra_loras: Vec::new(),
            init_image_path: None,
            inpaint_mask: None,
            control_image_path: None,
            control_mode: "canny".into(),
            control_strength: 0.65,
            denoise: 1.0,
            temperature: 0.7,
            use_llm_expander: false,
            llm_checkpoint: None,
            width: 512,
            height: 512,
            steps: 20,
            cfg_scale: 7.0,
            sampler: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            seed: 42,
            num_frames: 16,
            fps: 12,
            motion_scale: 1.0,
            camera_motion: "zoom_in".into(),
            i2v_noise_aug: 0.18,
            backend: "split-auto-fit".into(),
            worker_endpoint: None,
            workflow_json: "{}".into(),
            batch_count: 1,
            compiled,
            node_digests: std::collections::HashMap::new(),
            is_draft: false,
        };

        let ov = ResolvedParamOverride {
            steps: Some(30),
            cfg_scale: Some(8.5),
            width: Some(768),
            height: Some(1024),
            lora_scale: Some(0.65),
            ..Default::default()
        };
        apply_param_override_to_launch(&mut launch, &ov);
        apply_device_overrides_to_launch(&mut launch);

        assert_eq!(launch.steps, 30);
        assert!((launch.cfg_scale - 8.5).abs() < 1e-6);
        assert_eq!(launch.width, 768);
        assert_eq!(launch.height, 1024);
        assert!((launch.lora_scale - 0.65).abs() < 1e-6);
        assert_eq!(launch.backend, "remote");
        assert_eq!(
            launch.worker_endpoint.as_deref(),
            Some("http://10.77.0.2:50051")
        );

        // Explicit Local device selection must not be hijacked by stale per-node `peer:` overrides.
        let mut local_launch = launch.clone();
        local_launch.backend = "local-m4".into();
        local_launch.worker_endpoint = Some("http://10.77.0.2:50051".into());
        apply_device_overrides_to_launch(&mut local_launch);
        assert_eq!(local_launch.backend, "local-m4");
        assert!(local_launch.worker_endpoint.is_none());

        // Draft mode reduces steps, halves resolution aligned to 8, disables disk save, and picks fast sampler.
        let draft = super::build_draft_launch(&launch);
        assert!(draft.is_draft);
        assert!(!draft.compiled.save_to_disk);
        assert_eq!(draft.steps, 8);
        assert_eq!(draft.width, 384);
        assert_eq!(draft.height, 512);
        assert_eq!(draft.sampler, "euler");
    }

    #[test]
    fn workflow_artifact_lru_cache_reuses_upstream_and_enforces_memory_bound() {
        use super::{CachedArtifact, WorkflowArtifactCache};

        let mut cache = WorkflowArtifactCache::new(1024);
        cache.insert(
            "ckpt:aaaa".into(),
            CachedArtifact::StageMarker {
                label: "checkpoint".into(),
            },
        );
        cache.insert(
            "clip:bbbb".into(),
            CachedArtifact::ExpandedPrompt("cinematic alpine lake".into()),
        );
        // Hit on upstream checkpoint & prompt without recomputing.
        assert!(cache.get("ckpt:aaaa").is_some());
        assert!(cache.get("clip:bbbb").is_some());
        assert!(cache.get("seed:cccc").is_none());
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().misses, 1);

        // Insert a large decoded image that forces LRU eviction within 1024-byte budget.
        cache.insert(
            "vae:dddd".into(),
            CachedArtifact::DecodedImage {
                width: 16,
                height: 16,
                rgba: std::sync::Arc::from(vec![255u8; 700]),
                png_bytes: std::sync::Arc::from(vec![0u8; 200]),
            },
        );
        assert!(cache.stats().used_bytes <= 1024);
        assert!(cache.get("vae:dddd").is_some());
    }

    #[test]
    fn stage_image_to_lora_dataset_rejects_parent_traversal_and_resolves_safe_dir() {
        let img = image::RgbaImage::from_pixel(64, 64, image::Rgba([80, 120, 200, 255]));
        let err = super::stage_image_to_lora_dataset(
            &img,
            std::path::Path::new("../../etc/escape"),
            "test",
        )
        .expect_err("parent traversal must be rejected");
        assert!(err.contains(".."));

        let escape = super::resolve_safe_lora_dataset_dir("/etc/zigma_escape_test")
            .expect_err("absolute path outside workspace must be rejected");
        assert!(escape.contains("outside workspace root"));
    }

    #[test]
    fn launch_item_digest_differs_across_batch_seeds_and_xy_overrides() {
        let nodes = default_comfy_graph_nodes();
        let compiled =
            compile_image_graph(&nodes, &default_comfy_graph_edges(), &[]).expect("compile");
        let base = ImageWorkflowLaunch {
            workflow_mode: "t2i".into(),
            prompt: "a fox".into(),
            negative_prompt: "blurry".into(),
            model_path: "models/test.safetensors".into(),
            ltx_t5_path: None,
            ltx_vae_path: None,
            ltx_stg_scale: 1.0,
            motion_module_path: None,
            i2v_source_image_path: None,
            lora_path: None,
            lora_scale: 0.85,
            extra_loras: Vec::new(),
            init_image_path: None,
            inpaint_mask: None,
            control_image_path: None,
            control_mode: "canny".into(),
            control_strength: 0.65,
            denoise: 1.0,
            temperature: 0.7,
            use_llm_expander: false,
            llm_checkpoint: None,
            width: 512,
            height: 512,
            steps: 20,
            cfg_scale: 7.0,
            sampler: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            seed: 42,
            num_frames: 16,
            fps: 12,
            motion_scale: 1.0,
            camera_motion: "zoom_in".into(),
            i2v_noise_aug: 0.18,
            backend: "local".into(),
            worker_endpoint: None,
            workflow_json: "{}".into(),
            batch_count: 2,
            compiled,
            node_digests: std::collections::HashMap::new(),
            is_draft: false,
        };
        let mut batch_1 = base.clone();
        batch_1.seed = 43;
        let mut sweep_cfg = base.clone();
        sweep_cfg.cfg_scale = 9.0;

        let d0 = super::compute_launch_item_digest(&base);
        let d1 = super::compute_launch_item_digest(&batch_1);
        let d2 = super::compute_launch_item_digest(&sweep_cfg);
        assert_ne!(d0, d1);
        assert_ne!(d0, d2);
        assert_ne!(d1, d2);
    }

    #[test]
    fn stage_image_to_lora_dataset_writes_validated_png_and_caption_sidecar() {
        let dir =
            std::env::temp_dir().join(format!("zigma_lora_stage_test_{}", std::process::id()));
        let img = image::RgbaImage::from_pixel(64, 64, image::Rgba([80, 120, 200, 255]));
        let (img_path, cap_path) =
            super::stage_image_to_lora_dataset(&img, &dir, "cyberpunk portrait, 35mm")
                .expect("stage lora sample");
        assert!(img_path.is_file());
        assert!(cap_path.is_file());
        let cap = std::fs::read_to_string(&cap_path).expect("read caption");
        assert!(cap.contains("cyberpunk portrait, 35mm"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
