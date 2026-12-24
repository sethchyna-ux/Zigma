pub mod audio;
pub mod autodiff;
pub mod byte_patch;
pub mod checkpoint;
pub mod corpus_bpe;
pub mod dataset;
pub mod denoise;
pub mod distributed;
pub mod generator;
pub mod growth;
pub mod health;
pub mod hygiene;
pub mod image_lora;
pub mod image_scratch;
pub mod kv_cache;
pub mod lineage;
pub mod lora_unet;
pub mod metal_lock;
pub mod midtraining;
pub mod model;
pub mod native_stage;
pub mod run_registry;
pub mod schedule;
pub mod sft;
pub mod soup;
pub mod tokenizer;
pub mod trainer;
pub mod video_dataset;
pub mod video_lora;
pub mod vision;

pub use audio::{
    AlmAccumulatedStepConfig, AlmMicroBatch, AlmTrainState, AudioCaptionDataset,
    AudioCheckpointState, AudioConfig, AudioEncoderModel, AudioGenerateRequest, AudioSample,
    PretrainedWhisperAudioTower, audio_eval_loss, audio_train_step_accumulated,
    build_alm_masked_targets, compute_slaney_mel_filters, generate_audio_response,
    init_audio_weights, load_audio_checkpoint_state, load_audio_mono_16khz,
    save_audio_checkpoint_state,
};
pub use autodiff::{
    DeviceResidentStage, DifferentiableModel, IGNORE_INDEX, Weights,
    should_enable_gradient_checkpointing,
};
pub use byte_patch::{
    BOS_ID, BoundaryProbabilityHook, BYTE_PATCH_IDENTITY, BYTE_PATCH_VOCAB_SIZE, ByteCodec,
    ByteCodecError, ByteModeConfig, BytePatchPipeline, CTRL_ID, EOS_ID, EntropyThresholdPatcher,
    FixedStridePatcher, InputCodec, LocalByteDecoder, LocalByteEncoder, MASK_ID, PAD_ID,
    PatchBoundaryPolicy, PatchStates, PatcherConfig, PatcherKind, ReferencePackDecoder,
    ReferencePackEncoder, SequenceLayout, patch_spans, segment_tokens,
};
pub use checkpoint::{
    BorrowedCheckpoint, CheckpointIntegrityReport, CheckpointManager, CheckpointMetadata,
    TrainingCheckpoint,
};
pub use corpus_bpe::{CorpusBpeTokenizer, MAX_BINARY_VOCAB, TokenizeReport};
pub use dataset::{
    BinValidationStats, BinaryDatasetMeta, BinaryTokenStream, DatasetError, DatasetFormat,
    DatasetImportManifest, DatasetImportResult, DatasetManager, DatasetMetadata, ExtractStats,
    FileTokenStream, ParagraphSplitStats, SplitStats, SyntheticTokenDataset, TokenStream,
    TokenizeStats, TokenizedTextStream, file_identity, try_file_identity,
};
pub use denoise::{
    ByteBatchPlan, DenoiseConfig, DenoiseError, DenoiseMode, DenoisedSequence, LatentPerturbation,
    PreparedSequence, SplitMix64, denoise_sequence, latent_perturbation,
};
pub use distributed::{
    ChunkedBlobAssembler, DEFAULT_GRPC_MAX_MESSAGE_BYTES, DistributedCoordinatorClient,
    DistributedError, DistributedStageWorker, DistributedTrainingServiceServer,
    DistributedTrainingSpec, DistributedTrainingWorkerService, DistributedVlmStepConfig,
    DistributedVlmStepOutcome, FP16_MAX_FINITE, IMAGE_LORA_STREAM_CHUNK_BYTES,
    INT8_WIRE_BLOCK_SIZE, MAX_GRPC_MESSAGE_BYTES, NodeHardwareProfile, TrainingNodeRole,
    WorkerHardwareCapability, boundary_dtype_label, configured_grpc_max_message_bytes,
    detect_local_worker_capability, distributed_vision_eval_loss,
    distributed_vision_train_step_accumulated, distributed_vision_train_step_resident,
    logical_worker_asset_reference, negotiate_wire_dtype, pack_f32_le_bytes,
    pack_f32_to_bf16_bytes, pack_f32_to_fp16_bytes, pack_f32_to_int8_block_bytes,
    parse_boundary_dtype, unpack_bf16_bytes_to_f32, unpack_f32_le_bytes, unpack_fp16_bytes_to_f32,
    unpack_int8_block_bytes_to_f32, validate_remote_sdxl_policy,
};
pub use generator::{GenerationConfig, TextGenerator};
pub use growth::{
    DepthMode, GrowOptions, GrowthError, deepen_weights, expected_tensor_lengths, grow_checkpoint,
    grow_weights, merged_checkpoint_weights, resolve_target_config, validate_growth_targets,
    validate_weight_map, widen_weights,
};
pub use image_lora::{
    ImageLoraConfig, ImageLoraEvent, ImageLoraSummary, ImageTrainingSample, LoraAdamW,
    collect_image_samples, compute_aspect_bucket, detect_safetensors_is_sdxl,
    load_preprocessed_image_tensor, min_snr_weight, scheduled_lr, train_sd15_image_lora,
    train_sd15_image_lora as train_image_lora, unet_key_to_kohya_base,
};
pub use kv_cache::{LayerKvCache, ModelKvCache};
pub use health::{
    DEFAULT_FLIGHT_RECORDER_CAPACITY, FlightEvent, GradNormTracker, HealthConfig,
    MAX_FLIGHT_RECORDER_CAPACITY,
};
pub use hygiene::{HygieneReport, audit_text_documents, audit_text_files, audit_token_documents};
pub use lineage::{ArtifactKind, ArtifactLineage, BuildLineage, SoupSource};
pub use lora_unet::{LoraHandle, LoraLinear, LoraUNet2DConditionModel};
pub use midtraining::{
    DEFAULT_REPLAY_SEED, MidTrainingConfig, MidTrainingError, PRIMARY_SOURCE_ID, ReplayCoverage,
    ReplayGuardedStream, REPLAY_SOURCE_ID, SourceDescriptor, SourceExposure, SourceRole,
    TrainingAccounting, mixture_hash as training_mixture_hash,
};
pub use model::{
    CausalAttention, PagedTransformerExecutor, RmsNorm, SwiGluMlp, TransformerConfig, TransformerLm,
};
pub use native_stage::{
    NativeResidentStage, NativeStage1Ticket, compiled_native_backend_name, is_native_gpu_compiled,
};
pub use run_registry::{
    ActiveRunManifest, RunRegistryWriter, TelemetryRecord, discover_runs, is_pid_alive,
    unix_timestamp_ms,
};
pub use schedule::{DecayShape, LrSchedule, ScheduleConfig, SchedulePhase};
pub use soup::{
    SoupError, average_checkpoints, normalize_soup_weights, save_model_soup,
};
pub use tokenizer::{
    BpeTokenizer, ByteTokenizer, CharTokenizer, HfModelKind, HfTokenizer, InferenceTokenizerSpec,
    ModularTokenizer, Tokenizer, TokenizerConfig, TokenizerKind, TokenizerRegistry,
    load_auto_tokenizer, resolve_converter_tokenizer, resolve_inference_tokenizer,
    resolve_training_tokenizer,
};
pub use trainer::{
    ConfigOverrideRecord, FailureKind, LossTracker, ResumeOverridePolicy, ResumeReport,
    TrainExitStatus, Trainer, TrainerConfig, TrainingTelemetry,
};
pub use video_dataset::{
    PreprocessedVideoClip, VideoClipSource, VideoTrainingSample, collect_video_samples,
    compute_video_dataset_sha256, load_and_preprocess_video_clip, select_temporal_frame_indices,
};
pub use video_lora::{
    LoraSpatiotemporalUNet, LoraTemporalModule, VideoLoraConfig, VideoLoraEvent, VideoLoraSummary,
    VideoTrainTarget, train_video_lora,
};
pub use vision::{
    DeviceResidentVisionEncoder, PretrainedClipVisionTower, VisionCaptionDataset,
    VisionCaptionRequest, VisionCheckpointState, VisionConfig, VisionEncoderModel, VisionSample,
    VlmAccumulatedStepConfig, VlmMicroBatch, VlmTrainState, VlmTrainStepInput,
    build_vlm_masked_targets, generate_vision_caption, init_vision_weights,
    load_and_patchify_image, load_vision_checkpoint, load_vision_checkpoint_state,
    patchify_rgb_bytes, save_vision_checkpoint, save_vision_checkpoint_state, select_vision_device,
    vision_eval_loss, vision_eval_loss_masked, vision_train_step, vision_train_step_accumulated,
};

/// Stages a temporary file inside `target`'s parent directory, flushes + `sync_all`s it,
/// replaces `target`, and cleans up on error (exFAT-safe on macOS).
pub(crate) fn commit_temp_file_atomic(
    tmp_path: &std::path::Path,
    target: &std::path::Path,
) -> Result<(), String> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(tmp_path)
            .map_err(|e| format!("Failed to open staged file {}: {e}", tmp_path.display()))?;
        if let Err(e) = file.sync_all() {
            let _ = std::fs::remove_file(tmp_path);
            return Err(format!(
                "Failed to sync staged file {}: {e}",
                tmp_path.display()
            ));
        }
    }
    if let Err(e) = std::fs::rename(tmp_path, target) {
        let _ = std::fs::remove_file(tmp_path);
        return Err(format!(
            "Failed to atomically rename {} -> {}: {e}",
            tmp_path.display(),
            target.display()
        ));
    }
    // Directory fsync can return EINVAL on macOS exFAT volumes; treat as best-effort.
    if let Ok(dir_handle) = std::fs::File::open(parent) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

/// Writes `bytes` to `target` using a same-directory temp file, `sync_all`, and atomic rename.
pub fn write_file_atomic(target: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", uuid::Uuid::new_v4()));
    {
        let mut file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("Failed to create temp file {}: {e}", tmp_path.display()))?;
        if let Err(e) = file.write_all(bytes) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to write temp file {}: {e}",
                tmp_path.display()
            ));
        }
        if let Err(e) = file.flush().and_then(|()| file.sync_all()) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to sync temp file {}: {e}",
                tmp_path.display()
            ));
        }
    }
    commit_temp_file_atomic(&tmp_path, target)
}
