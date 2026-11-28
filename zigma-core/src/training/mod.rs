pub mod autodiff;
pub mod checkpoint;
pub mod corpus_bpe;
pub mod dataset;
pub mod distributed;
pub mod generator;
pub mod image_lora;
pub mod kv_cache;
pub mod model;
pub mod run_registry;
pub mod tokenizer;
pub mod trainer;
pub mod vision;

pub use autodiff::{DifferentiableModel, Weights};
pub use checkpoint::{
    BorrowedCheckpoint, CheckpointIntegrityReport, CheckpointManager, CheckpointMetadata,
    TrainingCheckpoint,
};
pub use corpus_bpe::{CorpusBpeTokenizer, TokenizeReport, MAX_BINARY_VOCAB};
pub use dataset::{
    file_identity, try_file_identity, BinValidationStats, BinaryDatasetMeta, BinaryTokenStream,
    DatasetError, DatasetFormat, DatasetManager, DatasetMetadata, ExtractStats, FileTokenStream,
    ParagraphSplitStats, SplitStats, SyntheticTokenDataset, TokenStream, TokenizeStats,
    TokenizedTextStream,
};
pub use distributed::{
    configured_grpc_max_message_bytes, pack_f32_le_bytes, pack_f32_to_bf16_bytes,
    unpack_bf16_bytes_to_f32, unpack_f32_le_bytes, DistributedCoordinatorClient, DistributedError,
    DistributedStageWorker, DistributedTrainingServiceServer, DistributedTrainingSpec,
    DistributedTrainingWorkerService, NodeHardwareProfile, TrainingNodeRole,
    DEFAULT_GRPC_MAX_MESSAGE_BYTES, MAX_GRPC_MESSAGE_BYTES,
};
pub use generator::{GenerationConfig, TextGenerator};
pub use image_lora::{
    collect_image_samples, load_preprocessed_image_tensor, train_sd15_image_lora,
    unet_key_to_kohya_base, ImageLoraConfig, ImageLoraEvent, ImageLoraSummary, ImageTrainingSample,
};
pub use kv_cache::{LayerKvCache, ModelKvCache};
pub use model::{
    CausalAttention, PagedTransformerExecutor, RmsNorm, SwiGluMlp, TransformerConfig, TransformerLm,
};
pub use run_registry::{
    discover_runs, is_pid_alive, unix_timestamp_ms, ActiveRunManifest, RunRegistryWriter,
    TelemetryRecord,
};
pub use tokenizer::{
    load_auto_tokenizer, resolve_converter_tokenizer, resolve_inference_tokenizer,
    resolve_training_tokenizer, BpeTokenizer, ByteTokenizer, CharTokenizer, HfTokenizer,
    InferenceTokenizerSpec, Tokenizer,
};
pub use trainer::{
    ConfigOverrideRecord, FailureKind, ResumeOverridePolicy, ResumeReport, TrainExitStatus,
    Trainer, TrainerConfig, TrainingTelemetry,
};
pub use vision::{
    generate_vision_caption, init_vision_weights, load_and_patchify_image, load_vision_checkpoint,
    patchify_rgb_bytes, save_vision_checkpoint, select_vision_device, vision_eval_loss,
    vision_train_step, VisionCaptionDataset, VisionCaptionRequest, VisionConfig,
    VisionEncoderModel, VisionSample, VlmTrainState, VlmTrainStepInput,
};
