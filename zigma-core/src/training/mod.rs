pub mod autodiff;
pub mod checkpoint;
pub mod dataset;
pub mod distributed;
pub mod generator;
pub mod kv_cache;
pub mod model;
pub mod run_registry;
pub mod tokenizer;
pub mod trainer;

pub use checkpoint::{CheckpointManager, TrainingCheckpoint};
pub use dataset::{
    file_identity, BinValidationStats, BinaryTokenStream, DatasetFormat, DatasetManager,
    DatasetMetadata, ExtractStats, FileTokenStream, ParagraphSplitStats, SplitStats,
    SyntheticTokenDataset, TokenStream, TokenizeStats,
};
pub use distributed::{
    pack_f32_to_bf16_bytes, unpack_bf16_bytes_to_f32, DistributedCoordinatorClient,
    DistributedError, DistributedStageWorker, DistributedTrainingServiceServer,
    DistributedTrainingSpec, DistributedTrainingWorkerService, NodeHardwareProfile,
    TrainingNodeRole,
};
pub use generator::{GenerationConfig, TextGenerator};
pub use kv_cache::{LayerKvCache, ModelKvCache};
pub use model::{CausalAttention, RmsNorm, SwiGluMlp, TransformerConfig, TransformerLm};
pub use run_registry::{
    discover_runs, is_pid_alive, unix_timestamp_ms, ActiveRunManifest, RunRegistryWriter,
    TelemetryRecord,
};
pub use tokenizer::{
    load_auto_tokenizer, BpeTokenizer, ByteTokenizer, CharTokenizer, HfTokenizer, Tokenizer,
};
pub use trainer::{TrainExitStatus, Trainer, TrainerConfig, TrainingTelemetry};
