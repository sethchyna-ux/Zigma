use crate::compute::split_mode::{LoraApplyMode, SplitMode};
use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Config {
    /// Path to the safetensors checkpoint
    pub model_path: String,
    /// Multi-GPU execution partitioning mode: 'layer' (sequential blocks) or 'row' (tensor-parallel matmuls)
    #[serde(default)]
    pub split_mode: SplitMode,
    /// Mode for applying LoRA adapter weights: 'immediately' or 'runtime'
    #[serde(default)]
    pub lora_apply_mode: Option<LoraApplyMode>,
    /// Proportions for tensor-split sharding across GPUs (e.g. [1.0, 1.0] or [3.0, 1.0])
    #[serde(default)]
    pub tensor_split: Option<Vec<f64>>,
    /// Primary GPU device index (default 0)
    #[serde(default)]
    pub main_gpu: usize,
    /// Enable automatic multi-tier parameter placement strategy (diffusion -> te -> vae)
    #[serde(default)]
    pub auto_fit: bool,
    /// Path to disk offload paging directory when parameters exceed VRAM and Host RAM capacity
    #[serde(default)]
    pub offload_dir: Option<PathBuf>,
    /// Optional list of known nodes (vector of node ids). Can be empty – nodes register dynamically.
    #[serde(default)]
    pub nodes: Vec<String>,
    /// Node‑specific overrides – same struct used by both central and node binaries.
    #[serde(default)]
    pub node: NodeOverrides,
}

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
pub struct NodeOverrides {
    /// Unique identifier for this node (empty means generate at runtime).
    #[serde(default)]
    pub node_id: String,
    /// GPU selector – "auto" enumerates all adapters.
    #[serde(default = "default_gpu_selector")]
    pub gpu_selector: String,
}

fn default_gpu_selector() -> String {
    "auto".into()
}

impl Config {
    /// Load a TOML config file. If `path` is `None`, look for `config.toml` in the current dir.
    pub fn load(path: Option<PathBuf>) -> anyhow::Result<Self> {
        let path = match path {
            Some(p) => p,
            None => PathBuf::from("config.toml"),
        };
        let content = fs::read_to_string(&path)?;
        let cfg: Config = toml::from_str(&content)?;
        Ok(cfg)
    }
}
