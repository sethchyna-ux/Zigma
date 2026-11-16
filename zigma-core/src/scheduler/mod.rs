use crate::config::Config;
use crate::inference::model_loader;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct Scheduler {
    pub config: Arc<Config>,
    // Map of node_id -> NodeInfo
    pub nodes: Arc<RwLock<std::collections::HashMap<String, NodeInfo>>>,
    // Loaded model weights (shared across jobs)
    pub model: Arc<std::collections::HashMap<String, candle::Tensor>>,
}

#[derive(Debug, Clone)]
pub struct NodeInfo {
    pub gpu_ids: Vec<String>,
    pub address: String,
}

impl Scheduler {
    pub async fn new(cfg: Config) -> anyhow::Result<Self> {
        // Load the safetensors checkpoint once at startup
        let model = model_loader::load_safetensors(&cfg.model_path)?;
        Ok(Self {
            config: Arc::new(cfg),
            nodes: Arc::new(RwLock::new(std::collections::HashMap::new())),
            model: Arc::new(model),
        })
    }

    /// Register a node that just connected.
    pub async fn register_node(&self, node_id: String, gpu_ids: Vec<String>) {
        let mut map = self.nodes.write().await;
        map.insert(
            node_id.clone(),
            NodeInfo {
                gpu_ids,
                address: String::new(),
            },
        );
        tracing::info!(%node_id, "Node registered");
    }

    /// Simple shutdown awaiter (Ctrl‑C).
    pub async fn wait_shutdown(&self) {
        tokio::signal::ctrl_c().await.ok();
        tracing::info!("Scheduler shutting down");
    }
}
