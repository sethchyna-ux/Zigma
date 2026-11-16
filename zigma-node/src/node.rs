use anyhow::Result;
use std::sync::Arc;
use uuid::Uuid;
use zigma_core::config::Config;
use zigma_core::rpc::client::GrpcClient;

#[derive(Clone)]
pub struct NodeScheduler {
    #[allow(dead_code)]
    pub config: Arc<Config>,
    pub node_id: String,
    pub gpu_ids: Vec<String>,
    pub client: GrpcClient,
    #[allow(dead_code)]
    pub model: Arc<std::collections::HashMap<String, zigma_core::candle::Tensor>>,
}

impl NodeScheduler {
    pub async fn new(config: Config, scheduler_addr: String) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
        let gpu_ids: Vec<String> = adapters.into_iter().map(|a| a.get_info().name).collect();

        let node_id = if config.node.node_id.is_empty() {
            Uuid::new_v4().to_string()
        } else {
            config.node.node_id.clone()
        };

        let client = GrpcClient::connect(scheduler_addr).await?;
        let model = zigma_core::inference::model_loader::load_safetensors(&config.model_path)?;

        Ok(Self {
            config: Arc::new(config),
            node_id,
            gpu_ids,
            client,
            model: Arc::new(model),
        })
    }

    pub async fn run(self) -> Result<()> {
        self.client
            .register_node(&self.node_id, &self.gpu_ids)
            .await?;
        let client = self.client.clone();
        client.listen_for_jobs(self).await
    }
}
