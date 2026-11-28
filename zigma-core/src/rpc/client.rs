use crate::zgeneration::generation_service_client::GenerationServiceClient;
use crate::zgeneration::{RegisterNodeRequest, RegisterNodeResponse};
use anyhow::Result;
use tonic::transport::Channel;

#[derive(Clone)]
pub struct GrpcClient {
    inner: GenerationServiceClient<Channel>,
}

impl GrpcClient {
    pub async fn connect(addr: String) -> Result<Self> {
        let inner = GenerationServiceClient::connect(addr).await?;
        Ok(Self { inner })
    }

    pub async fn register_node(
        &self,
        node_id: &str,
        gpu_ids: &[String],
    ) -> Result<RegisterNodeResponse> {
        let req = RegisterNodeRequest {
            node_id: node_id.into(),
            gpu_ids: gpu_ids.to_vec(),
        };
        let resp = self.inner.clone().register_node(req).await?.into_inner();
        Ok(resp)
    }

    // Generation jobs are not supported yet.
    pub async fn listen_for_jobs<T>(&self, _node: T) -> Result<()>
    where
        T: Send + Sync + 'static,
    {
        anyhow::bail!("Generation-node mode is unsupported; use --worker for distributed training")
    }
}
