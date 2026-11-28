use super::super::scheduler::Scheduler;
use crate::security::SecretGuardrail;
use crate::zgeneration::generation_service_server::GenerationService;
use crate::zgeneration::{
    DispatchJobRequest, DispatchJobResponse, GenerateRequest, GenerateResponse,
    RegisterNodeRequest, RegisterNodeResponse,
};
use std::sync::Arc;
use tonic::{Request, Response, Status};

#[derive(Clone)]
pub struct GrpcServer {
    pub scheduler: Arc<Scheduler>,
}

#[tonic::async_trait]
impl GenerationService for GrpcServer {
    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<GenerateResponse>, Status> {
        let req = request.into_inner();

        // Day-Zero Security Guardrail: Reject prompt templates containing raw secrets
        let guardrail = SecretGuardrail::new();
        if let Err(violation) = guardrail.validate_prompt_template(&req.prompt) {
            tracing::warn!(%violation, "Rejected prompt violating Day-Zero security policy");
            return Err(Status::invalid_argument(format!(
                "Security policy violation: {}",
                violation
            )));
        }

        Err(Status::unimplemented(
            "Image inference is not implemented; use the text generation CLI",
        ))
    }

    async fn register_node(
        &self,
        request: Request<RegisterNodeRequest>,
    ) -> Result<Response<RegisterNodeResponse>, Status> {
        let req = request.into_inner();
        self.scheduler
            .register_node(req.node_id.clone(), req.gpu_ids.clone())
            .await;
        Ok(Response::new(RegisterNodeResponse {
            ok: true,
            message: "registered".into(),
        }))
    }

    async fn dispatch_job(
        &self,
        _request: Request<DispatchJobRequest>,
    ) -> Result<Response<DispatchJobResponse>, Status> {
        Err(Status::unimplemented(
            "Generation job execution is not implemented",
        ))
    }
}
