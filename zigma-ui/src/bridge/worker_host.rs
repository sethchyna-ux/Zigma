use super::UiEvent;
use std::net::SocketAddr;
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;
use tokio::sync::oneshot;
use zigma_core::training::{DistributedTrainingServiceServer, DistributedTrainingWorkerService};

static WORKER_STOP: OnceLock<Mutex<Option<oneshot::Sender<()>>>> = OnceLock::new();

fn stop_slot() -> &'static Mutex<Option<oneshot::Sender<()>>> {
    WORKER_STOP.get_or_init(|| Mutex::new(None))
}

pub(super) fn start(listen: String, tx: mpsc::Sender<UiEvent>) {
    let addr = match listen.trim().parse::<SocketAddr>() {
        Ok(addr) => addr,
        Err(error) => {
            let _ = tx.send(UiEvent::WorkerHostStatus(format!(
                "Invalid worker bind address: {error}"
            )));
            return;
        }
    };
    let token = std::env::var("ZIGMA_RPC_TOKEN")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    if !addr.ip().is_loopback() && token.is_none() {
        let _ = tx.send(UiEvent::WorkerHostStatus(
            "Cannot expose the worker on the network without ZIGMA_RPC_TOKEN. Set a shared token and restart the worker.".into(),
        ));
        return;
    }
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    {
        let Ok(mut slot) = stop_slot().lock() else {
            let _ = tx.send(UiEvent::WorkerHostStatus(
                "Worker host control lock is unavailable".into(),
            ));
            return;
        };
        if slot.is_some() {
            let _ = tx.send(UiEvent::WorkerHostStatus(
                "Worker service is already running".into(),
            ));
            return;
        }
        *slot = Some(shutdown_tx);
    }
    let status_tx = tx.clone();
    let _ = thread::Builder::new()
        .name("zigma-ui-worker-host".into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = status_tx.send(UiEvent::WorkerHostStatus(format!(
                        "Failed starting worker runtime: {error}"
                    )));
                    clear_stop_slot();
                    return;
                }
            };
            let mut service = DistributedTrainingWorkerService::new("zigma-desktop-worker");
            if let Some(token) = token {
                service = service.with_auth_token(token);
            }
            let server = DistributedTrainingServiceServer::new(service);
            let _ = status_tx.send(UiEvent::WorkerHostStatus(format!(
                "Worker service is running on {addr}"
            )));
            let result = runtime.block_on(async move {
                tonic::transport::Server::builder()
                    .add_service(server)
                    .serve_with_shutdown(addr, async {
                        let _ = shutdown_rx.await;
                    })
                    .await
            });
            clear_stop_slot();
            let message = match result {
                Ok(()) => "Worker service stopped".to_string(),
                Err(error) => format!("Worker service failed: {error}"),
            };
            let _ = status_tx.send(UiEvent::WorkerHostStatus(message));
        });
}

pub(super) fn stop(tx: mpsc::Sender<UiEvent>) {
    let sender = stop_slot().lock().ok().and_then(|mut slot| slot.take());
    match sender {
        Some(sender) => {
            let _ = sender.send(());
            let _ = tx.send(UiEvent::WorkerHostStatus("Stopping worker service…".into()));
        }
        None => {
            let _ = tx.send(UiEvent::WorkerHostStatus(
                "Worker service is stopped".into(),
            ));
        }
    }
}

fn clear_stop_slot() {
    if let Ok(mut slot) = stop_slot().lock() {
        *slot = None;
    }
}
