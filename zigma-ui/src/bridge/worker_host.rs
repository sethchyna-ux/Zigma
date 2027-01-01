use super::UiEvent;
use std::net::SocketAddr;
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use zigma_core::training::{
    configured_grpc_max_message_bytes, DistributedTrainingServiceServer,
    DistributedTrainingWorkerService,
};

struct WorkerHostState {
    stop_tx: Option<oneshot::Sender<()>>,
    running: bool,
}

static WORKER_STATE: OnceLock<Arc<(Mutex<WorkerHostState>, Condvar)>> = OnceLock::new();

fn state_pair() -> &'static Arc<(Mutex<WorkerHostState>, Condvar)> {
    WORKER_STATE.get_or_init(|| {
        Arc::new((
            Mutex::new(WorkerHostState {
                stop_tx: None,
                running: false,
            }),
            Condvar::new(),
        ))
    })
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
    let token = crate::rpc_token::get();
    if !addr.ip().is_loopback() && token.is_none() {
        let _ = tx.send(UiEvent::WorkerHostStatus(
            "Cannot expose the worker on the network without ZIGMA_RPC_TOKEN. Set a shared token and restart the worker.".into(),
        ));
        return;
    }

    let pair = state_pair();
    let (lock, cvar) = (&pair.0, &pair.1);
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    {
        let Ok(mut st) = lock.lock() else {
            let _ = tx.send(UiEvent::WorkerHostStatus(
                "Worker host control lock is unavailable".into(),
            ));
            return;
        };
        // If a previous instance is mid-shutdown (stop_tx already taken), wait briefly
        // for the TCP listener to close before rebinding.
        if st.running && st.stop_tx.is_none() {
            let deadline = Instant::now() + Duration::from_secs(5);
            while st.running {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                match cvar.wait_timeout(st, remaining) {
                    Ok((guard, _)) => st = guard,
                    Err(_) => {
                        let _ = tx.send(UiEvent::WorkerHostStatus(
                            "Worker host control lock is unavailable".into(),
                        ));
                        return;
                    }
                }
            }
        }
        if st.running {
            let _ = tx.send(UiEvent::WorkerHostStatus(
                "Worker service is already running".into(),
            ));
            return;
        }
        st.running = true;
        st.stop_tx = Some(shutdown_tx);
    }

    let _ = tx.send(UiEvent::WorkerHostStatus(format!(
        "Starting worker service on {addr}…"
    )));
    let status_tx = tx.clone();
    let err_tx = tx.clone();
    let spawn_res = thread::Builder::new()
        .name("zigma-ui-worker-host".into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    mark_stopped();
                    let _ = status_tx.send(UiEvent::WorkerHostStatus(format!(
                        "Failed starting worker runtime: {error}"
                    )));
                    return;
                }
            };
            let max_msg_bytes = configured_grpc_max_message_bytes();
            let mut service = DistributedTrainingWorkerService::new("zigma-desktop-worker");
            if let Some(token) = token {
                service = service.with_auth_token(token);
            }
            let server = DistributedTrainingServiceServer::new(service)
                .max_decoding_message_size(max_msg_bytes)
                .max_encoding_message_size(max_msg_bytes);
            let result = runtime.block_on(async move {
                let listener = tokio::net::TcpListener::bind(addr)
                    .await
                    .map_err(|e| format!("failed to bind {addr}: {e}"))?;
                let local_addr = listener.local_addr().unwrap_or(addr);
                let incoming = tonic::transport::server::TcpIncoming::from(listener);
                let _ = status_tx.send(UiEvent::WorkerHostStatus(format!(
                    "Worker service is running on {local_addr}"
                )));
                tonic::transport::Server::builder()
                    .add_service(server)
                    .serve_with_incoming_shutdown(incoming, async {
                        let _ = shutdown_rx.await;
                    })
                    .await
                    .map_err(|e| e.to_string())
            });
            mark_stopped();
            let message = match result {
                Ok(()) => "Worker service stopped".to_string(),
                Err(error) => format!("Worker service failed: {error}"),
            };
            let _ = tx.send(UiEvent::WorkerHostStatus(message));
        });
    if let Err(error) = spawn_res {
        mark_stopped();
        let _ = err_tx.send(UiEvent::WorkerHostStatus(format!(
            "Failed spawning worker host thread: {error}"
        )));
    }
}

pub(super) fn stop(tx: mpsc::Sender<UiEvent>) {
    let sender = state_pair()
        .0
        .lock()
        .ok()
        .and_then(|mut st| st.stop_tx.take());
    match sender {
        Some(sender) => {
            let _ = sender.send(());
            let _ = tx.send(UiEvent::WorkerHostStatus("Stopping worker service…".into()));
        }
        None => {
            let running = state_pair()
                .0
                .lock()
                .ok()
                .is_some_and(|st| st.running);
            if running {
                let _ = tx.send(UiEvent::WorkerHostStatus("Stopping worker service…".into()));
            } else {
                let _ = tx.send(UiEvent::WorkerHostStatus(
                    "Worker service is stopped".into(),
                ));
            }
        }
    }
}

/// Signals the in-app worker host to stop and waits briefly for the TCP socket to close
/// during application teardown.
pub(super) fn stop_blocking() {
    let pair = state_pair();
    let (lock, cvar) = (&pair.0, &pair.1);
    let Ok(mut st) = lock.lock() else {
        return;
    };
    if let Some(sender) = st.stop_tx.take() {
        let _ = sender.send(());
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while st.running {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        match cvar.wait_timeout(st, remaining) {
            Ok((guard, _)) => st = guard,
            Err(_) => break,
        }
    }
}

fn mark_stopped() {
    let pair = state_pair();
    if let Ok(mut st) = pair.0.lock() {
        st.stop_tx = None;
        st.running = false;
        pair.1.notify_all();
    }
}
