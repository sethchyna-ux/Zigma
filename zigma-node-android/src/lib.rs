//! Android JNI bridge for the Zigma distributed compute worker (`zigma-node`).
//!
//! Exposes a thread-safe lifecycle API to Kotlin (`ZigmaNodeService`) so an
//! Android device can host `DistributedTrainingWorkerService` over gRPC on
//! LAN Wi-Fi or USB-C `adb forward`.

use jni::objects::{JClass, JString};
use jni::sys::{jboolean, jint, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use serde::Serialize;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use tokio::sync::oneshot;
use tonic::transport::Server;
use zigma_core::training::{
    configured_grpc_max_message_bytes, detect_local_worker_capability,
    DistributedTrainingServiceServer, DistributedTrainingWorkerService,
};

struct RunningWorker {
    node_id: String,
    listen_addr: String,
    backend_label: String,
    vram_budget_mb: u64,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

static WORKER_STATE: OnceLock<Mutex<Option<RunningWorker>>> = OnceLock::new();
static THERMAL_PAUSED: OnceLock<std::sync::Arc<AtomicBool>> = OnceLock::new();
static LAST_ERROR: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static STARTED_UNIX_MS: AtomicU64 = AtomicU64::new(0);

fn thermal_pause_flag() -> std::sync::Arc<AtomicBool> {
    std::sync::Arc::clone(
        THERMAL_PAUSED.get_or_init(|| std::sync::Arc::new(AtomicBool::new(false))),
    )
}

#[derive(Debug, Serialize)]
struct AndroidWorkerStatus {
    running: bool,
    thermal_paused: bool,
    node_id: String,
    listen_addr: String,
    backend: String,
    vram_budget_mb: u64,
    uptime_secs: u64,
    last_error: Option<String>,
}

fn worker_lock() -> &'static Mutex<Option<RunningWorker>> {
    WORKER_STATE.get_or_init(|| Mutex::new(None))
}

fn error_lock() -> &'static Mutex<Option<String>> {
    LAST_ERROR.get_or_init(|| Mutex::new(None))
}

fn set_last_error(msg: Option<String>) {
    if let Ok(mut guard) = error_lock().lock() {
        *guard = msg;
    }
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn start_worker_inner(
    node_id: String,
    listen_addr: String,
    auth_token: Option<String>,
    vram_budget_mb: u64,
    worker_threads: usize,
) -> Result<(), String> {
    let addr: SocketAddr = listen_addr
        .parse()
        .map_err(|e| format!("Invalid listen address '{listen_addr}': {e}"))?;

    let mut guard = worker_lock()
        .lock()
        .map_err(|_| "Worker state lock poisoned".to_string())?;
    if guard.is_some() {
        return Ok(());
    }

    set_last_error(None);
    let thermal_flag = thermal_pause_flag();
    thermal_flag.store(false, Ordering::SeqCst);

    let mut cap = detect_local_worker_capability();
    if vram_budget_mb > 0 {
        cap.vram_bytes = vram_budget_mb.saturating_mul(1024 * 1024);
    }
    if cap.gpu_arch.is_empty() || cap.gpu_arch == "cpu" {
        cap.gpu_arch = "android-arm64-neon".to_string();
    }
    let backend_label = format!("{} ({} threads)", cap.gpu_arch, worker_threads.max(1));

    let app_model_dirs = vec![
        std::path::PathBuf::from("/data/user/0/com.zigma.node/files/models"),
        std::path::PathBuf::from("/storage/emulated/0/Android/data/com.zigma.node/files/models"),
        std::path::PathBuf::from("/sdcard/Android/data/com.zigma.node/files/models"),
        std::path::PathBuf::from("/sdcard/Download/zigma-models"),
        std::path::PathBuf::from("/storage/emulated/0/Download/zigma-models"),
        std::path::PathBuf::from("models"),
    ];
    for dir in &app_model_dirs[..2] {
        let _ = std::fs::create_dir_all(dir);
    }

    let mut worker_service = DistributedTrainingWorkerService::new(&node_id)
        .with_hardware_capability(cap)
        .with_allowed_model_dirs(app_model_dirs)
        .with_thermal_pause_flag(thermal_flag);
    if let Some(tok) = auth_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        worker_service = worker_service.with_auth_token(&tok);
    }

    let max_bytes = configured_grpc_max_message_bytes();
    let svc = DistributedTrainingServiceServer::new(worker_service)
        .max_decoding_message_size(max_bytes)
        .max_encoding_message_size(max_bytes);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

    let threads = worker_threads.clamp(1, 8);
    let join_handle = std::thread::Builder::new()
        .name("zigma-android-worker".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(threads)
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let msg = format!("Failed to build Tokio runtime: {e}");
                    set_last_error(Some(msg.clone()));
                    let _ = ready_tx.send(Err(msg));
                    return;
                }
            };

            rt.block_on(async move {
                let listener = match tokio::net::TcpListener::bind(addr).await {
                    Ok(l) => l,
                    Err(e) => {
                        let msg = format!("Failed to bind {addr}: {e}");
                        set_last_error(Some(msg.clone()));
                        let _ = ready_tx.send(Err(msg));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                let incoming = tokio_stream_from_listener(listener);

                let serve_res = Server::builder()
                    .tcp_nodelay(true)
                    .tcp_keepalive(Some(std::time::Duration::from_secs(10)))
                    .initial_stream_window_size(8 * 1024 * 1024)
                    .initial_connection_window_size(16 * 1024 * 1024)
                    .http2_keepalive_interval(Some(std::time::Duration::from_secs(15)))
                    .http2_keepalive_timeout(Some(std::time::Duration::from_secs(120)))
                    .timeout(std::time::Duration::from_secs(300))
                    .add_service(svc)
                    .serve_with_incoming_shutdown(incoming, async move {
                        let _ = shutdown_rx.await;
                    })
                    .await;

                if let Err(e) = serve_res {
                    set_last_error(Some(format!("gRPC server exited with error: {e}")));
                }
                if let Ok(mut g) = worker_lock().lock() {
                    *g = None;
                }
                STARTED_UNIX_MS.store(0, Ordering::SeqCst);
            });
        })
        .map_err(|e| format!("Failed to spawn worker thread: {e}"))?;

    match ready_rx.recv_timeout(std::time::Duration::from_secs(5)) {
        Ok(Ok(())) => {
            STARTED_UNIX_MS.store(now_unix_ms(), Ordering::SeqCst);
            *guard = Some(RunningWorker {
                node_id,
                listen_addr,
                backend_label,
                vram_budget_mb,
                shutdown_tx: Some(shutdown_tx),
                join_handle: Some(join_handle),
            });
            Ok(())
        }
        Ok(Err(e)) => Err(e),
        Err(_) => Err("Timed out waiting for gRPC worker to bind socket".into()),
    }
}

pub fn stop_worker_inner() {
    let worker = worker_lock().lock().ok().and_then(|mut g| g.take());
    if let Some(mut w) = worker {
        if let Some(tx) = w.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = w.join_handle.take() {
            let _ = handle.join();
        }
    }
    STARTED_UNIX_MS.store(0, Ordering::SeqCst);
}

pub fn status_json_inner() -> String {
    let last_error = error_lock().lock().ok().and_then(|g| g.clone());
    let status = match worker_lock().lock().ok().and_then(|g| {
        g.as_ref().map(|w| {
            let started = STARTED_UNIX_MS.load(Ordering::SeqCst);
            let uptime_secs = if started > 0 {
                now_unix_ms().saturating_sub(started) / 1000
            } else {
                0
            };
            AndroidWorkerStatus {
                running: true,
                thermal_paused: thermal_pause_flag().load(Ordering::SeqCst),
                node_id: w.node_id.clone(),
                listen_addr: w.listen_addr.clone(),
                backend: w.backend_label.clone(),
                vram_budget_mb: w.vram_budget_mb,
                uptime_secs,
                last_error: last_error.clone(),
            }
        })
    }) {
        Some(s) => s,
        None => AndroidWorkerStatus {
            running: false,
            thermal_paused: thermal_pause_flag().load(Ordering::SeqCst),
            node_id: String::new(),
            listen_addr: String::new(),
            backend: "idle".into(),
            vram_budget_mb: 0,
            uptime_secs: 0,
            last_error,
        },
    };
    serde_json::to_string(&status).unwrap_or_else(|_| "{\"running\":false}".into())
}

fn tokio_stream_from_listener(
    listener: tokio::net::TcpListener,
) -> tonic::transport::server::TcpIncoming {
    tonic::transport::server::TcpIncoming::from(listener)
}

fn read_jstring(env: &mut JNIEnv, input: JString) -> String {
    if input.is_null() {
        return String::new();
    }
    env.get_string(&input).map(|s| s.into()).unwrap_or_default()
}

#[no_mangle]
pub extern "system" fn Java_com_zigma_node_NativeBridge_nativeStartWorker(
    mut env: JNIEnv,
    _class: JClass,
    node_id: JString,
    listen_addr: JString,
    auth_token: JString,
    vram_budget_mb: jint,
    worker_threads: jint,
) -> jboolean {
    let node_id = read_jstring(&mut env, node_id);
    let listen_addr = read_jstring(&mut env, listen_addr);
    let token = read_jstring(&mut env, auth_token);
    let auth_opt = if token.trim().is_empty() {
        None
    } else {
        Some(token)
    };
    let budget = vram_budget_mb.max(0) as u64;
    let threads = worker_threads.max(1) as usize;
    match start_worker_inner(node_id, listen_addr, auth_opt, budget, threads) {
        Ok(()) => JNI_TRUE,
        Err(err) => {
            set_last_error(Some(err));
            JNI_FALSE
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_zigma_node_NativeBridge_nativeStopWorker(
    _env: JNIEnv,
    _class: JClass,
) {
    stop_worker_inner();
}

#[no_mangle]
pub extern "system" fn Java_com_zigma_node_NativeBridge_nativeSetThermalPaused(
    _env: JNIEnv,
    _class: JClass,
    paused: jboolean,
) {
    thermal_pause_flag().store(paused != JNI_FALSE, Ordering::SeqCst);
}

#[no_mangle]
pub extern "system" fn Java_com_zigma_node_NativeBridge_nativeGetStatusJson(
    env: JNIEnv,
    _class: JClass,
) -> jstring {
    let json = status_json_inner();
    env.new_string(json)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}
