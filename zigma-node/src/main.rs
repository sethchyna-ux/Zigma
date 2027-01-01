mod tunnel_service;

use clap::Parser;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use tonic::transport::{Identity, Server, ServerTlsConfig};
use zigma_core::training::{
    configured_grpc_max_message_bytes, detect_local_worker_capability,
    DistributedTrainingServiceServer, DistributedTrainingWorkerService, MAX_GRPC_MESSAGE_BYTES,
};
use zigma_core::tunnel::TunnelHub;
use zigma_core::zgeneration::zigma_tunnel_service_server::ZigmaTunnelServiceServer;

#[derive(Parser)]
#[command(
    author,
    version,
    about = "Zigma node agent – executes distributed pipeline stages and worker inference sessions"
)]
struct Args {
    /// Run in distributed training worker mode (default; retained as a compatibility flag).
    #[arg(long)]
    worker: bool,

    /// Bind socket address for distributed training worker gRPC service.
    #[arg(long, default_value = "127.0.0.1:50051")]
    listen: String,

    /// Unique node identifier (e.g. arch-worker-nvidia).
    #[arg(long, default_value = "arch-worker-nvidia")]
    node_id: String,

    /// Path to PEM server certificate for gRPC TLS (or ZIGMA_TLS_CERT env var).
    #[arg(long)]
    tls_cert: Option<PathBuf>,

    /// Path to PEM private key for gRPC TLS (or ZIGMA_TLS_KEY env var).
    #[arg(long)]
    tls_key: Option<PathBuf>,

    /// Allowed base directories for safetensors worker paths (colon-separated or repeated).
    #[arg(long = "allowed-model-dir", value_delimiter = ':')]
    allowed_model_dirs: Vec<PathBuf>,

    /// Maximum gRPC message size in MiB (1..=2000; or ZIGMA_RPC_MAX_MESSAGE_MIB env var).
    #[arg(long)]
    max_message_mib: Option<usize>,

    /// Bearer authentication token for worker RPC (or ZIGMA_RPC_TOKEN env var).
    #[arg(long = "auth-token")]
    auth_token: Option<String>,

    /// Explicitly allow binding a non-loopback address without ZIGMA_RPC_TOKEN authentication.
    #[arg(long = "allow-unauthenticated-non-loopback")]
    allow_unauthenticated_non_loopback: bool,

    /// Optional opt-in JSON-framed duplex tunnel TCP socket (disabled by default;
    /// defaults to 127.0.0.1:50052 when flag is passed without an address).
    #[arg(
        long = "tunnel-json-listen",
        num_args = 0..=1,
        default_missing_value = "127.0.0.1:50052"
    )]
    tunnel_json_listen: Option<String>,
}

fn validate_worker_bind_policy(
    tls_cert: Option<&Path>,
    tls_key: Option<&Path>,
) -> Result<(), String> {
    match (tls_cert, tls_key) {
        (Some(cert), Some(key)) => {
            if !cert.is_file() {
                return Err(format!(
                    "TLS certificate file not found: {}",
                    cert.display()
                ));
            }
            if !key.is_file() {
                return Err(format!("TLS private key file not found: {}", key.display()));
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(
                "TLS requires both --tls-cert (ZIGMA_TLS_CERT) and --tls-key (ZIGMA_TLS_KEY)"
                    .into(),
            );
        }
        (None, None) => {}
    }
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    // `--worker` is now the default and sole mode; kept as a no-op flag for script compatibility.
    let _ = args.worker;

    let addr: SocketAddr = args.listen.parse()?;
    let tls_cert = args
        .tls_cert
        .or_else(|| std::env::var_os("ZIGMA_TLS_CERT").map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty());
    let tls_key = args
        .tls_key
        .or_else(|| std::env::var_os("ZIGMA_TLS_KEY").map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty());
    validate_worker_bind_policy(tls_cert.as_deref(), tls_key.as_deref())
        .map_err(anyhow::Error::msg)?;
    let max_bytes = args
        .max_message_mib
        .map(|mib| {
            mib.clamp(1, MAX_GRPC_MESSAGE_BYTES / (1024 * 1024))
                .saturating_mul(1024 * 1024)
        })
        .unwrap_or_else(configured_grpc_max_message_bytes);
    let auth_token = args
        .auth_token
        .or_else(|| std::env::var("ZIGMA_RPC_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let tls_configured = tls_cert.is_some() && tls_key.is_some();
    if !addr.ip().is_loopback() && auth_token.is_none() && !args.allow_unauthenticated_non_loopback
    {
        anyhow::bail!(
            "Refusing to bind non-loopback address {addr} without authentication. Set ZIGMA_RPC_TOKEN (recommended) or pass --allow-unauthenticated-non-loopback for isolated test networks."
        );
    }
    if !addr.ip().is_loopback() && !tls_configured {
        eprintln!(
            "[SECURITY WARNING] zigma-node is binding non-loopback address {addr} without TLS (--tls-cert / --tls-key); traffic is plaintext."
        );
    }

    println!("================================================================================");
    println!("          ZIGMA DISTRIBUTED TRAINING COMPUTE WORKER          ");
    println!("================================================================================");
    println!("Node Identifier:        {}", args.node_id);
    println!("Compute Backend:        Selected per training session");
    println!(
        "Native GPU Engine:      {}",
        zigma_core::training::compiled_native_backend_name()
    );
    println!("Listening Endpoint:     {} (gRPC HTTP/2 Transport)", addr);
    println!(
        "Authentication:         {}",
        if auth_token.is_some() {
            "enabled (bearer token verified)"
        } else {
            "disabled"
        }
    );
    println!(
        "Transport TLS:          {}",
        if tls_configured {
            "enabled"
        } else {
            "disabled"
        }
    );
    println!("Max gRPC Frame Size:    {} MiB", max_bytes / (1024 * 1024));
    println!("Pipeline Role:          Stage 2 Transformer Layers, LM Head, CrossEntropyLoss");
    println!("Status:                 Starting training worker service...");
    println!("================================================================================");

    // The session request selects Burn's CPU/WGPU training backend. Probing
    // an unrelated inference engine here initialized EGL even for CPU jobs.
    let cap = detect_local_worker_capability();
    let gpu_summary = format!(
        "{} | {:.2} GiB VRAM",
        cap.gpu_arch,
        cap.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "Worker Capability:      arch={}, native_bf16={}, vram={:.2} GiB",
        cap.gpu_arch,
        cap.supports_native_bf16,
        cap.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("Training backend is selected by the coordinator; no startup GPU probe.");
    let mut allowed_dirs = args.allowed_model_dirs;
    if allowed_dirs.is_empty() {
        if let Some(raw) = std::env::var_os("ZIGMA_ALLOWED_MODEL_DIRS") {
            allowed_dirs.extend(std::env::split_paths(&raw));
        }
    }
    let mut worker_service =
        DistributedTrainingWorkerService::new(&args.node_id).with_hardware_capability(cap);
    if let Some(ref tok) = auth_token {
        worker_service = worker_service.with_auth_token(tok);
    }
    if !allowed_dirs.is_empty() {
        worker_service = worker_service.with_allowed_model_dirs(allowed_dirs);
    }

    let svc = DistributedTrainingServiceServer::new(worker_service)
        .max_decoding_message_size(max_bytes)
        .max_encoding_message_size(max_bytes);

    let native_runtime = zigma_core::training::compiled_native_backend_name();
    let tunnel_hub = TunnelHub::new_empty();
    let mut tunnel_grpc = tunnel_service::ZigmaTunnelGrpcService::new(
        std::sync::Arc::clone(&tunnel_hub),
        &args.node_id,
        addr.to_string(),
        native_runtime,
        &gpu_summary,
    );
    if let Some(ref tok) = auth_token {
        tunnel_grpc = tunnel_grpc.with_auth_token(tok);
    }
    let tunnel_svc = ZigmaTunnelServiceServer::new(tunnel_grpc)
        .max_decoding_message_size(max_bytes)
        .max_encoding_message_size(max_bytes);

    if let Some(ref json_bind_raw) = args.tunnel_json_listen {
        let json_addr: SocketAddr = json_bind_raw.parse()?;
        if !json_addr.ip().is_loopback() && auth_token.is_none() {
            eprintln!(
                "[SECURITY WARNING] --tunnel-json-listen is binding non-loopback address {json_addr} without ZIGMA_RPC_TOKEN."
            );
        }
        // Bind the JSON duplex socket upfront so port/permission errors fail fast instead of
        // being swallowed in a detached task.
        let json_listener = tokio::net::TcpListener::bind(json_addr).await?;
        let mut tunnel_daemon = tunnel_service::NodeTunnelDaemon::new(
            std::sync::Arc::clone(&tunnel_hub),
            &args.node_id,
            addr.to_string(),
            native_runtime,
            &gpu_summary,
        );
        if let Some(ref tok) = auth_token {
            tunnel_daemon = tunnel_daemon.with_auth_token(tok);
        }
        println!(
            "Tunnel JSON Socket:     {} (opt-in duplex TCP{})",
            json_addr,
            if auth_token.is_some() {
                ", handshake auth verified"
            } else {
                ""
            }
        );
        tokio::spawn(async move {
            if let Err(err) = tunnel_daemon
                .serve_json_duplex_listener(json_listener)
                .await
            {
                tracing::error!("Tunnel JSON duplex socket terminated: {}", err);
            }
        });
    }

    let mut server = Server::builder()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(std::time::Duration::from_secs(10)))
        .initial_stream_window_size(16 * 1024 * 1024)
        .initial_connection_window_size(32 * 1024 * 1024)
        .http2_keepalive_interval(Some(std::time::Duration::from_secs(15)))
        .http2_keepalive_timeout(Some(std::time::Duration::from_secs(120)))
        .timeout(std::time::Duration::from_secs(300));
    if let (Some(cert_path), Some(key_path)) = (tls_cert.as_ref(), tls_key.as_ref()) {
        let cert_pem = std::fs::read(cert_path)?;
        let key_pem = std::fs::read(key_path)?;
        let identity = Identity::from_pem(cert_pem, key_pem);
        server = server.tls_config(ServerTlsConfig::new().identity(identity))?;
    }
    let shutdown = async {
        #[cfg(unix)]
        {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("zigma-node received SIGINT; shutting down gracefully");
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    tracing::info!("zigma-node received SIGTERM; shutting down gracefully");
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("zigma-node received Ctrl+C; shutting down gracefully");
        }
    };
    server
        .add_service(svc)
        .add_service(tunnel_svc)
        .serve_with_shutdown(addr, shutdown)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_worker_bind_policy, Args};
    use clap::Parser;

    #[test]
    fn worker_flag_defaults_and_remains_compatible() {
        let default_args = Args::try_parse_from(["zigma-node"]).expect("parse default args");
        assert!(!default_args.worker);
        assert_eq!(default_args.listen, "127.0.0.1:50051");

        let compat_args =
            Args::try_parse_from(["zigma-node", "--worker", "--listen", "127.0.0.1:50051"])
                .expect("parse --worker compat flag");
        assert!(compat_args.worker);
        assert_eq!(compat_args.listen, "127.0.0.1:50051");
        assert_eq!(compat_args.tunnel_json_listen, None);

        let opt_in_default = Args::try_parse_from(["zigma-node", "--tunnel-json-listen"])
            .expect("parse --tunnel-json-listen without value");
        assert_eq!(
            opt_in_default.tunnel_json_listen.as_deref(),
            Some("127.0.0.1:50052")
        );

        let opt_in_custom =
            Args::try_parse_from(["zigma-node", "--tunnel-json-listen", "127.0.0.1:50060"])
                .expect("parse --tunnel-json-listen with custom value");
        assert_eq!(
            opt_in_custom.tunnel_json_listen.as_deref(),
            Some("127.0.0.1:50060")
        );
    }

    #[test]
    fn non_loopback_bind_allows_no_auth_and_requires_complete_tls_pair() {
        assert!(validate_worker_bind_policy(None, None).is_ok());
        assert!(validate_worker_bind_policy(None, None).is_ok());

        let temp_dir = std::env::temp_dir().join(format!("zigma-tls-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let cert = temp_dir.join("cert.pem");
        let key = temp_dir.join("key.pem");
        std::fs::write(&cert, b"cert").unwrap();
        std::fs::write(&key, b"key").unwrap();

        assert!(validate_worker_bind_policy(Some(&cert), None).is_err());
        assert!(validate_worker_bind_policy(None, Some(&key)).is_err());
        assert!(validate_worker_bind_policy(Some(&cert), Some(&key)).is_ok());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
