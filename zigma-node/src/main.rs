use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use tonic::transport::Server;
use zigma_core::config::Config;
use zigma_core::training::{DistributedTrainingServiceServer, DistributedTrainingWorkerService};

mod node;
use node::NodeScheduler;

#[derive(Parser)]
#[command(
    author,
    version,
    about = "Zigma node agent – registers GPUs, executes distributed pipeline stages, and receives jobs"
)]
struct Args {
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,

    /// Run in distributed training worker mode.
    #[arg(long)]
    worker: bool,

    /// Bind socket address for distributed training worker gRPC service
    #[arg(long, default_value = "0.0.0.0:50051")]
    listen: String,

    /// Unique node identifier (e.g. arch-worker-nvidia)
    #[arg(long, default_value = "arch-worker-nvidia")]
    node_id: String,

    /// Address of the central scheduler (e.g. http://127.0.0.1:50051)
    #[arg(long, default_value = "http://127.0.0.1:50051")]
    scheduler_addr: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    if !args.worker {
        anyhow::bail!("Generation-node mode is unsupported; use --worker for distributed training");
    }

    if args.worker {
        let addr: SocketAddr = args.listen.parse()?;
        println!(
            "================================================================================"
        );
        println!("          ZIGMA DISTRIBUTED TRAINING COMPUTE WORKER          ");
        println!(
            "================================================================================"
        );
        println!("Node Identifier:        {}", args.node_id);
        println!("Compute Backend:        Selected per training session");
        println!("Listening Endpoint:     {} (gRPC HTTP/2 Transport)", addr);
        println!("Pipeline Role:          Stage 2 Transformer Layers, LM Head, CrossEntropyLoss");
        println!("Status:                 Starting training worker service...");
        println!(
            "================================================================================"
        );

        // The session request selects Burn's CPU/WGPU training backend. Probing
        // an unrelated inference engine here initialized EGL even for CPU jobs.
        println!("Training backend is selected by the coordinator; no startup GPU probe.");
        let worker_service = DistributedTrainingWorkerService::new(&args.node_id);
        let svc = DistributedTrainingServiceServer::new(worker_service)
            // 100M-class optimizer snapshots can be ~700 MiB even in the
            // compact ZGS2 binary format; allow them to cross gRPC intact.
            .max_decoding_message_size(1024 * 1024 * 1024)
            .max_encoding_message_size(1024 * 1024 * 1024);
        Server::builder()
            .tcp_nodelay(true)
            .tcp_keepalive(Some(std::time::Duration::from_secs(10)))
            .http2_keepalive_interval(Some(std::time::Duration::from_secs(10)))
            .http2_keepalive_timeout(Some(std::time::Duration::from_secs(20)))
            .timeout(std::time::Duration::from_secs(300))
            .add_service(svc)
            .serve(addr)
            .await?;
        return Ok(());
    }

    let cfg = Config::load(args.config)?;
    let node = NodeScheduler::new(cfg, args.scheduler_addr).await?;
    node.run().await?;
    Ok(())
}
