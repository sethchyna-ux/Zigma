use args::Args;
use clap::{CommandFactory, FromArgMatches};
use commands::{cli_provided, reshard_distributed_to_local};

mod args;
mod commands;
mod telemetry;
#[cfg(test)]
mod tests;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches)?;
    anyhow::ensure!(args.micro_batches > 0, "--micro-batches must be positive");
    if args.kernel_backend == "existing" {
        eprintln!(
            "Note: --kernel-backend existing is deprecated; Zigma uses unified custom WGSL IR."
        );
        args.kernel_backend = "custom".into();
    }
    anyhow::ensure!(
        args.kernel_tile == 16 || args.kernel_tile == 32,
        "--kernel-tile must be 16 or 32"
    );
    anyhow::ensure!(
        args.attention_tile == 16 || args.attention_tile == 32,
        "--attention-tile must be 16 or 32"
    );
    anyhow::ensure!(
        !cli_provided(&matches, "attention_tile") || args.cubecl_probe,
        "--attention-tile applies only to --cubecl-probe score probes"
    );
    if args.warm_start.is_some() && args.resume.is_some() {
        anyhow::bail!("Choose --warm-start or --resume");
    }
    if let Some(input) = args.reshard_checkpoint.as_ref() {
        anyhow::ensure!(
            !args.train && !args.generate && !args.cubecl_probe,
            "--reshard-checkpoint is an offline operation; do not combine it with execution flags"
        );
        let output = args.reshard_output.clone().unwrap_or_else(|| {
            input
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("resharded-local")
        });
        let path = reshard_distributed_to_local(input, &output)?;
        println!("Resharded local checkpoint written to {}", path.display());
        return Ok(());
    }

    if commands::dataset::run(&args, &matches)? {
        return Ok(());
    }
    let plan_ctx = commands::plan::load_plan_context(&mut args)?;
    if commands::generate::run(&args, &matches, &plan_ctx).await? {
        return Ok(());
    }
    if commands::probe::run(&args).await? {
        return Ok(());
    }
    if commands::train::run(&mut args, &matches, &plan_ctx).await? {
        return Ok(());
    }
    if commands::plan::run_plan_command(&args).await? {
        return Ok(());
    }
    if args.from_plan.is_some() && plan_ctx.loaded_plan.is_none() {
        anyhow::bail!("Execution plan could not be loaded");
    }

    if let Some(config_path) = args.config {
        anyhow::bail!(
            "Legacy generation-scheduler mode (--config {}) has been removed; use --train, --generate, or zigma-node --worker",
            config_path.display()
        );
    }

    Ok(())
}
