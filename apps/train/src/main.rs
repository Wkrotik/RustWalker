//! RustWalker training CLI.
//!
//! ```text
//! cargo run --release --bin rw-train -- --config experiments/train_balance.toml
//! cargo run --release --bin rw-train -- --config experiments/train_balance.toml --resume
//! ```

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use rw_training::{ExperimentConfig, Trainer};

#[derive(Debug, Parser)]
#[command(name = "rw-train", about = "Train a RustWalker humanoid with PPO")]
struct Cli {
    /// TOML experiment configuration.
    #[arg(short, long, default_value = "experiments/train_balance.toml")]
    config: PathBuf,

    /// Number of PPO updates to run in this invocation. Defaults to `run.updates`.
    #[arg(long)]
    updates: Option<u64>,

    /// Resume from the latest checkpoint instead of starting fresh.
    #[arg(long)]
    resume: bool,

    /// Initialize weights from a checkpoint directory, with a new optimizer
    /// and the new experiment's reward/target (curriculum fine-tuning).
    #[arg(long, value_name = "DIR")]
    init_from: Option<PathBuf>,

    /// Allow a fresh run to overwrite an existing checkpoint/metrics directory.
    #[arg(long)]
    force: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,rw_training=info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let mut config = ExperimentConfig::load(&cli.config)
        .with_context(|| format!("loading experiment {}", cli.config.display()))?;
    if let Some(updates) = cli.updates {
        config.run.updates = updates;
    }

    if cli.resume && cli.init_from.is_some() {
        bail!("--resume and --init-from are mutually exclusive");
    }
    let checkpoint_root = config.run.checkpoint_root();
    if !cli.resume && checkpoint_root.join("latest").exists() && !cli.force {
        bail!(
            "checkpoint directory {} already exists; pass --resume to continue it, \
             --force to start over, or change run.name",
            checkpoint_root.display()
        );
    }

    let updates = config.run.updates;
    let mut trainer = if cli.resume {
        Trainer::resume(config).context("resuming latest checkpoint")?
    } else if let Some(source) = cli.init_from {
        Trainer::fine_tune(config, &source)
            .with_context(|| format!("fine-tuning from {}", source.display()))?
    } else {
        Trainer::new(config).context("initializing fresh trainer")?
    };

    tracing::info!(
        run = trainer.config().run.name,
        environments = trainer.config().run.environments,
        rollout_steps = trainer.config().run.rollout_steps,
        updates,
        backend = trainer.config().run.device.name(),
        "starting training"
    );
    let report = trainer.run_updates(updates)?;

    println!(
        "updates={} steps={} episodes={} seconds={:.2} steps_per_second={:.1} checkpoint={} metrics={}",
        report.updates_run,
        report.environment_steps,
        report.episodes,
        report.wall_time_seconds,
        report.steps_per_second,
        report
            .latest_checkpoint
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "none".to_string()),
        report.metrics_path.display()
    );
    Ok(())
}
