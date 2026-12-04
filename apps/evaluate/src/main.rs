//! Evaluate a trained RustWalker checkpoint and the non-learned baselines.
//!
//! ```text
//! cargo run --release --bin rw-evaluate -- \
//!   --config experiments/train_balance.toml \
//!   --checkpoint checkpoints/balance/update_00000002 \
//!   --episodes 20 --policies ppo,manual,random --friction-suite
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use rw_agent::Agent;
use rw_environment::{ACTION_DIM, OBSERVATION_DIM};
use rw_evaluation::{
    AgentPolicy, EvaluationConfig, EvaluationReport, ManualPolicy, PolicyEvaluation, RandomPolicy,
    Scenario, evaluate,
};
use rw_training::{CheckpointMetadata, ExperimentConfig};

#[derive(Debug, Parser)]
#[command(name = "rw-evaluate", about = "Evaluate RustWalker policies")]
struct Cli {
    /// Experiment configuration used for the environment and architecture.
    #[arg(short, long, default_value = "experiments/train_balance.toml")]
    config: PathBuf,

    /// Checkpoint directory or run checkpoint root. Defaults to `<run.checkpoint_dir>/<run.name>`.
    #[arg(long)]
    checkpoint: Option<PathBuf>,

    /// Comma-separated policies: ppo, manual, random.
    #[arg(long, default_value = "ppo,manual,random")]
    policies: String,

    /// Number of episodes per policy/scenario.
    #[arg(long, default_value_t = 20)]
    episodes: usize,

    /// Evaluation seed. Episode seeds are derived from it.
    #[arg(long, default_value_t = 10_000)]
    seed: u64,

    /// Optional time-limit override.
    #[arg(long)]
    max_steps: Option<u64>,

    /// Explicit ground-friction override.
    #[arg(long)]
    friction: Option<f32>,

    /// Evaluate nominal, low-friction, and high-friction scenarios.
    #[arg(long)]
    friction_suite: bool,

    /// Optional target-velocity override for all scenarios.
    #[arg(long)]
    target_velocity: Option<f32>,

    /// JSON output path; CSV and Markdown are written beside it.
    #[arg(short, long, default_value = "results/evaluation.json")]
    output: PathBuf,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let experiment = ExperimentConfig::load(&cli.config)
        .with_context(|| format!("loading experiment {}", cli.config.display()))?;
    let eval_config = EvaluationConfig {
        episodes: cli.episodes,
        seed: cli.seed,
        max_steps: cli.max_steps,
    };
    eval_config.validate()?;

    let requested = parse_policies(&cli.policies)?;
    let checkpoint_dir = resolve_checkpoint(cli.checkpoint.as_deref(), &experiment)?;
    let metadata = checkpoint_dir
        .as_ref()
        .map(|directory| read_metadata(directory))
        .transpose()?;

    let mut scenarios = Vec::new();
    if cli.friction_suite {
        let friction = cli
            .friction
            .unwrap_or(experiment.environment.physics.terrain.friction);
        scenarios.extend(Scenario::friction_suite(friction));
    } else {
        scenarios.push(Scenario {
            name: "nominal".to_string(),
            friction: cli
                .friction
                .or(Some(experiment.environment.physics.terrain.friction)),
            target_velocity: cli
                .target_velocity
                .or(Some(experiment.environment.target_velocity)),
        });
    }
    for scenario in &mut scenarios {
        if scenario.target_velocity.is_none() {
            scenario.target_velocity = Some(experiment.environment.target_velocity);
        }
    }

    let mut runs = Vec::new();
    for policy_name in &requested {
        match policy_name.as_str() {
            "ppo" => {
                let directory = checkpoint_dir.as_ref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "the ppo policy needs a checkpoint; pass --checkpoint or train first"
                    )
                })?;
                let metadata = metadata.as_ref().expect("metadata exists for a checkpoint");
                let device = experiment.run.device.build()?;
                let agent = Agent::load(
                    OBSERVATION_DIM,
                    ACTION_DIM,
                    metadata.config.agent.clone(),
                    &device,
                    &directory.join("agent.bin"),
                )?;
                tracing::info!(
                    checkpoint = %directory.display(),
                    update = metadata.update,
                    "loaded policy"
                );
                for scenario in &scenarios {
                    let mut policy = AgentPolicy::new(agent.clone());
                    let metrics =
                        evaluate(&experiment.environment, &mut policy, &eval_config, scenario)?;
                    runs.push(PolicyEvaluation {
                        policy: "ppo".to_string(),
                        scenario: scenario.name.clone(),
                        metrics,
                    });
                }
            }
            "manual" => {
                for scenario in &scenarios {
                    let target = scenario
                        .target_velocity
                        .unwrap_or(experiment.environment.target_velocity);
                    let mut policy =
                        ManualPolicy::new(target, experiment.environment.physics.control_dt);
                    let metrics =
                        evaluate(&experiment.environment, &mut policy, &eval_config, scenario)?;
                    runs.push(PolicyEvaluation {
                        policy: "manual".to_string(),
                        scenario: scenario.name.clone(),
                        metrics,
                    });
                }
            }
            "random" => {
                for scenario in &scenarios {
                    let mut policy = RandomPolicy::new();
                    let metrics =
                        evaluate(&experiment.environment, &mut policy, &eval_config, scenario)?;
                    runs.push(PolicyEvaluation {
                        policy: "random".to_string(),
                        scenario: scenario.name.clone(),
                        metrics,
                    });
                }
            }
            other => bail!("unknown policy {other:?}; expected ppo, manual, or random"),
        }
    }

    let report = EvaluationReport::new(
        checkpoint_dir.map(|path| path.display().to_string()),
        cli.episodes,
        cli.seed,
        runs,
    );
    let stem = cli
        .output
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("evaluation")
        .to_string();
    let parent = cli.output.parent().unwrap_or_else(|| Path::new("."));
    let json_path = parent.join(format!("{stem}.json"));
    let csv_path = parent.join(format!("{stem}.csv"));
    let markdown_path = parent.join(format!("{stem}.md"));
    report.write_json(&json_path)?;
    report.write_csv(&csv_path)?;
    report.write_markdown(&markdown_path)?;

    println!("{}", report.to_markdown());
    println!(
        "wrote {} / {} / {}",
        json_path.display(),
        csv_path.display(),
        markdown_path.display()
    );
    Ok(())
}

fn parse_policies(text: &str) -> Result<Vec<String>> {
    let mut policies = Vec::new();
    for name in text
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        if !matches!(name, "ppo" | "manual" | "random") {
            bail!("unknown policy {name:?}; expected ppo, manual, or random");
        }
        if !policies.iter().any(|existing| existing == name) {
            policies.push(name.to_string());
        }
    }
    if policies.is_empty() {
        bail!("at least one policy is required");
    }
    Ok(policies)
}

fn resolve_checkpoint(
    requested: Option<&Path>,
    experiment: &ExperimentConfig,
) -> Result<Option<PathBuf>> {
    let root = requested
        .map(Path::to_path_buf)
        .unwrap_or_else(|| experiment.run.checkpoint_root());
    if !root.exists() {
        if requested.is_some() {
            bail!("checkpoint path {} does not exist", root.display());
        }
        return Ok(None);
    }
    if root.is_dir() && root.join("metadata.json").is_file() {
        return Ok(Some(root));
    }
    let latest = root.join("latest");
    if latest.is_file() {
        let name = fs::read_to_string(&latest)?.trim().to_string();
        if name.is_empty() {
            bail!("checkpoint pointer {} is empty", latest.display());
        }
        let directory = if Path::new(&name).is_absolute() {
            PathBuf::from(name)
        } else {
            root.join(name)
        };
        return Ok(Some(directory));
    }
    bail!(
        "{} is neither a checkpoint directory nor a run root containing `latest`",
        root.display()
    )
}

fn read_metadata(directory: &Path) -> Result<CheckpointMetadata> {
    let text = fs::read_to_string(directory.join("metadata.json"))
        .with_context(|| format!("reading metadata in {}", directory.display()))?;
    let metadata: CheckpointMetadata = serde_json::from_str(&text)
        .with_context(|| format!("parsing metadata in {}", directory.display()))?;
    if metadata.observation_dim != OBSERVATION_DIM || metadata.action_dim != ACTION_DIM {
        bail!(
            "checkpoint spaces ({}, {}) do not match ({}, {})",
            metadata.observation_dim,
            metadata.action_dim,
            OBSERVATION_DIM,
            ACTION_DIM
        );
    }
    Ok(metadata)
}
