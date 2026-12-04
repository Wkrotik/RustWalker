//! Parallel rollout collection, PPO updates, metrics, and checkpointing.
//!
//! Environments are independent and owned by the trainer. When `parallel` is
//! enabled, one Rayon task steps each environment for a rollout step; action
//! selection stays sequential so the sampling RNG stream is deterministic.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use tracing::{info, warn};

use rw_agent::{Agent, AgentAction};
use rw_environment::{ACTION_DIM, Environment, OBSERVATION_DIM, StepResult};
use rw_rl::{PpoTrainer, RolloutBatch, Transition};

use crate::checkpoint::{
    CHECKPOINT_FORMAT_VERSION, CheckpointManager, CheckpointMetadata, SavedCheckpoint,
};
use crate::config::ExperimentConfig;
use crate::error::TrainingError;
use crate::metrics::{EpisodeRecord, MetricsWriter, TrainingSummary, UpdateMetrics};

/// Result of one `run_updates` call.
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub updates_run: u64,
    pub environment_steps: u64,
    pub episodes: u64,
    pub wall_time_seconds: f64,
    pub steps_per_second: f64,
    pub latest_checkpoint: Option<PathBuf>,
    pub metrics_path: PathBuf,
}

struct PendingAction {
    observation: Vec<f32>,
    action: AgentAction,
    step_action: [f32; ACTION_DIM],
}

/// Stateful PPO training session.
pub struct Trainer {
    config: ExperimentConfig,
    agent: Agent,
    ppo: PpoTrainer,
    environments: Vec<Environment>,
    rng: ChaCha12Rng,
    update: u64,
    environment_steps: u64,
    episode_count: u64,
    finished: Vec<EpisodeRecord>,
    metrics: Option<MetricsWriter>,
    checkpoints: CheckpointManager,
    latest_checkpoint: Option<PathBuf>,
    last_checkpoint_update: Option<u64>,
}

impl Trainer {
    /// Start a fresh run from the supplied experiment configuration.
    pub fn new(config: ExperimentConfig) -> Result<Self, TrainingError> {
        config.validate()?;
        let device = config.run.device.build()?;
        // Seed and materialize the lazy Burn parameters atomically so fresh
        // runs with the same master seed start from identical weights.
        let agent = Agent::new_seeded(
            OBSERVATION_DIM,
            ACTION_DIM,
            config.agent.clone(),
            &device,
            config.run.seed,
        )?;
        let ppo = PpoTrainer::new(config.ppo.clone())?;
        let environments = build_environments(&config)?;
        let rng = ChaCha12Rng::seed_from_u64(config.run.seed);
        let checkpoints = CheckpointManager::new(config.run.checkpoint_root());

        Ok(Self {
            config,
            agent,
            ppo,
            environments,
            rng,
            update: 0,
            environment_steps: 0,
            episode_count: 0,
            finished: Vec::new(),
            metrics: None,
            checkpoints,
            latest_checkpoint: None,
            last_checkpoint_update: None,
        })
    }

    /// Start a new run from the weights of an existing checkpoint, with a new
    /// optimizer and fresh environments. Used for curriculum fine-tuning (for
    /// example balance -> forward walking), where the reward or target changes.
    pub fn fine_tune(config: ExperimentConfig, source: &Path) -> Result<Self, TrainingError> {
        config.validate()?;
        let metadata = CheckpointManager::read_metadata(source)?;
        if metadata.observation_dim != OBSERVATION_DIM || metadata.action_dim != ACTION_DIM {
            return Err(TrainingError::Checkpoint(
                "source checkpoint has incompatible observation/action dimensions".to_string(),
            ));
        }
        let device = config.run.device.build()?;
        let agent = Agent::load(
            OBSERVATION_DIM,
            ACTION_DIM,
            config.agent.clone(),
            &device,
            &source.join("agent.bin"),
        )?;
        let ppo = PpoTrainer::new(config.ppo.clone())?;
        let environments = build_environments(&config)?;
        let rng = ChaCha12Rng::seed_from_u64(config.run.seed);
        let checkpoints = CheckpointManager::new(config.run.checkpoint_root());
        info!(
            source = %source.display(),
            source_update = metadata.update,
            source_reward = ?metadata.config.environment.reward,
            "fine-tuning from checkpoint"
        );

        Ok(Self {
            config,
            agent,
            ppo,
            environments,
            rng,
            update: 0,
            environment_steps: 0,
            episode_count: 0,
            finished: Vec::new(),
            metrics: None,
            checkpoints,
            latest_checkpoint: None,
            last_checkpoint_update: None,
        })
    }

    /// Resume from the latest checkpoint of `config.run.checkpoint_root()`.
    ///
    /// Environment physics state is not serialized, so environments restart
    /// from their initial pose with the configured episode horizon. Policy,
    /// optimizer, counters, and experiment configuration are restored exactly.
    pub fn resume(config: ExperimentConfig) -> Result<Self, TrainingError> {
        config.validate()?;
        let device = config.run.device.build()?;
        let checkpoints = CheckpointManager::new(config.run.checkpoint_root());
        let loaded = checkpoints.load_latest(&config, &device)?.ok_or_else(|| {
            TrainingError::Checkpoint(format!(
                "no latest checkpoint found under {}",
                checkpoints.root().display()
            ))
        })?;

        let update = loaded.metadata.update;
        let environments = build_environments(&config)?;
        let rng = ChaCha12Rng::seed_from_u64(derive_seed(config.run.seed, 0xC0FF_EE00 ^ update));
        let directory = checkpoints.root().join(format!("update_{update:08}"));

        Ok(Self {
            config,
            agent: loaded.agent,
            ppo: loaded.trainer,
            environments,
            rng,
            update,
            environment_steps: loaded.metadata.environment_steps,
            episode_count: loaded.metadata.episodes,
            finished: Vec::new(),
            metrics: None,
            checkpoints,
            latest_checkpoint: Some(directory),
            last_checkpoint_update: Some(update),
        })
    }

    /// Current update index (number of completed PPO updates).
    pub fn update(&self) -> u64 {
        self.update
    }

    /// Number of environment steps consumed, including previous sessions.
    pub fn environment_steps(&self) -> u64 {
        self.environment_steps
    }

    /// Number of completed episodes, including previous sessions.
    pub fn episode_count(&self) -> u64 {
        self.episode_count
    }

    /// Current policy.
    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    /// Current experiment configuration.
    pub fn config(&self) -> &ExperimentConfig {
        &self.config
    }

    /// Checkpoint directory of this run.
    pub fn checkpoint_root(&self) -> &std::path::Path {
        self.checkpoints.root()
    }

    /// Latest checkpoint written or loaded.
    pub fn latest_checkpoint(&self) -> Option<&std::path::Path> {
        self.latest_checkpoint.as_deref()
    }

    /// Path of the JSONL metrics file.
    pub fn metrics_path(&self) -> PathBuf {
        self.config.run.results_root().join("metrics.jsonl")
    }

    /// Run `updates` PPO iterations, writing metrics and checkpoints.
    pub fn run_updates(&mut self, updates: u64) -> Result<TrainReport, TrainingError> {
        if updates == 0 {
            return Err(TrainingError::invalid("updates must be positive"));
        }
        self.ensure_metrics()?;

        let start_update = self.update;
        let start_steps = self.environment_steps;
        let start_episodes = self.episode_count;
        let start = Instant::now();
        let mut records = Vec::new();

        for _ in 0..updates {
            let finished = self.run_one_update()?;
            records.extend(finished);
        }

        if self.last_checkpoint_update != Some(self.update) {
            self.save_checkpoint()?;
        }

        let elapsed = start.elapsed().as_secs_f64();
        let steps = self.environment_steps - start_steps;
        let steps_per_second = steps as f64 / elapsed.max(1e-9);
        let summary = TrainingSummary::new(
            self.update - start_update,
            steps,
            self.episode_count - start_episodes,
            &records,
            elapsed,
            steps_per_second,
            self.latest_checkpoint.clone(),
        );
        let summary_path = self.metrics_mut()?.write_summary(&summary)?;
        info!(
            summary = %summary_path.display(),
            updates = summary.updates,
            steps = summary.environment_steps,
            steps_per_second,
            "training invocation complete"
        );

        Ok(TrainReport {
            updates_run: self.update - start_update,
            environment_steps: steps,
            episodes: self.episode_count - start_episodes,
            wall_time_seconds: elapsed,
            steps_per_second,
            latest_checkpoint: self.latest_checkpoint.clone(),
            metrics_path: self.metrics_path(),
        })
    }

    fn run_one_update(&mut self) -> Result<Vec<EpisodeRecord>, TrainingError> {
        let started = Instant::now();
        let steps_before = self.environment_steps;
        let rollout_steps = self.config.run.rollout_steps;
        let environment_count = self.environments.len();
        let parallel = self.config.run.parallel;
        let mut transitions = Vec::with_capacity(environment_count * rollout_steps);
        self.finished.clear();

        for _ in 0..rollout_steps {
            let mut pending = Vec::with_capacity(environment_count);
            {
                let agent = &self.agent;
                let rng = &mut self.rng;
                for environment in &self.environments {
                    let observation = environment.observation().to_vec();
                    let action = agent.act(&observation, rng);
                    let step_action = action
                        .actions
                        .as_slice()
                        .try_into()
                        .expect("agent action dimension matches ACTION_DIM");
                    pending.push(PendingAction {
                        observation,
                        action,
                        step_action,
                    });
                }
            }

            let results: Vec<StepResult> = if parallel {
                self.environments
                    .par_iter_mut()
                    .zip(pending.par_iter())
                    .map(|(environment, pending)| environment.step(&pending.step_action))
                    .collect()
            } else {
                self.environments
                    .iter_mut()
                    .zip(pending.iter())
                    .map(|(environment, pending)| environment.step(&pending.step_action))
                    .collect()
            };

            for (index, (pending, result)) in pending.into_iter().zip(results).enumerate() {
                self.environment_steps += 1;
                let bootstrap_value = if result.terminated {
                    0.0
                } else if result.observation.iter().all(|value| value.is_finite()) {
                    self.agent.predict_value(&result.observation)
                } else {
                    warn!(
                        environment = index,
                        "non-finite post-step observation; using zero bootstrap value"
                    );
                    0.0
                };

                transitions.push(Transition {
                    env_id: index,
                    observation: pending.observation,
                    raw_action: pending.action.raw_actions,
                    log_prob: pending.action.log_prob,
                    value: pending.action.value,
                    reward: result.reward,
                    terminated: result.terminated,
                    truncated: result.truncated,
                    bootstrap_value,
                });

                if result.terminated || result.truncated {
                    self.episode_count += 1;
                    self.finished.push(EpisodeRecord {
                        reward: result.info.episode_return,
                        length: result.info.episode_step,
                        distance: result.info.distance,
                        energy: result.info.energy.actuator_energy,
                        terminated: result.terminated,
                        truncated: result.truncated,
                    });
                    let seed = self.rng.random::<u64>();
                    self.environments[index].reset(seed);
                }
            }
        }

        let batch = RolloutBatch::new(transitions)?;
        let current_agent = self.agent.clone();
        let (agent, stats) = self.ppo.update(current_agent, &batch)?;
        self.agent = agent;
        self.update += 1;

        let elapsed = started.elapsed().as_secs_f64();
        let steps = self.environment_steps - steps_before;
        let metrics = UpdateMetrics::new(
            self.update,
            self.environment_steps,
            self.episode_count,
            &self.finished,
            &stats,
            elapsed,
            steps as f64 / elapsed.max(1e-9),
        );
        self.metrics_mut()?.write_update(&metrics)?;
        info!(
            update = metrics.update,
            steps = metrics.environment_steps,
            episodes = metrics.episodes_finished,
            mean_reward = ?metrics.mean_episode_reward,
            policy_loss = metrics.policy_loss,
            value_loss = metrics.value_loss,
            entropy = metrics.entropy,
            approx_kl = metrics.approx_kl,
            clip_fraction = metrics.clip_fraction,
            steps_per_second = metrics.steps_per_second,
            "PPO update"
        );

        let checkpoint_every = self.config.run.checkpoint_every;
        if checkpoint_every > 0 && self.update.is_multiple_of(checkpoint_every) {
            self.save_checkpoint()?;
        }

        Ok(std::mem::take(&mut self.finished))
    }

    fn save_checkpoint(&mut self) -> Result<SavedCheckpoint, TrainingError> {
        let metadata = CheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            algorithm: "ppo".to_string(),
            observation_dim: OBSERVATION_DIM,
            action_dim: ACTION_DIM,
            update: self.update,
            environment_steps: self.environment_steps,
            episodes: self.episode_count,
            backend: self.config.run.device.name().to_string(),
            seed: self.config.run.seed,
            config: self.config.clone(),
        };
        let saved = self.checkpoints.save(&self.agent, &self.ppo, &metadata)?;
        self.latest_checkpoint = Some(saved.directory.clone());
        self.last_checkpoint_update = Some(self.update);
        info!(
            checkpoint = %saved.directory.display(),
            update = saved.update,
            "checkpoint saved"
        );
        Ok(saved)
    }

    fn ensure_metrics(&mut self) -> Result<(), TrainingError> {
        if self.metrics.is_none() {
            let path = self.metrics_path();
            let fresh = self.update == 0;
            self.metrics = Some(MetricsWriter::open(path, fresh)?);
        }
        Ok(())
    }

    fn metrics_mut(&mut self) -> Result<&mut MetricsWriter, TrainingError> {
        self.ensure_metrics()?;
        Ok(self
            .metrics
            .as_mut()
            .expect("metrics writer was just initialized"))
    }
}

fn build_environments(config: &ExperimentConfig) -> Result<Vec<Environment>, TrainingError> {
    let mut environments = Vec::with_capacity(config.run.environments);
    for index in 0..config.run.environments {
        let mut environment_config = config.environment.clone();
        environment_config.seed = derive_seed(config.run.seed, index as u64);
        environments.push(Environment::new(environment_config)?);
    }
    Ok(environments)
}

/// SplitMix64: derive independent, reproducible seeds from a master seed.
pub fn derive_seed(master: u64, index: u64) -> u64 {
    let mut value =
        master.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index.wrapping_add(1)));
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}
