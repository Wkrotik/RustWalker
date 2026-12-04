//! Crash-safe checkpoint directories and resumption.
//!
//! Layout under `checkpoints/<run>/`:
//! ```text
//! latest                     # contains "update_00000042"
//! update_00000042/
//!   agent.bin                # Burn ModuleRecord (actor + critic + log-std)
//!   optimizer.bin            # Burn optimizer record
//!   metadata.json            # config, counters, backend, dimensions
//! ```
//! A checkpoint is written into a temporary directory and renamed only after
//! all three files exist, so `latest` never points at a partial checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use rw_agent::Agent;
use rw_environment::{ACTION_DIM, OBSERVATION_DIM};
use rw_rl::PpoTrainer;

use crate::config::ExperimentConfig;
use crate::error::TrainingError;

/// Checkpoint schema version. Bump when metadata or file layout changes.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;

/// Metadata stored next to the weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub format_version: u32,
    pub algorithm: String,
    pub observation_dim: usize,
    pub action_dim: usize,
    pub update: u64,
    pub environment_steps: u64,
    pub episodes: u64,
    pub backend: String,
    pub seed: u64,
    pub config: ExperimentConfig,
}

/// Description of a saved checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedCheckpoint {
    pub update: u64,
    pub directory: PathBuf,
}

/// A checkpoint loaded back into live agent/optimizer state.
pub struct LoadedCheckpoint {
    pub agent: Agent,
    pub trainer: PpoTrainer,
    pub metadata: CheckpointMetadata,
}

/// Filesystem manager for one run's checkpoint directory.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    root: PathBuf,
}

impl CheckpointManager {
    /// Create a manager rooted at `root` (directory is created on save).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Write `agent`, optimizer state, and `metadata` atomically.
    pub fn save(
        &self,
        agent: &Agent,
        trainer: &PpoTrainer,
        metadata: &CheckpointMetadata,
    ) -> Result<SavedCheckpoint, TrainingError> {
        if metadata.update != trainer.updates() {
            return Err(TrainingError::Checkpoint(format!(
                "metadata update {} does not match optimizer update {}",
                metadata.update,
                trainer.updates()
            )));
        }
        fs::create_dir_all(&self.root)?;
        let name = format!("update_{:08}", metadata.update);
        let target = self.root.join(&name);
        let temporary = self.root.join(format!(".{name}.tmp"));
        if temporary.exists() {
            fs::remove_dir_all(&temporary)?;
        }
        fs::create_dir_all(&temporary)?;

        agent.save(&temporary.join("agent.bin"))?;
        trainer.save_optimizer(&temporary.join("optimizer.bin"))?;
        let text = serde_json::to_string_pretty(metadata)?;
        fs::write(temporary.join("metadata.json"), text)?;

        if target.exists() {
            fs::remove_dir_all(&target)?;
        }
        fs::rename(&temporary, &target)?;

        let latest_tmp = self.root.join("latest.tmp");
        fs::write(&latest_tmp, format!("{name}\n"))?;
        let latest = self.root.join("latest");
        if latest.exists() {
            fs::remove_file(&latest)?;
        }
        fs::rename(latest_tmp, latest)?;

        Ok(SavedCheckpoint {
            update: metadata.update,
            directory: target,
        })
    }

    /// Read and validate only the metadata of a checkpoint directory.
    ///
    /// Used for fine-tuning, where the new experiment intentionally changes
    /// reward/target settings and therefore is not `is_compatible_with` the
    /// source experiment.
    pub fn read_metadata(directory: &Path) -> Result<CheckpointMetadata, TrainingError> {
        let metadata: CheckpointMetadata =
            serde_json::from_str(&fs::read_to_string(directory.join("metadata.json"))?)?;
        if metadata.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(TrainingError::Checkpoint(format!(
                "unsupported checkpoint format {} (expected {})",
                metadata.format_version, CHECKPOINT_FORMAT_VERSION
            )));
        }
        if metadata.observation_dim != OBSERVATION_DIM || metadata.action_dim != ACTION_DIM {
            return Err(TrainingError::Checkpoint(format!(
                "checkpoint spaces ({}, {}) do not match ({OBSERVATION_DIM}, {ACTION_DIM})",
                metadata.observation_dim, metadata.action_dim
            )));
        }
        Ok(metadata)
    }

    /// Load the checkpoint referenced by `latest`, if one exists.
    pub fn load_latest(
        &self,
        config: &ExperimentConfig,
        device: &Device,
    ) -> Result<Option<LoadedCheckpoint>, TrainingError> {
        let latest = self.root.join("latest");
        let pointer = match fs::read_to_string(&latest) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let name = pointer.trim();
        if name.is_empty() {
            return Err(TrainingError::Checkpoint(
                "latest checkpoint pointer is empty".to_string(),
            ));
        }
        let path = if Path::new(name).is_absolute() {
            PathBuf::from(name)
        } else {
            self.root.join(name)
        };
        self.load_dir(&path, config, device).map(Some)
    }

    /// Load a specific checkpoint directory.
    pub fn load_dir(
        &self,
        directory: &Path,
        config: &ExperimentConfig,
        device: &Device,
    ) -> Result<LoadedCheckpoint, TrainingError> {
        let metadata = Self::read_metadata(directory)?;
        if !metadata.is_compatible_with(config) {
            return Err(TrainingError::Checkpoint(
                "checkpoint was produced by an incompatible experiment configuration".to_string(),
            ));
        }

        let agent = Agent::load(
            OBSERVATION_DIM,
            ACTION_DIM,
            config.agent.clone(),
            device,
            &directory.join("agent.bin"),
        )?;
        let trainer = PpoTrainer::load_optimizer(
            config.ppo.clone(),
            &directory.join("optimizer.bin"),
            metadata.update,
        )?;
        Ok(LoadedCheckpoint {
            agent,
            trainer,
            metadata,
        })
    }
}

impl CheckpointMetadata {
    /// Fields that must match to resume a run with the same algorithm and
    /// environment. Operational fields such as total updates, logging cadence,
    /// output directories, and backend may change between sessions.
    pub fn is_compatible_with(&self, config: &ExperimentConfig) -> bool {
        self.config.agent == config.agent
            && self.config.ppo == config.ppo
            && self.config.environment == config.environment
            && self.config.run.name == config.run.name
            && self.config.run.seed == config.run.seed
            && self.config.run.environments == config.run.environments
            && self.config.run.rollout_steps == config.run.rollout_steps
            && self.config.run.parallel == config.run.parallel
    }
}
