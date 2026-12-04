//! Training-run configuration.
//!
//! A training config deliberately nests the environment configuration so a
//! reward/curriculum experiment and its PPO hyperparameters live in one file.
//! Every field is validated before any environment or network is constructed.

use std::fs;
use std::path::{Path, PathBuf};

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use rw_agent::AgentConfig;
use rw_environment::{ACTION_DIM, EnvConfig, OBSERVATION_DIM};
use rw_rl::PpoConfig;

use crate::error::TrainingError;

/// Execution backend requested by an experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    /// Pure-Rust CPU backend (`burn-flex`).
    #[default]
    Cpu,
    /// wgpu backend, available when the crate is built with the `gpu` feature.
    Gpu,
}

impl DeviceChoice {
    /// Build an autodiff device for training.
    ///
    /// PPO needs gradients, so the device always has Burn's autodiff decorator
    /// enabled. Evaluation code can call `Agent::valid()` for inference.
    pub fn build(self) -> Result<Device, TrainingError> {
        match self {
            Self::Cpu => Ok(Device::flex().autodiff()),
            Self::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    Ok(Device::wgpu(Default::default()).autodiff())
                }
                #[cfg(not(feature = "gpu"))]
                {
                    Err(TrainingError::invalid(
                        "device = \"gpu\" requires building rw-training with the `gpu` feature",
                    ))
                }
            }
        }
    }

    /// Stable backend label written to checkpoints and metrics.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu/flex",
            Self::Gpu => "gpu/wgpu",
        }
    }
}

/// Operational knobs for one training run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    /// Human-readable run name; used as the output subdirectory.
    pub name: String,
    /// Master seed. Per-environment seeds are derived from it.
    pub seed: u64,
    /// Number of simulation environments stepped per rollout iteration.
    pub environments: usize,
    /// Control steps collected per environment per PPO update.
    pub rollout_steps: usize,
    /// Default number of PPO updates when the CLI does not override it.
    pub updates: u64,
    /// Save a checkpoint every N updates. Zero disables periodic checkpoints.
    pub checkpoint_every: u64,
    /// Emit a metrics record every N updates. Zero disables records.
    pub log_every: u64,
    /// Step environments with Rayon. Each environment is owned by one worker.
    pub parallel: bool,
    /// Neural-network execution backend.
    pub device: DeviceChoice,
    /// Parent directory for `checkpoints/<name>`.
    pub checkpoint_dir: PathBuf,
    /// Parent directory for `results/<name>`.
    pub results_dir: PathBuf,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            seed: 0,
            environments: 8,
            rollout_steps: 256,
            updates: 1_000,
            checkpoint_every: 10,
            log_every: 1,
            parallel: true,
            device: DeviceChoice::Cpu,
            checkpoint_dir: PathBuf::from("checkpoints"),
            results_dir: PathBuf::from("results"),
        }
    }
}

impl RunConfig {
    fn validate(&self) -> Result<(), TrainingError> {
        if self.name.trim().is_empty() {
            return Err(TrainingError::invalid("run.name must not be empty"));
        }
        if self.name.contains(['/', '\\']) || self.name == "." || self.name == ".." {
            return Err(TrainingError::invalid(
                "run.name must be a single path component",
            ));
        }
        if self.environments == 0 {
            return Err(TrainingError::invalid("run.environments must be positive"));
        }
        if self.rollout_steps == 0 {
            return Err(TrainingError::invalid("run.rollout_steps must be positive"));
        }
        if self.updates == 0 {
            return Err(TrainingError::invalid("run.updates must be positive"));
        }
        if self.log_every == 0 {
            return Err(TrainingError::invalid("run.log_every must be positive"));
        }
        Ok(())
    }

    /// Directory containing this run's checkpoints.
    pub fn checkpoint_root(&self) -> PathBuf {
        self.checkpoint_dir.join(&self.name)
    }

    /// Directory containing this run's metrics.
    pub fn results_root(&self) -> PathBuf {
        self.results_dir.join(&self.name)
    }
}

/// Complete serializable experiment description.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExperimentConfig {
    pub run: RunConfig,
    pub agent: AgentConfig,
    pub ppo: PpoConfig,
    pub environment: EnvConfig,
}

impl ExperimentConfig {
    /// Load and validate a TOML experiment file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TrainingError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|error| {
            TrainingError::Checkpoint(format!("failed to read {}: {error}", path.display()))
        })?;
        let config: Self = toml::from_str(&text)?;
        config.validate()?;
        Ok(config)
    }

    /// Validate architecture, hyperparameters, and environment dimensions.
    pub fn validate(&self) -> Result<(), TrainingError> {
        self.run.validate()?;
        self.environment.validate()?;
        self.agent.validate(OBSERVATION_DIM, ACTION_DIM)?;
        self.ppo.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        ExperimentConfig::default().validate().unwrap();
    }

    #[test]
    fn rejects_zero_environments() {
        let mut config = ExperimentConfig::default();
        config.run.environments = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_zero_updates() {
        let mut config = ExperimentConfig::default();
        config.run.updates = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_path_like_run_name() {
        let mut config = ExperimentConfig::default();
        config.run.name = "../escape".to_string();
        assert!(config.validate().is_err());
    }
}
