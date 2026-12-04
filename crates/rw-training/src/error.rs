//! Training errors.

use rw_agent::AgentError;
use rw_environment::EnvError;
use rw_rl::RlError;

/// Errors from configuration, simulation, optimization, and checkpointing.
#[derive(Debug, thiserror::Error)]
pub enum TrainingError {
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),

    #[error("environment error: {0}")]
    Environment(#[from] EnvError),

    #[error("agent error: {0}")]
    Agent(#[from] AgentError),

    #[error("RL error: {0}")]
    Rl(#[from] RlError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("TOML error: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("metrics serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("checkpoint error: {0}")]
    Checkpoint(String),
}

impl TrainingError {
    /// Convenience constructor for validation errors.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidConfig(message.into())
    }
}
