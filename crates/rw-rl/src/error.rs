//! Errors from rollout validation and PPO updates.

/// Failure modes for rollout collection and PPO.
#[derive(Debug, thiserror::Error)]
pub enum RlError {
    /// Invalid hyperparameters or rollout contents.
    #[error("invalid RL input: {0}")]
    Invalid(String),

    /// A rollout has no transitions.
    #[error("rollout is empty")]
    EmptyRollout,

    /// A network operation failed.
    #[error("agent error: {0}")]
    Agent(#[from] rw_agent::AgentError),

    /// Optimizer checkpoint I/O failed.
    #[error("checkpoint error: {0}")]
    Checkpoint(String),
}

impl RlError {
    /// Convenience constructor for validation errors.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// Convenience constructor for configuration errors.
    pub fn config(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}
