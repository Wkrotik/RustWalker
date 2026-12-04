//! Errors produced while constructing or using an agent.

/// Failure modes for network construction and checkpointing.
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    /// The agent or training configuration is inconsistent.
    #[error("invalid agent configuration: {0}")]
    InvalidConfig(String),

    /// A tensor operation returned an unexpected shape.
    #[error("unexpected tensor shape: {0}")]
    TensorShape(String),

    /// A checkpoint could not be read or written.
    #[error("checkpoint error: {0}")]
    Checkpoint(String),
}

impl AgentError {
    /// Convenience constructor for configuration errors.
    pub fn config(message: impl Into<String>) -> Self {
        Self::InvalidConfig(message.into())
    }
}
