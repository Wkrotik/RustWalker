//! Errors produced while constructing or driving the physics simulation.

use thiserror::Error;

/// Errors produced by the physics layer.
#[derive(Debug, Error)]
pub enum PhysicsError {
    /// A configuration value is missing, non-finite, or outside its valid range.
    #[error("invalid physics configuration: {0}")]
    InvalidConfig(String),

    /// A rigid body handle stored by the humanoid no longer exists in the world.
    #[error("stale rigid-body handle in humanoid model")]
    StaleBodyHandle,

    /// A joint handle stored by the humanoid no longer exists in the world.
    #[error("stale joint handle in humanoid model")]
    StaleJointHandle,
}

impl PhysicsError {
    /// Convenience constructor for configuration validation failures.
    pub fn config(message: impl Into<String>) -> Self {
        Self::InvalidConfig(message.into())
    }
}
