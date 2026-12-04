//! Network architecture configuration.
//!
//! Configuration is deliberately serializable so that every checkpoint can
//! carry the exact architecture that produced it. Observation and action
//! dimensions live in the checkpoint metadata rather than in this struct,
//! because they are properties of the environment.

use serde::{Deserialize, Serialize};

use crate::error::AgentError;

/// Element-wise activation used between hidden layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// Rectified linear unit: `max(0, x)`.
    #[default]
    Relu,
    /// Hyperbolic tangent.
    Tanh,
    /// Exact Gaussian error linear unit.
    Gelu,
    /// Sigmoid linear unit (SiLU / swish).
    Silu,
}

/// Actor and critic architecture.
///
/// Both networks share this shape: an input layer, one hidden layer per entry
/// in `hidden_sizes` (each followed by `activation`), and a task-specific
/// output head. The actor additionally owns a state-independent diagonal
/// log-standard-deviation parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentConfig {
    /// Widths of the hidden layers, in order.
    pub hidden_sizes: Vec<usize>,
    /// Activation applied after every hidden layer.
    pub activation: Activation,
    /// Initial value of the learnable log standard deviation.
    pub initial_log_std: f32,
    /// Lower clamp for the learnable log standard deviation.
    pub min_log_std: f32,
    /// Upper clamp for the learnable log standard deviation.
    pub max_log_std: f32,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            hidden_sizes: vec![128, 128],
            activation: Activation::Relu,
            initial_log_std: -0.5,
            min_log_std: -5.0,
            max_log_std: 2.0,
        }
    }
}

impl AgentConfig {
    /// Validate the architecture against concrete environment dimensions.
    pub fn validate(&self, observation_dim: usize, action_dim: usize) -> Result<(), AgentError> {
        if observation_dim == 0 {
            return Err(AgentError::config("observation dimension must be positive"));
        }
        if action_dim == 0 {
            return Err(AgentError::config("action dimension must be positive"));
        }
        if self.hidden_sizes.is_empty() {
            return Err(AgentError::config(
                "at least one hidden layer is required; an empty list would make \
                 the policy linear",
            ));
        }
        if self.hidden_sizes.contains(&0) {
            return Err(AgentError::config("hidden layer widths must be positive"));
        }
        if !self.initial_log_std.is_finite()
            || !self.min_log_std.is_finite()
            || !self.max_log_std.is_finite()
        {
            return Err(AgentError::config(
                "log-standard-deviation values must be finite",
            ));
        }
        if self.min_log_std > self.max_log_std {
            return Err(AgentError::config(
                "min_log_std must be less than or equal to max_log_std",
            ));
        }
        if !(self.min_log_std..=self.max_log_std).contains(&self.initial_log_std) {
            return Err(AgentError::config(
                "initial_log_std must lie inside [min_log_std, max_log_std]",
            ));
        }
        Ok(())
    }

    /// Width of the last hidden layer.
    pub fn last_hidden_width(&self) -> usize {
        *self
            .hidden_sizes
            .last()
            .expect("AgentConfig::validate guarantees a non-empty hidden_sizes")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        AgentConfig::default().validate(17, 4).unwrap();
    }

    #[test]
    fn rejects_empty_hidden_layers() {
        let config = AgentConfig {
            hidden_sizes: vec![],
            ..AgentConfig::default()
        };
        assert!(config.validate(17, 4).is_err());
    }

    #[test]
    fn rejects_bad_log_std_range() {
        let config = AgentConfig {
            initial_log_std: 5.0,
            ..AgentConfig::default()
        };
        assert!(config.validate(17, 4).is_err());
    }
}
