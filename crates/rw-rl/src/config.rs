//! PPO configuration.

use serde::{Deserialize, Serialize};

use crate::error::RlError;

/// Hyperparameters for Proximal Policy Optimization.
///
/// Defaults follow the original PPO paper's common Atari/MuJoCo settings,
/// except for the smaller learning rate and gradient norm used for the
/// low-dimensional humanoid task. They are starting points, not claims of
/// optimality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PpoConfig {
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Discount factor.
    pub gamma: f32,
    /// GAE bias/variance trade-off.
    pub gae_lambda: f32,
    /// PPO ratio clip range.
    pub clip_range: f32,
    /// Entropy bonus coefficient.
    pub entropy_coef: f32,
    /// Value loss coefficient.
    pub value_coef: f32,
    /// Global gradient-norm clip applied by Adam.
    pub max_grad_norm: f32,
    /// Number of passes over each rollout.
    pub epochs: usize,
    /// Minibatch size.
    pub minibatch_size: usize,
    /// Whether to standardize advantages over the full rollout.
    pub normalize_advantages: bool,
    /// Seed for minibatch shuffling; keeps updates reproducible.
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            entropy_coef: 0.01,
            value_coef: 0.5,
            max_grad_norm: 0.5,
            epochs: 4,
            minibatch_size: 64,
            normalize_advantages: true,
            seed: 0,
        }
    }
}

impl PpoConfig {
    /// Validate all hyperparameters.
    pub fn validate(&self) -> Result<(), RlError> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(RlError::config("learning_rate must be finite and positive"));
        }
        if !self.gamma.is_finite() || !(0.0..=1.0).contains(&self.gamma) {
            return Err(RlError::config("gamma must lie in [0, 1]"));
        }
        if !self.gae_lambda.is_finite() || !(0.0..=1.0).contains(&self.gae_lambda) {
            return Err(RlError::config("gae_lambda must lie in [0, 1]"));
        }
        if !self.clip_range.is_finite() || self.clip_range <= 0.0 {
            return Err(RlError::config("clip_range must be finite and positive"));
        }
        if !self.entropy_coef.is_finite() || self.entropy_coef < 0.0 {
            return Err(RlError::config(
                "entropy_coef must be finite and non-negative",
            ));
        }
        if !self.value_coef.is_finite() || self.value_coef < 0.0 {
            return Err(RlError::config(
                "value_coef must be finite and non-negative",
            ));
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            return Err(RlError::config("max_grad_norm must be finite and positive"));
        }
        if self.epochs == 0 {
            return Err(RlError::config("epochs must be positive"));
        }
        if self.minibatch_size == 0 {
            return Err(RlError::config("minibatch_size must be positive"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        PpoConfig::default().validate().unwrap();
    }

    #[test]
    fn rejects_bad_clip() {
        let config = PpoConfig {
            clip_range: 0.0,
            ..PpoConfig::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_zero_minibatch() {
        let config = PpoConfig {
            minibatch_size: 0,
            ..PpoConfig::default()
        };
        assert!(config.validate().is_err());
    }
}
