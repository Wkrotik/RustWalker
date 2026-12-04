//! Rollout storage and generalized advantage estimation.

use serde::{Deserialize, Serialize};

use crate::error::RlError;

/// One environment transition, including everything PPO needs to recompute
/// its probability under the current policy.
///
/// `bootstrap_value` is the critic's estimate for the observation *after* this
/// transition. It is ignored when `terminated` is true. For a time-limit
/// truncation it carries the value of the truncated observation, which allows
/// GAE to bootstrap without treating the reset as a real terminal state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    /// Environment that produced this transition. GAE never propagates across
    /// environment boundaries.
    pub env_id: usize,
    /// Observation at the start of the transition.
    pub observation: Vec<f32>,
    /// Pre-squash action sampled from the behavior policy.
    pub raw_action: Vec<f32>,
    /// Log probability of `raw_action` under the behavior policy, including
    /// the tanh correction.
    pub log_prob: f32,
    /// Behavior-policy value estimate for `observation`.
    pub value: f32,
    /// Reward received after applying the action.
    pub reward: f32,
    /// Whether the episode ended in a true terminal state (fall).
    pub terminated: bool,
    /// Whether the episode ended because of the time limit.
    pub truncated: bool,
    /// Value estimate for the next observation, or zero for a terminal state.
    pub bootstrap_value: f32,
}

impl Transition {
    /// Whether this transition ends the episode for bootstrapping purposes.
    pub fn is_done(&self) -> bool {
        self.terminated || self.truncated
    }

    /// Validate finite values and non-empty vectors.
    pub fn validate(&self) -> Result<(), RlError> {
        if self.observation.is_empty() {
            return Err(RlError::invalid("transition observation must not be empty"));
        }
        if self.raw_action.is_empty() {
            return Err(RlError::invalid("transition raw_action must not be empty"));
        }
        for (name, value) in [
            ("log_prob", self.log_prob),
            ("value", self.value),
            ("reward", self.reward),
            ("bootstrap_value", self.bootstrap_value),
        ] {
            if !value.is_finite() {
                return Err(RlError::invalid(format!(
                    "transition {name} must be finite"
                )));
            }
        }
        if self
            .observation
            .iter()
            .chain(self.raw_action.iter())
            .any(|value| !value.is_finite())
        {
            return Err(RlError::invalid(
                "transition vectors must contain only finite values",
            ));
        }
        Ok(())
    }
}

/// A contiguous rollout ready for GAE and PPO updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutBatch {
    /// Transitions in time order.
    pub transitions: Vec<Transition>,
}

impl RolloutBatch {
    /// Validate a non-empty rollout.
    pub fn new(transitions: Vec<Transition>) -> Result<Self, RlError> {
        let batch = Self { transitions };
        batch.validate()?;
        Ok(batch)
    }

    /// Number of transitions.
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    /// Whether the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Validate every transition and the batch-level shapes.
    pub fn validate(&self) -> Result<(), RlError> {
        if self.transitions.is_empty() {
            return Err(RlError::EmptyRollout);
        }
        let observation_dim = self.transitions[0].observation.len();
        let action_dim = self.transitions[0].raw_action.len();
        for transition in &self.transitions {
            transition.validate()?;
            if transition.observation.len() != observation_dim {
                return Err(RlError::invalid(
                    "all transitions must have the same observation dimension",
                ));
            }
            if transition.raw_action.len() != action_dim {
                return Err(RlError::invalid(
                    "all transitions must have the same action dimension",
                ));
            }
        }
        Ok(())
    }

    /// Validate against a concrete agent's input/output dimensions.
    pub fn validate_for(&self, observation_dim: usize, action_dim: usize) -> Result<(), RlError> {
        self.validate()?;
        if self.transitions[0].observation.len() != observation_dim {
            return Err(RlError::invalid(format!(
                "rollout observation dimension {} does not match agent dimension {observation_dim}",
                self.transitions[0].observation.len()
            )));
        }
        if self.transitions[0].raw_action.len() != action_dim {
            return Err(RlError::invalid(format!(
                "rollout action dimension {} does not match agent dimension {action_dim}",
                self.transitions[0].raw_action.len()
            )));
        }
        Ok(())
    }

    /// Compute GAE advantages and returns with the configured discount factors.
    pub fn gae(&self, gamma: f32, lambda: f32) -> GaeResult {
        compute_gae(&self.transitions, gamma, lambda)
    }
}

/// Advantages and discounted returns, both in time order.
#[derive(Debug, Clone, PartialEq)]
pub struct GaeResult {
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}

/// Generalized Advantage Estimation.
///
/// For transition `t`, let `done_t = terminated_t || truncated_t`. Then
///
/// ```text
/// δ_t = r_t + γ * b_t - V(s_t)              b_t = 0 if terminated_t
///         (b_t is the bootstrap value otherwise; for truncation it is V(s_{t+1}))
/// A_t = δ_t + γ λ (1 - done_t) A_{t+1}
/// R_t = A_t + V(s_t)
/// ```
///
/// The `(1 - done_t)` factor prevents advantages from leaking across an
/// episode reset. A truncated transition still bootstraps from its next-state
/// value, which is why `bootstrap_value` is stored separately.
pub fn compute_gae(transitions: &[Transition], gamma: f32, lambda: f32) -> GaeResult {
    assert!((0.0..=1.0).contains(&gamma), "gamma must lie in [0, 1]");
    assert!((0.0..=1.0).contains(&lambda), "lambda must lie in [0, 1]");
    let mut advantages = vec![0.0; transitions.len()];
    let mut returns = vec![0.0; transitions.len()];
    let mut next_advantage = 0.0f32;

    for index in (0..transitions.len()).rev() {
        let transition = &transitions[index];
        let bootstrap = if transition.terminated {
            0.0
        } else {
            transition.bootstrap_value
        };
        let delta = transition.reward + gamma * bootstrap - transition.value;
        let continue_discount = if transition.is_done() {
            0.0
        } else {
            gamma * lambda
        };
        let advantage = delta + continue_discount * next_advantage;
        advantages[index] = advantage;
        returns[index] = advantage + transition.value;
        next_advantage = advantage;
    }

    GaeResult {
        advantages,
        returns,
    }
}

/// Standardize advantages in place using the population standard deviation.
/// A near-constant advantage vector is centered to zero rather than divided by
/// a tiny denominator.
pub fn normalize_advantages(advantages: &mut [f32]) {
    if advantages.is_empty() {
        return;
    }
    let count = advantages.len() as f64;
    let mean = advantages.iter().map(|&value| value as f64).sum::<f64>() / count;
    let variance = advantages
        .iter()
        .map(|&value| {
            let centered = value as f64 - mean;
            centered * centered
        })
        .sum::<f64>()
        / count;
    let std = variance.sqrt();
    if std < 1e-8 {
        advantages.fill(0.0);
        return;
    }
    for value in advantages {
        *value = ((*value as f64 - mean) / std) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transition(
        value: f32,
        reward: f32,
        bootstrap_value: f32,
        terminated: bool,
        truncated: bool,
    ) -> Transition {
        Transition {
            env_id: 0,
            observation: vec![0.0; 2],
            raw_action: vec![0.0; 2],
            log_prob: 0.0,
            value,
            reward,
            terminated,
            truncated,
            bootstrap_value,
        }
    }

    #[test]
    fn single_step_gae() {
        let transitions = vec![transition(0.5, 1.0, 0.0, false, false)];
        let result = compute_gae(&transitions, 0.9, 0.95);
        assert!((result.advantages[0] - 0.5).abs() < 1e-6);
        assert!((result.returns[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn multi_step_gae_uses_next_value() {
        // t=1: bootstrap 0.0, value 0.6, reward 1 -> delta 0.4, A=0.4
        // t=0: bootstrap 0.6, value 0.5, reward 1 -> delta 1.04
        //      A = 1.04 + 0.9*0.95*0.4 = 1.382
        let transitions = vec![
            transition(0.5, 1.0, 0.6, false, false),
            transition(0.6, 1.0, 0.0, false, false),
        ];
        let result = compute_gae(&transitions, 0.9, 0.95);
        assert!((result.advantages[1] - 0.4).abs() < 1e-6);
        assert!((result.advantages[0] - 1.382).abs() < 1e-5);
        assert!((result.returns[0] - 1.882).abs() < 1e-5);
        assert!((result.returns[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn terminal_transition_does_not_bootstrap_or_leak() {
        let transitions = vec![
            transition(0.5, 1.0, 0.6, false, false),
            transition(0.6, -1.0, 100.0, true, false),
        ];
        let result = compute_gae(&transitions, 0.9, 0.95);
        // t=1 ignores bootstrap: delta = -1 - 0.6 = -1.6
        assert!((result.advantages[1] + 1.6).abs() < 1e-5);
        // t=0 bootstraps V(s1)=0.6 -> delta = 1 + 0.9*0.6 - 0.5 = 1.04.
        // A0 also includes gamma*lambda*A1 = 0.855 * (-1.6); the done flag at
        // t=1 stops propagation beyond t=1, not the contribution of A1 to A0.
        assert!((result.advantages[0] + 0.328).abs() < 1e-5);
    }

    #[test]
    fn truncated_transition_bootstraps_without_leaking_advantage() {
        let transitions = vec![
            transition(0.5, 1.0, 0.6, false, false),
            transition(0.6, 1.0, 2.0, false, true),
        ];
        let result = compute_gae(&transitions, 0.9, 0.95);
        // t=1: delta = 1 + 0.9*2 - 0.6 = 2.2; no next advantage propagation.
        assert!((result.advantages[1] - 2.2).abs() < 1e-5);
        // t=0: delta = 1 + 0.9*0.6 - 0.5 = 1.04; then + 0.855 * 2.2? No:
        // t=1 is done, so A1 does not propagate through t=0's (1-done0) factor;
        // done0 is false, but next_advantage = A1. The formula does propagate
        // from the following transition even if that transition is truncated.
        // The truncation flag only stops propagation from t=1 to t=2.
        assert!((result.advantages[0] - 2.921).abs() < 1e-5);
    }

    #[test]
    fn normalization_has_zero_mean_unit_variance() {
        let mut advantages = vec![1.0, 2.0, 3.0, 4.0];
        normalize_advantages(&mut advantages);
        let mean = advantages.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        let variance = advantages.iter().map(|value| value * value).sum::<f32>() / 4.0;
        assert!((variance - 1.0).abs() < 1e-5);
    }

    #[test]
    fn constant_advantages_become_zero() {
        let mut advantages = vec![2.0, 2.0, 2.0];
        normalize_advantages(&mut advantages);
        assert_eq!(advantages, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn empty_rollout_is_rejected() {
        assert!(RolloutBatch::new(vec![]).is_err());
    }
}
