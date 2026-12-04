//! Evaluation request and terrain scenario configuration.

use serde::{Deserialize, Serialize};

use crate::error::EvaluationError;

/// One evaluation scenario. The base environment comes from an experiment
/// file; a scenario may override its terrain friction to test generalization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    /// Ground friction override. `None` keeps the experiment's value.
    pub friction: Option<f32>,
    /// Target velocity override. `None` keeps the experiment's value.
    pub target_velocity: Option<f32>,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            name: "nominal".to_string(),
            friction: None,
            target_velocity: None,
        }
    }
}

impl Scenario {
    pub fn validate(&self) -> Result<(), EvaluationError> {
        if self.name.trim().is_empty() {
            return Err(EvaluationError::invalid("scenario.name must not be empty"));
        }
        if let Some(friction) = self.friction
            && (!friction.is_finite() || friction < 0.0)
        {
            return Err(EvaluationError::invalid(
                "scenario.friction must be finite and non-negative",
            ));
        }
        if let Some(target) = self.target_velocity
            && !target.is_finite()
        {
            return Err(EvaluationError::invalid(
                "scenario.target_velocity must be finite",
            ));
        }
        Ok(())
    }

    /// The conventional unseen-terrain suite used by the CLI: the training
    /// friction plus lower and higher friction variants. This is deliberately
    /// modest until slopes/roughness are introduced.
    pub fn friction_suite(training_friction: f32) -> Vec<Self> {
        vec![
            Self {
                name: "nominal".to_string(),
                friction: Some(training_friction),
                target_velocity: None,
            },
            Self {
                name: "low_friction".to_string(),
                friction: Some((training_friction * 0.6).max(0.05)),
                target_velocity: None,
            },
            Self {
                name: "high_friction".to_string(),
                friction: Some(training_friction * 1.3),
                target_velocity: None,
            },
        ]
    }
}

/// Episode count and seed for one evaluation invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EvaluationConfig {
    pub episodes: usize,
    pub seed: u64,
    /// Optional override for the environment's time limit.
    pub max_steps: Option<u64>,
}

impl Default for EvaluationConfig {
    fn default() -> Self {
        Self {
            episodes: 20,
            seed: 10_000,
            max_steps: None,
        }
    }
}

impl EvaluationConfig {
    pub fn validate(&self) -> Result<(), EvaluationError> {
        if self.episodes == 0 {
            return Err(EvaluationError::invalid("episodes must be positive"));
        }
        if let Some(max_steps) = self.max_steps
            && max_steps == 0
        {
            return Err(EvaluationError::invalid("max_steps must be positive"));
        }
        Ok(())
    }
}
