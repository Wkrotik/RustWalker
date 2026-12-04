//! Environment configuration, validated once at construction.

use serde::{Deserialize, Serialize};

use rw_physics::PhysicsConfig;

use crate::error::EnvError;
use crate::reward::RewardConfig;

/// Complete environment configuration, normally loaded from TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvConfig {
    /// Physics configuration (humanoid, terrain, timestep).
    pub physics: PhysicsConfig,
    /// Reward weights and shaping parameters.
    pub reward: RewardConfig,
    /// Episode termination and time limit.
    pub episode: EpisodeConfig,
    /// Observation normalisation.
    pub observation: ObservationConfig,
    /// Optional initial-state randomness.
    pub reset_noise: ResetNoiseConfig,
    /// Seed used by the initial reset and recorded for reproducibility.
    pub seed: u64,
    /// Target forward velocity for this task, in m/s.
    pub target_velocity: f32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            physics: PhysicsConfig::default(),
            reward: RewardConfig::default(),
            episode: EpisodeConfig::default(),
            observation: ObservationConfig::default(),
            reset_noise: ResetNoiseConfig::default(),
            seed: 0,
            target_velocity: 0.0,
        }
    }
}

impl EnvConfig {
    pub fn validate(&self) -> Result<(), EnvError> {
        self.physics
            .validate()
            .map_err(|err| EnvError::InvalidConfig(format!("physics: {err}")))?;
        self.reward.validate()?;
        self.episode.validate()?;
        self.observation.validate()?;
        self.reset_noise.validate()?;
        if !self.target_velocity.is_finite() {
            return Err(EnvError::invalid("target_velocity must be finite"));
        }
        Ok(())
    }
}

/// Episode termination thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EpisodeConfig {
    /// Truncate the episode after this many control steps.
    pub max_steps: u64,
    /// Terminate when the absolute torso angle exceeds this value (rad).
    pub max_torso_tilt: f32,
    /// Terminate when the torso centre is lower than this height (m).
    pub min_torso_height: f32,
    /// Terminate on any non-foot ground contact. This prevents knee-walking
    /// or crawling policies from being rewarded as locomotion.
    pub terminate_on_body_contact: bool,
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        Self {
            max_steps: 1_000, // 20 s at 50 Hz
            max_torso_tilt: 1.1,
            min_torso_height: 0.55,
            terminate_on_body_contact: true,
        }
    }
}

impl EpisodeConfig {
    fn validate(&self) -> Result<(), EnvError> {
        if self.max_steps == 0 {
            return Err(EnvError::invalid("episode.max_steps must be positive"));
        }
        if !self.max_torso_tilt.is_finite() || self.max_torso_tilt <= 0.0 {
            return Err(EnvError::invalid(
                "episode.max_torso_tilt must be positive and finite",
            ));
        }
        if !self.min_torso_height.is_finite() || self.min_torso_height < 0.0 {
            return Err(EnvError::invalid(
                "episode.min_torso_height must be non-negative and finite",
            ));
        }
        Ok(())
    }
}

/// Observation scaling factors. Every scale must be positive and finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObservationConfig {
    pub torso_angle_scale: f32,
    pub angular_velocity_scale: f32,
    pub linear_velocity_scale: f32,
    pub joint_angle_scale: f32,
    pub joint_velocity_scale: f32,
    pub target_velocity_scale: f32,
    /// Symmetric clip applied to normalised continuous observations.
    pub clip: f32,
}

impl Default for ObservationConfig {
    fn default() -> Self {
        Self {
            torso_angle_scale: std::f32::consts::PI,
            angular_velocity_scale: 10.0,
            linear_velocity_scale: 5.0,
            joint_angle_scale: std::f32::consts::PI,
            joint_velocity_scale: 20.0,
            target_velocity_scale: 3.0,
            clip: 10.0,
        }
    }
}

impl ObservationConfig {
    fn validate(&self) -> Result<(), EnvError> {
        for (name, value) in [
            ("torso_angle_scale", self.torso_angle_scale),
            ("angular_velocity_scale", self.angular_velocity_scale),
            ("linear_velocity_scale", self.linear_velocity_scale),
            ("joint_angle_scale", self.joint_angle_scale),
            ("joint_velocity_scale", self.joint_velocity_scale),
            ("target_velocity_scale", self.target_velocity_scale),
            ("clip", self.clip),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(EnvError::invalid(format!(
                    "observation.{name} must be positive and finite"
                )));
            }
        }
        Ok(())
    }
}

/// Optional randomisation applied once at reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResetNoiseConfig {
    /// Uniform noise on each torso linear velocity component, in m/s. The
    /// sampled value is in `[-linear_velocity, +linear_velocity]`.
    pub linear_velocity: f32,
    /// Uniform noise on torso angular velocity, in rad/s.
    pub angular_velocity: f32,
}

impl Default for ResetNoiseConfig {
    fn default() -> Self {
        Self {
            linear_velocity: 0.0,
            angular_velocity: 0.0,
        }
    }
}

impl ResetNoiseConfig {
    fn validate(&self) -> Result<(), EnvError> {
        if !self.linear_velocity.is_finite() || self.linear_velocity < 0.0 {
            return Err(EnvError::invalid(
                "reset_noise.linear_velocity must be non-negative and finite",
            ));
        }
        if !self.angular_velocity.is_finite() || self.angular_velocity < 0.0 {
            return Err(EnvError::invalid(
                "reset_noise.angular_velocity must be non-negative and finite",
            ));
        }
        Ok(())
    }
}
