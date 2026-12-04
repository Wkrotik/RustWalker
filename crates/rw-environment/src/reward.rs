//! Configurable reward function.
//!
//! # Formula
//!
//! For each control step of duration `dt`:
//!
//! ```text
//! forward     =  w_forward  * clip(dx/dt, -v_cap, +v_cap) * dt
//! tracking    = -w_velocity * (v_x - v_target)^2 * dt
//! stability   = -w_stability * max(0, |theta| - theta_dead)^2 * dt
//! angular     = -w_angular * omega^2 * dt
//! energy      = -w_energy * mean_i(tau_i^2) * dt
//! survival    =  w_survival * dt                (0 on a terminal step)
//! fall        = -w_fall                          (terminal step only)
//! total       = sum of the components above
//! ```
//!
//! * `dx/dt` is the measured torso displacement rate, not the body velocity
//!   estimate; it therefore accounts for contacts and collisions.
//! * `v_x` is the torso horizontal velocity. Tracking a target speed uses the
//!   squared error, so overshooting is penalised as well as undershooting.
//! * Torque is in newton-metres, which is why the default energy weight is
//!   small. The energy term is a smooth effort cost, not an attempt to model
//!   motor electrical losses.
//! * The fall penalty is one-time and is applied for every terminal condition
//!   (fall, low torso, excessive tilt, non-finite state), not for truncation.
//!
//! Weights are configurable because the relative importance of speed, balance,
//! and effort is task-dependent. A policy can exploit a badly weighted reward
//! (for example by hopping), so reward diagnostics are exposed per step.

use serde::{Deserialize, Serialize};

use rw_physics::{JointId, RobotState};

use crate::error::EnvError;

/// Reward weights and shaping parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RewardConfig {
    /// Reward per metre of forward torso displacement.
    pub forward_progress: f32,
    /// Penalty per (m/s)^2 of target-velocity error per second.
    pub velocity_tracking: f32,
    /// Penalty per rad^2 of torso tilt beyond the dead zone, per second.
    pub torso_stability: f32,
    /// Penalty per (rad/s)^2 of torso angular velocity, per second.
    pub torso_angular_velocity: f32,
    /// Penalty per N^2*m^2 of mean squared joint torque, per second.
    pub energy: f32,
    /// Reward per second of survival.
    pub survival: f32,
    /// One-time penalty applied on a terminal transition.
    pub fall: f32,
    /// Tilt magnitude (rad) that is not penalised.
    pub tilt_deadzone: f32,
    /// Clamp on the measured forward speed used by the progress term, m/s.
    /// This limits the reward obtainable from a single high-speed collision.
    pub max_forward_speed: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            forward_progress: 1.0,
            velocity_tracking: 0.5,
            torso_stability: 1.0,
            torso_angular_velocity: 0.05,
            energy: 2.0e-4,
            survival: 0.5,
            fall: 5.0,
            tilt_deadzone: 0.15,
            max_forward_speed: 4.0,
        }
    }
}

impl RewardConfig {
    pub fn validate(&self) -> Result<(), EnvError> {
        for (name, value) in [
            ("forward_progress", self.forward_progress),
            ("velocity_tracking", self.velocity_tracking),
            ("torso_stability", self.torso_stability),
            ("torso_angular_velocity", self.torso_angular_velocity),
            ("energy", self.energy),
            ("survival", self.survival),
            ("fall", self.fall),
            ("tilt_deadzone", self.tilt_deadzone),
            ("max_forward_speed", self.max_forward_speed),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(EnvError::invalid(format!(
                    "reward.{name} must be non-negative and finite"
                )));
            }
        }
        if self.max_forward_speed <= 0.0 {
            return Err(EnvError::invalid(
                "reward.max_forward_speed must be positive",
            ));
        }
        Ok(())
    }

    /// Compute the reward and its diagnostics for one transition.
    ///
    /// `previous_x` is the torso horizontal position *before* the action was
    /// applied. `terminated` must be true only for a terminal (fall-like)
    /// transition, never for a time-limit truncation.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        &self,
        state: &RobotState,
        previous_x: f32,
        target_velocity: f32,
        torques: &[f32; JointId::COUNT],
        terminated: bool,
        dt: f32,
    ) -> RewardBreakdown {
        let measured_forward_speed = if dt > 0.0 {
            (state.torso_position[0] - previous_x) / dt
        } else {
            0.0
        };
        let capped_forward_speed =
            measured_forward_speed.clamp(-self.max_forward_speed, self.max_forward_speed);

        let forward_progress = self.forward_progress * capped_forward_speed * dt;

        let velocity_error = state.forward_velocity() - target_velocity;
        let velocity_tracking = -self.velocity_tracking * velocity_error * velocity_error * dt;

        let excess_tilt = (state.torso_angle.abs() - self.tilt_deadzone).max(0.0);
        let torso_stability = -self.torso_stability * excess_tilt * excess_tilt * dt;

        let angular_velocity = state.torso_angular_velocity;
        let torso_angular_velocity =
            -self.torso_angular_velocity * angular_velocity * angular_velocity * dt;

        let mean_squared_torque =
            torques.iter().map(|torque| torque * torque).sum::<f32>() / JointId::COUNT as f32;
        let energy = -self.energy * mean_squared_torque * dt;

        let survival = if terminated { 0.0 } else { self.survival * dt };
        let fall = if terminated { -self.fall } else { 0.0 };

        let total = forward_progress
            + velocity_tracking
            + torso_stability
            + torso_angular_velocity
            + energy
            + survival
            + fall;

        RewardBreakdown {
            forward_progress,
            velocity_tracking,
            torso_stability,
            torso_angular_velocity,
            energy,
            survival,
            fall,
            total,
        }
    }
}

/// Per-step reward diagnostics. `total` is the sum of the other fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RewardBreakdown {
    pub forward_progress: f32,
    pub velocity_tracking: f32,
    pub torso_stability: f32,
    pub torso_angular_velocity: f32,
    pub energy: f32,
    pub survival: f32,
    pub fall: f32,
    pub total: f32,
}

impl RewardBreakdown {
    /// Sum of all diagnostic components (not including `total` itself).
    pub fn component_sum(&self) -> f32 {
        self.forward_progress
            + self.velocity_tracking
            + self.torso_stability
            + self.torso_angular_velocity
            + self.energy
            + self.survival
            + self.fall
    }
}
