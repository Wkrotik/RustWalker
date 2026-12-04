//! Observation construction and exact ordering.

use rw_physics::{JointId, RobotState};

use crate::config::ObservationConfig;

/// Number of continuous values produced by the environment.
pub const OBSERVATION_DIM: usize = 17;
/// Number of normalized joint torques accepted by the environment.
pub const ACTION_DIM: usize = JointId::COUNT;

/// Fixed-size observation vector.
pub type Observation = [f32; OBSERVATION_DIM];

/// Build the observation vector from a physics state.
///
/// See the crate-level documentation for the exact ordering and scaling.
pub fn build_observation(
    state: &RobotState,
    target_velocity: f32,
    height_scale: f32,
    config: &ObservationConfig,
) -> Observation {
    let clip = |value: f32| value.clamp(-config.clip, config.clip);
    let mut observation = [0.0; OBSERVATION_DIM];

    observation[0] = clip(state.torso_angle / config.torso_angle_scale);
    observation[1] = clip(state.torso_angular_velocity / config.angular_velocity_scale);
    observation[2] = clip(state.torso_linear_velocity[0] / config.linear_velocity_scale);
    observation[3] = clip(state.torso_linear_velocity[1] / config.linear_velocity_scale);

    for (index, angle) in state.joint_angles.iter().enumerate() {
        observation[4 + index] = clip(angle / config.joint_angle_scale);
    }
    for (index, velocity) in state.joint_velocities.iter().enumerate() {
        observation[8 + index] = clip(velocity / config.joint_velocity_scale);
    }

    observation[12] = if state.contacts.left_foot { 1.0 } else { 0.0 };
    observation[13] = if state.contacts.right_foot { 1.0 } else { 0.0 };
    observation[14] = if state.contacts.body { 1.0 } else { 0.0 };

    observation[15] = clip(state.torso_height / height_scale);
    observation[16] = clip(target_velocity / config.target_velocity_scale);

    observation
}
