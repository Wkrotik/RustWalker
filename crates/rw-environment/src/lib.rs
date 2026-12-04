//! RustWalker reinforcement-learning environment.
//!
//! The environment is a thin, explicit layer over [`rw_physics::Simulation`]:
//! it defines the observation vector, normalisation, reward, and episode
//! termination, and it owns the episode bookkeeping needed for training.
//!
//! # Observation vector (17 dimensions, stable order)
//!
//! | index | quantity                    | normalisation                  |
//! |-------|-----------------------------|--------------------------------|
//! | 0     | torso angle                 | / `torso_angle_scale` (pi)     |
//! | 1     | torso angular velocity      | / `angular_velocity_scale`     |
//! | 2     | torso horizontal velocity   | / `linear_velocity_scale`      |
//! | 3     | torso vertical velocity     | / `linear_velocity_scale`      |
//! | 4     | left hip angle              | / `joint_angle_scale` (pi)     |
//! | 5     | left knee angle             | / `joint_angle_scale`          |
//! | 6     | right hip angle             | / `joint_angle_scale`          |
//! | 7     | right knee angle            | / `joint_angle_scale`          |
//! | 8     | left hip angular velocity   | / `joint_velocity_scale`       |
//! | 9     | left knee angular velocity  | / `joint_velocity_scale`       |
//! | 10    | right hip angular velocity  | / `joint_velocity_scale`       |
//! | 11    | right knee angular velocity | / `joint_velocity_scale`       |
//! | 12    | left foot ground contact    | 0 or 1                         |
//! | 13    | right foot ground contact   | 0 or 1                         |
//! | 14    | non-foot body contact       | 0 or 1                         |
//! | 15    | torso height above ground   | / humanoid leg reach           |
//! | 16    | target walking velocity     | / `target_velocity_scale`      |
//!
//! Indices 0-11 and 15-16 are clipped to `[-observation.clip, observation.clip]`
//! after normalisation. Contacts are never clipped.
//!
//! # Action vector (4 dimensions)
//!
//! Normalised torques in `[-1, 1]`, ordered left hip, left knee, right hip,
//! right knee. The physics layer clamps and repairs non-finite values.

pub mod config;
pub mod environment;
pub mod error;
pub mod observation;
pub mod reward;

pub use config::{EnvConfig, EpisodeConfig, ObservationConfig, ResetNoiseConfig};
pub use environment::{Environment, StepInfo, StepResult, TerminationReason};
pub use error::EnvError;
pub use observation::{ACTION_DIM, OBSERVATION_DIM, Observation, build_observation};
pub use reward::{RewardBreakdown, RewardConfig};
