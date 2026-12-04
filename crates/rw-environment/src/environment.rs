//! Episode management and the environment interface.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use rw_physics::{EnergyMetrics, JointId, RobotState, Simulation};

use crate::config::EnvConfig;
use crate::error::EnvError;
use crate::observation::{ACTION_DIM, OBSERVATION_DIM, Observation, build_observation};
use crate::reward::RewardBreakdown;

/// Why an episode ended before its time limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminationReason {
    /// Physics produced a non-finite value.
    NonFiniteState,
    /// A non-foot body part touched the ground.
    BodyContact,
    /// Torso centre fell below the configured minimum height.
    LowTorso,
    /// Torso tilted beyond the configured limit.
    ExcessiveTilt,
}

/// One environment transition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub observation: Observation,
    pub reward: f32,
    /// True for a terminal condition (fall-like), not for truncation.
    pub terminated: bool,
    /// True when the time limit was reached without a terminal condition.
    pub truncated: bool,
    pub info: StepInfo,
}

/// Diagnostics for logging, debugging, and evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepInfo {
    pub state: RobotState,
    pub energy: EnergyMetrics,
    pub reward: RewardBreakdown,
    /// Normalised action after clamping/NaN repair.
    pub applied_action: [f32; ACTION_DIM],
    /// Torques actually commanded, in N*m.
    pub torques: [f32; JointId::COUNT],
    pub episode_step: u64,
    pub episode_return: f32,
    /// Torso displacement from the spawn position, in metres.
    pub distance: f32,
    pub target_velocity: f32,
    pub termination_reason: Option<TerminationReason>,
}

/// A single humanoid environment.
pub struct Environment {
    config: EnvConfig,
    sim: Simulation,
    seed: u64,
    episode_steps: u64,
    episode_return: f32,
    previous_x: f32,
    spawn_x: f32,
    height_scale: f32,
    observation: Observation,
    done: bool,
}

impl Environment {
    /// Construct and reset an environment using `config.seed`.
    pub fn new(config: EnvConfig) -> Result<Self, EnvError> {
        config.validate()?;
        let sim = Simulation::new(config.physics.clone())?;
        let height_scale = config.physics.humanoid.leg_reach().max(1e-3);
        let spawn_x = sim.humanoid.spawn.pelvis[0];
        let seed = config.seed;

        let mut env = Self {
            config,
            sim,
            seed,
            episode_steps: 0,
            episode_return: 0.0,
            previous_x: spawn_x,
            spawn_x,
            height_scale,
            observation: [0.0; OBSERVATION_DIM],
            done: true,
        };
        env.reset(seed);
        Ok(env)
    }

    /// Reset the episode. The seed controls optional initial-state noise and is
    /// recorded for reproducibility.
    pub fn reset(&mut self, seed: u64) -> Observation {
        self.seed = seed;
        self.sim
            .reset()
            .expect("validated configuration must remain valid across resets");

        let noise = &self.config.reset_noise;
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let (linear_x, linear_y) = if noise.linear_velocity > 0.0 {
            (
                rng.random_range(-noise.linear_velocity..=noise.linear_velocity),
                rng.random_range(-noise.linear_velocity..=noise.linear_velocity),
            )
        } else {
            (0.0, 0.0)
        };
        let angular = if noise.angular_velocity > 0.0 {
            rng.random_range(-noise.angular_velocity..=noise.angular_velocity)
        } else {
            0.0
        };
        self.sim.set_torso_velocity([linear_x, linear_y], angular);

        let state = self.sim.measure();
        self.spawn_x = self.sim.humanoid.spawn.pelvis[0];
        self.previous_x = state.torso_position[0];
        self.episode_steps = 0;
        self.episode_return = 0.0;
        self.done = false;
        self.observation = build_observation(
            &state,
            self.config.target_velocity,
            self.height_scale,
            &self.config.observation,
        );
        self.observation
    }

    /// Advance one control step.
    ///
    /// # Panics
    ///
    /// Panics if called after `terminated` or `truncated`; call [`reset`](Self::reset)
    /// first. Training loops should always check `StepResult::terminated` and
    /// `StepResult::truncated`.
    pub fn step(&mut self, action: &[f32; ACTION_DIM]) -> StepResult {
        assert!(
            !self.done,
            "Environment::step called after the episode ended; call reset first"
        );

        let physics_step = self.sim.step(action);
        self.episode_steps += 1;

        let reason = self.termination_reason(&physics_step.state);
        let terminated = reason.is_some();
        let truncated = !terminated && self.episode_steps >= self.config.episode.max_steps;

        let reward = self.config.reward.compute(
            &physics_step.state,
            self.previous_x,
            self.config.target_velocity,
            &physics_step.torques,
            terminated,
            physics_step.dt,
        );

        self.episode_return += reward.total;
        self.previous_x = physics_step.state.torso_position[0];
        self.observation = build_observation(
            &physics_step.state,
            self.config.target_velocity,
            self.height_scale,
            &self.config.observation,
        );
        self.done = terminated || truncated;

        let info = StepInfo {
            state: physics_step.state,
            energy: physics_step.energy,
            reward,
            applied_action: physics_step.actions,
            torques: physics_step.torques,
            episode_step: self.episode_steps,
            episode_return: self.episode_return,
            distance: physics_step.state.torso_position[0] - self.spawn_x,
            target_velocity: self.config.target_velocity,
            termination_reason: reason,
        };

        StepResult {
            observation: self.observation,
            reward: reward.total,
            terminated,
            truncated,
            info,
        }
    }

    fn termination_reason(&self, state: &RobotState) -> Option<TerminationReason> {
        if !state.is_finite() {
            return Some(TerminationReason::NonFiniteState);
        }
        if self.config.episode.terminate_on_body_contact && state.contacts.body {
            return Some(TerminationReason::BodyContact);
        }
        if state.torso_height < self.config.episode.min_torso_height {
            return Some(TerminationReason::LowTorso);
        }
        if state.torso_angle.abs() > self.config.episode.max_torso_tilt {
            return Some(TerminationReason::ExcessiveTilt);
        }
        None
    }

    /// Current observation without stepping.
    pub fn observation(&self) -> Observation {
        self.observation
    }

    /// The last physics step's state.
    pub fn measure(&self) -> RobotState {
        self.sim.measure()
    }

    pub fn config(&self) -> &EnvConfig {
        &self.config
    }

    pub fn simulation(&self) -> &Simulation {
        &self.sim
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn episode_steps(&self) -> u64 {
        self.episode_steps
    }

    pub fn episode_return(&self) -> f32 {
        self.episode_return
    }

    pub fn target_velocity(&self) -> f32 {
        self.config.target_velocity
    }

    /// Change the target velocity between episodes (used by curriculum code).
    pub fn set_target_velocity(&mut self, target_velocity: f32) {
        assert!(
            target_velocity.is_finite(),
            "target velocity must be finite"
        );
        self.config.target_velocity = target_velocity;
        self.observation[16] = (target_velocity / self.config.observation.target_velocity_scale)
            .clamp(-self.config.observation.clip, self.config.observation.clip);
    }
}
