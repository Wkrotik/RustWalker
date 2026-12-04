//! Policies used for evaluation, including honest non-learned baselines.

use rand::RngExt;
use rand_chacha::ChaCha12Rng;

use rw_agent::Agent;
use rw_environment::ACTION_DIM;

/// A source of bounded joint-torque actions.
///
/// Implementations receive the exact observation the environment exposes and
/// return actions in `[-1, 1]` in `JointId` order (left hip, left knee, right
/// hip, right knee).
pub trait Policy: Send {
    fn name(&self) -> &str;
    fn act(&mut self, observation: &[f32], rng: &mut ChaCha12Rng) -> [f32; ACTION_DIM];
}

/// Uniform random joint control. This is a baseline, never a walking policy.
pub struct RandomPolicy {
    label: &'static str,
}

impl RandomPolicy {
    pub fn new() -> Self {
        Self { label: "random" }
    }
}

impl Default for RandomPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for RandomPolicy {
    fn name(&self) -> &str {
        self.label
    }

    fn act(&mut self, _observation: &[f32], rng: &mut ChaCha12Rng) -> [f32; ACTION_DIM] {
        std::array::from_fn(|_| rng.random_range(-1.0..=1.0))
    }
}

/// Deterministic hand-written feedback controller.
///
/// For near-zero targets it tries to stand: hips level, knees slightly bent,
/// with torso-angle/rate feedback added to both hip commands. For positive
/// targets it adds a fixed-frequency alternating hip swing and knee lift.
/// This is explicitly a manual baseline, not a learned gait, and its measured
/// performance is reported as such.
pub struct ManualPolicy {
    label: &'static str,
    target_velocity: f32,
    control_dt: f32,
    phase: f32,
    frequency_hz: f32,
}

impl ManualPolicy {
    pub fn new(target_velocity: f32, control_dt: f32) -> Self {
        Self {
            label: "manual",
            target_velocity,
            control_dt,
            phase: 0.0,
            frequency_hz: 1.1,
        }
    }
}

impl Policy for ManualPolicy {
    fn name(&self) -> &str {
        self.label
    }

    fn act(&mut self, observation: &[f32], _rng: &mut ChaCha12Rng) -> [f32; ACTION_DIM] {
        let pi = std::f32::consts::PI;
        let torso_angle = observation[0] * pi;
        let torso_rate = observation[1] * 10.0;
        let hip_left = observation[4] * pi;
        let knee_left = observation[5] * pi;
        let hip_right = observation[6] * pi;
        let knee_right = observation[7] * pi;
        let hip_left_rate = observation[8] * 20.0;
        let knee_left_rate = observation[9] * 20.0;
        let hip_right_rate = observation[10] * 20.0;
        let knee_right_rate = observation[11] * 20.0;

        // Negative torso angle (leaning backward) requires positive hip torque
        // to bring the legs forward under the centre of mass; angular-rate
        // feedback damps the correction.
        let balance = -(2.2 * torso_angle + 0.22 * torso_rate);

        let (hip_left_target, hip_right_target, knee_left_target, knee_right_target) =
            if self.target_velocity.abs() < 0.1 {
                (0.0, 0.0, -0.12, -0.12)
            } else {
                self.phase = (self.phase + 2.0 * pi * self.frequency_hz * self.control_dt)
                    .rem_euclid(2.0 * pi);
                let swing = self.phase.sin();
                (
                    0.38 * swing,
                    -0.38 * swing,
                    -0.22 - 0.18 * swing.max(0.0),
                    -0.22 + 0.18 * swing.min(0.0),
                )
            };

        // Simple PD control in normalised torque units. The gains are in
        // radians^-1; they are intentionally modest and identical on both legs.
        let hip_gain = 2.8;
        let knee_gain = 2.4;
        let damping = 0.12;

        [
            clamp(hip_gain * (hip_left_target - hip_left) - damping * hip_left_rate + balance),
            clamp(
                knee_gain * (knee_left_target - knee_left) - damping * knee_left_rate
                    + 0.4 * balance,
            ),
            clamp(hip_gain * (hip_right_target - hip_right) - damping * hip_right_rate + balance),
            clamp(
                knee_gain * (knee_right_target - knee_right) - damping * knee_right_rate
                    + 0.4 * balance,
            ),
        ]
    }
}

/// Wrapper around a trained Burn actor-critic.
pub struct AgentPolicy {
    label: &'static str,
    agent: Agent,
}

impl AgentPolicy {
    pub fn new(agent: Agent) -> Self {
        Self {
            label: "ppo",
            agent,
        }
    }

    pub fn agent(&self) -> &Agent {
        &self.agent
    }
}

impl Policy for AgentPolicy {
    fn name(&self) -> &str {
        self.label
    }

    fn act(&mut self, observation: &[f32], rng: &mut ChaCha12Rng) -> [f32; ACTION_DIM] {
        let action = self.agent.act(observation, rng);
        action
            .actions
            .try_into()
            .expect("agent action dimension is ACTION_DIM")
    }
}

fn clamp(value: f32) -> f32 {
    value.clamp(-1.0, 1.0)
}
