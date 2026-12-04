//! Integration tests for the RL environment.

use rw_environment::{
    ACTION_DIM, EnvConfig, Environment, OBSERVATION_DIM, ObservationConfig, RewardConfig,
    TerminationReason, build_observation,
};
use rw_physics::{GroundContacts, JointId, RobotState};

fn balance_config() -> EnvConfig {
    let text = include_str!("../../../experiments/balance.toml");
    toml::from_str(text).expect("checked-in balance config must parse")
}

fn sample_state(x: f32, vx: f32, angle: f32, angular_velocity: f32) -> RobotState {
    RobotState {
        torso_position: [x, 1.2],
        torso_angle: angle,
        torso_linear_velocity: [vx, 0.0],
        torso_angular_velocity: angular_velocity,
        torso_height: 1.2,
        joint_angles: [0.0; JointId::COUNT],
        joint_velocities: [0.0; JointId::COUNT],
        contacts: GroundContacts::default(),
    }
}

#[test]
fn checked_in_balance_config_builds() {
    let config = balance_config();
    config.validate().expect("balance config must validate");
    let env = Environment::new(config).expect("balance config must build an environment");
    assert_eq!(env.observation().len(), OBSERVATION_DIM);
}

#[test]
fn observation_has_documented_order_and_normalisation() {
    let mut config = balance_config();
    config.target_velocity = 1.5;
    let env = Environment::new(config.clone()).expect("valid environment");
    let state = env.measure();
    let observation = env.observation();

    assert_eq!(observation.len(), 17);
    assert!(
        (observation[0] - state.torso_angle / config.observation.torso_angle_scale).abs() < 1e-6
    );
    assert!(
        (observation[1] - state.torso_angular_velocity / config.observation.angular_velocity_scale)
            .abs()
            < 1e-6
    );
    assert!(
        (observation[2]
            - state.torso_linear_velocity[0] / config.observation.linear_velocity_scale)
            .abs()
            < 1e-6
    );
    assert!(
        (observation[3]
            - state.torso_linear_velocity[1] / config.observation.linear_velocity_scale)
            .abs()
            < 1e-6
    );
    for joint in JointId::ALL {
        assert!(
            (observation[4 + joint.index()]
                - state.joint_angles[joint.index()] / config.observation.joint_angle_scale)
                .abs()
                < 1e-6
        );
        assert!(
            (observation[8 + joint.index()]
                - state.joint_velocities[joint.index()] / config.observation.joint_velocity_scale)
                .abs()
                < 1e-6
        );
    }
    assert_eq!(
        observation[12],
        if state.contacts.left_foot { 1.0 } else { 0.0 }
    );
    assert_eq!(
        observation[13],
        if state.contacts.right_foot { 1.0 } else { 0.0 }
    );
    assert_eq!(observation[14], if state.contacts.body { 1.0 } else { 0.0 });
    let height_scale = config.physics.humanoid.leg_reach();
    assert!((observation[15] - state.torso_height / height_scale).abs() < 1e-5);
    let expected_target = (1.5 / config.observation.target_velocity_scale)
        .clamp(-config.observation.clip, config.observation.clip);
    assert!((observation[16] - expected_target).abs() < 1e-6);
    assert!(observation.iter().all(|value| value.is_finite()));
}

#[test]
fn observation_clipping_limits_continuous_values() {
    let mut config = balance_config();
    config.observation.clip = 1.0;
    config.reset_noise.linear_velocity = 100.0;
    config.reset_noise.angular_velocity = 100.0;
    let env = Environment::new(config).expect("valid environment");
    let observation = env.observation();
    for index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16] {
        assert!(
            observation[index].abs() <= 1.0 + 1e-6,
            "observation[{index}] = {} was not clipped",
            observation[index]
        );
    }
}

#[test]
fn actions_are_clamped_and_repaired_before_physics() {
    let config = balance_config();
    let mut env = Environment::new(config.clone()).expect("valid environment");
    let result = env.step(&[2.0, f32::NAN, -2.0, 0.5]);
    assert_eq!(result.info.applied_action, [1.0, 0.0, -1.0, 0.5]);
    assert!((result.info.torques[0] - config.physics.humanoid.hip.max_torque).abs() < 1e-6);
    assert_eq!(result.info.torques[1], 0.0);
    assert!((result.info.torques[2] + config.physics.humanoid.hip.max_torque).abs() < 1e-6);
    assert!((result.info.torques[3] - 0.5 * config.physics.humanoid.knee.max_torque).abs() < 1e-6);
}

#[test]
fn time_limit_produces_truncation_not_termination() {
    let mut config = balance_config();
    config.episode.max_steps = 5;
    let mut env = Environment::new(config).expect("valid environment");
    for step in 1..=5 {
        let result = env.step(&[0.0; ACTION_DIM]);
        assert!(!result.terminated, "step {step} terminated unexpectedly");
        assert_eq!(result.truncated, step == 5);
        assert_eq!(result.info.episode_step, step);
    }
    assert!(env.is_done());
}

#[test]
fn passive_robot_falls_and_terminates_with_fall_penalty() {
    let config = balance_config();
    let mut env = Environment::new(config.clone()).expect("valid environment");
    let mut total_reward = 0.0;
    let mut ended = None;
    for _ in 0..config.episode.max_steps {
        let result = env.step(&[0.0; ACTION_DIM]);
        total_reward += result.reward;
        assert!(
            (result.reward - result.info.reward.total).abs() < 1e-6,
            "StepResult reward and breakdown disagree"
        );
        assert!(
            (result.info.reward.total - result.info.reward.component_sum()).abs() < 1e-4,
            "reward components must sum to total"
        );
        if result.terminated {
            ended = Some(result);
            break;
        }
        assert!(!result.truncated);
    }
    let result = ended.expect("passive humanoid must fall within the episode limit");
    assert!(!result.truncated);
    assert!(matches!(
        result.info.termination_reason,
        Some(
            TerminationReason::BodyContact
                | TerminationReason::LowTorso
                | TerminationReason::ExcessiveTilt
                | TerminationReason::NonFiniteState
        )
    ));
    assert!(result.info.reward.fall < 0.0);
    assert!(result.info.reward.survival == 0.0);
    assert!((result.info.episode_return - total_reward).abs() < 1e-3);
}

#[test]
fn episode_return_accumulates_rewards() {
    let mut config = balance_config();
    config.episode.max_steps = 10;
    let mut env = Environment::new(config).expect("valid environment");
    let mut expected = 0.0;
    for _ in 0..10 {
        let result = env.step(&[0.0; ACTION_DIM]);
        expected += result.reward;
        assert!((result.info.episode_return - expected).abs() < 1e-5);
    }
    assert!((env.episode_return() - expected).abs() < 1e-5);
}

#[test]
fn reset_after_episode_restores_bookkeeping() {
    let mut config = balance_config();
    config.episode.max_steps = 3;
    let mut env = Environment::new(config).expect("valid environment");
    for _ in 0..3 {
        env.step(&[0.0; ACTION_DIM]);
    }
    assert!(env.is_done());
    let observation = env.reset(123);
    assert!(!env.is_done());
    assert_eq!(env.episode_steps(), 0);
    assert_eq!(env.episode_return(), 0.0);
    assert_eq!(env.seed(), 123);
    assert_eq!(observation.len(), OBSERVATION_DIM);
}

#[test]
fn resets_are_reproducible_for_the_same_seed() {
    let mut config = balance_config();
    config.reset_noise.linear_velocity = 0.5;
    config.reset_noise.angular_velocity = 0.3;
    let mut env = Environment::new(config.clone()).expect("valid environment");

    let first = env.reset(42);
    let first_state = env.measure();
    for _ in 0..20 {
        env.step(&[0.0; ACTION_DIM]);
    }
    let second = env.reset(42);
    let second_state = env.measure();

    assert_eq!(first, second);
    assert_eq!(
        first_state.torso_linear_velocity,
        second_state.torso_linear_velocity
    );
    assert_eq!(
        first_state.torso_angular_velocity,
        second_state.torso_angular_velocity
    );

    let third = env.reset(43);
    assert_ne!(
        first, third,
        "different seeds should produce different initial noise"
    );
}

#[test]
fn stochastic_episodes_are_reproducible() {
    let mut config = balance_config();
    config.reset_noise.linear_velocity = 0.2;
    config.reset_noise.angular_velocity = 0.1;
    config.episode.max_steps = 50;

    let mut a = Environment::new(config.clone()).expect("valid environment");
    let mut b = Environment::new(config).expect("valid environment");
    a.reset(7);
    b.reset(7);

    for step in 0..50 {
        let t = step as f32 * 0.02;
        let action = [
            0.3 * (t * 4.0).sin(),
            -0.2 * (t * 3.0).cos(),
            0.3 * (t * 4.0 + 1.0).sin(),
            -0.2 * (t * 3.0 + 1.0).cos(),
        ];
        let sa = a.step(&action);
        let sb = b.step(&action);
        assert_eq!(sa.observation, sb.observation);
        assert!((sa.reward - sb.reward).abs() < 1e-6);
        assert_eq!(sa.terminated, sb.terminated);
        assert_eq!(sa.truncated, sb.truncated);
        if sa.terminated || sa.truncated {
            break;
        }
    }
}

#[test]
fn target_velocity_is_observable_and_settable() {
    let mut config = balance_config();
    config.episode.max_steps = 3;
    let mut env = Environment::new(config.clone()).expect("valid environment");
    env.set_target_velocity(1.5);
    let expected = (1.5 / config.observation.target_velocity_scale)
        .clamp(-config.observation.clip, config.observation.clip);
    assert!((env.observation()[16] - expected).abs() < 1e-6);
    let result = env.step(&[0.0; ACTION_DIM]);
    assert!((result.observation[16] - expected).abs() < 1e-6);
    assert!((result.info.target_velocity - 1.5).abs() < 1e-6);
}

#[test]
fn reward_components_match_the_documented_formula() {
    let reward = RewardConfig::default();
    let state = sample_state(0.1, 1.0, 0.0, 0.0);
    let torques = [0.0; JointId::COUNT];
    let breakdown = reward.compute(&state, 0.0, 0.0, &torques, false, 0.02);

    // measured speed = 0.1 / 0.02 = 5 m/s, clamped to max_forward_speed 4.
    assert!((breakdown.forward_progress - 4.0 * 0.02).abs() < 1e-6);
    assert!((breakdown.velocity_tracking - (-0.5 * 1.0 * 0.02)).abs() < 1e-6);
    assert!((breakdown.torso_stability - 0.0).abs() < 1e-6);
    assert!((breakdown.torso_angular_velocity - 0.0).abs() < 1e-6);
    assert!((breakdown.energy - 0.0).abs() < 1e-6);
    assert!((breakdown.survival - 0.5 * 0.02).abs() < 1e-6);
    assert_eq!(breakdown.fall, 0.0);
    assert!((breakdown.total - breakdown.component_sum()).abs() < 1e-5);
}

#[test]
fn terminal_reward_removes_survival_and_adds_fall_penalty() {
    let reward = RewardConfig::default();
    let state = sample_state(0.1, 1.0, 0.0, 0.0);
    let torques = [0.0; JointId::COUNT];
    let alive = reward.compute(&state, 0.0, 0.0, &torques, false, 0.02);
    let terminal = reward.compute(&state, 0.0, 0.0, &torques, true, 0.02);

    assert_eq!(terminal.survival, 0.0);
    assert!((terminal.fall + reward.fall).abs() < 1e-6);
    assert!((alive.total - terminal.total - alive.survival - reward.fall).abs() < 1e-5);
}

#[test]
fn energy_penalty_uses_mean_squared_torque() {
    let reward = RewardConfig::default();
    let state = sample_state(0.0, 0.0, 0.0, 0.0);
    let torques = [10.0, 0.0, 0.0, 0.0];
    let breakdown = reward.compute(&state, 0.0, 0.0, &torques, false, 0.02);
    let expected = -reward.energy * (100.0 / 4.0) * 0.02;
    assert!((breakdown.energy - expected).abs() < 1e-7);
}

#[test]
fn invalid_reward_weights_are_rejected() {
    let mut config = balance_config();
    config.reward.fall = -1.0;
    assert!(config.validate().is_err());

    let mut config = balance_config();
    config.episode.max_steps = 0;
    assert!(config.validate().is_err());

    let mut config = balance_config();
    config.observation.clip = 0.0;
    assert!(config.validate().is_err());
}

#[test]
fn build_observation_is_pure_and_matches_environment() {
    let config = ObservationConfig::default();
    let state = sample_state(0.5, 0.25, 0.1, -0.2);
    let observation = build_observation(&state, 0.0, 1.5, &config);
    assert_eq!(observation.len(), OBSERVATION_DIM);
    assert!((observation[0] - 0.1 / std::f32::consts::PI).abs() < 1e-6);
    assert!((observation[15] - 1.2 / 1.5).abs() < 1e-6);
}

#[test]
#[should_panic(expected = "called after the episode ended")]
fn stepping_after_done_panics() {
    let mut config = balance_config();
    config.episode.max_steps = 1;
    let mut env = Environment::new(config).expect("valid environment");
    env.step(&[0.0; ACTION_DIM]);
    let _ = env.step(&[0.0; ACTION_DIM]);
}
