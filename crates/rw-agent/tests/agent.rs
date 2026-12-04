//! Integration tests for network shapes, policy math, and checkpointing.

use burn::tensor::Device;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rw_agent::config::{Activation, AgentConfig};
use rw_agent::{Agent, AgentAction};

const OBS: usize = 17;
const ACT: usize = 4;

fn config() -> AgentConfig {
    AgentConfig {
        hidden_sizes: vec![32, 32],
        ..AgentConfig::default()
    }
}

fn agent() -> Agent {
    Agent::new(OBS, ACT, config(), &cpu_device()).expect("agent construction")
}

fn cpu_device() -> Device {
    Device::flex()
}

fn observation() -> Vec<f32> {
    (0..OBS).map(|index| index as f32 * 0.01 - 0.08).collect()
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn vector(tensor: burn::tensor::Tensor<1>) -> Vec<f32> {
    tensor
        .into_data()
        .try_to_vec_as::<f32>()
        .expect("tensor is f32")
}

#[test]
fn networks_produce_expected_shapes() {
    let agent = agent();
    let observations = vec![observation(); 3];
    let raw = vec![vec![0.0; ACT]; 3];
    let evaluation = agent.evaluate_actions(
        agent.observation_tensor(&observations),
        agent.action_tensor(&raw),
    );
    assert_eq!(evaluation.log_prob.dims(), [3]);
    assert_eq!(evaluation.entropy.dims(), [3]);
    assert_eq!(evaluation.value.dims(), [3]);
}

#[test]
fn sampled_actions_are_bounded_and_finite() {
    let agent = agent();
    let mut rng = ChaCha12Rng::seed_from_u64(11);
    for _ in 0..32 {
        let action = agent.act(&observation(), &mut rng);
        assert_eq!(action.actions.len(), ACT);
        assert_eq!(action.raw_actions.len(), ACT);
        assert!(
            action
                .actions
                .iter()
                .all(|value| (-1.0..=1.0).contains(value))
        );
        assert!(action.actions.iter().all(|value| value.is_finite()));
        assert!(action.raw_actions.iter().all(|value| value.is_finite()));
        assert!(action.log_prob.is_finite());
        assert!(action.value.is_finite());
        assert!(action.entropy.is_finite());
    }
}

#[test]
fn host_and_tensor_log_prob_agree() {
    let agent = agent();
    let mut rng = ChaCha12Rng::seed_from_u64(3);
    let action = agent.act(&observation(), &mut rng);

    let evaluation = agent.evaluate_actions(
        agent.observation_tensor(&[observation()]),
        agent.action_tensor(std::slice::from_ref(&action.raw_actions)),
    );
    let tensor_log_prob = vector(evaluation.log_prob)[0];
    let tensor_entropy = vector(evaluation.entropy)[0];
    let tensor_value = vector(evaluation.value)[0];
    assert_close(tensor_log_prob, action.log_prob, 1e-4, "log_prob");
    assert_close(tensor_entropy, action.entropy, 1e-4, "entropy");
    assert_close(tensor_value, action.value, 1e-4, "value");
}

#[test]
fn identical_seeds_produce_identical_actions() {
    let agent = agent();
    let mut first = ChaCha12Rng::seed_from_u64(99);
    let mut second = ChaCha12Rng::seed_from_u64(99);
    let a = agent.act(&observation(), &mut first);
    let b = agent.act(&observation(), &mut second);
    assert_eq!(a.raw_actions, b.raw_actions);
    assert_eq!(a.actions, b.actions);
    assert_eq!(a.log_prob, b.log_prob);
    assert_eq!(a.value, b.value);
}

#[test]
fn value_prediction_matches_policy_rollout_value() {
    let agent = agent();
    let mut rng = ChaCha12Rng::seed_from_u64(5);
    let action: AgentAction = agent.act(&observation(), &mut rng);
    let value = agent.predict_value(&observation());
    assert_close(value, action.value, 1e-6, "value");
}

#[test]
fn learnable_log_std_has_requested_initial_value() {
    let agent = agent();
    let learned = agent.log_std_parameter();
    assert_eq!(learned.len(), ACT);
    assert!(
        learned
            .iter()
            .all(|value| (value - config().initial_log_std).abs() < 1e-6)
    );
}

#[test]
fn all_activation_variants_are_usable() {
    for activation in [
        Activation::Relu,
        Activation::Tanh,
        Activation::Gelu,
        Activation::Silu,
    ] {
        let config = AgentConfig {
            hidden_sizes: vec![8],
            activation,
            ..AgentConfig::default()
        };
        let agent = Agent::new(OBS, ACT, config, &cpu_device()).expect("agent");
        assert!(agent.predict_value(&observation()).is_finite());
    }
}

#[test]
fn invalid_dimensions_are_rejected() {
    assert!(Agent::new(0, ACT, config(), &cpu_device()).is_err());
    assert!(Agent::new(OBS, 0, config(), &cpu_device()).is_err());
}

#[test]
fn checkpoint_round_trip_preserves_outputs() {
    let agent = agent();
    let path = std::env::temp_dir().join(format!(
        "rustwalker-agent-{}-{}.mpk",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    agent.save(&path).expect("save checkpoint");

    let loaded = Agent::load(OBS, ACT, config(), &cpu_device(), &path).expect("load checkpoint");
    std::fs::remove_file(&path).ok();

    assert_close(
        loaded.predict_value(&observation()),
        agent.predict_value(&observation()),
        1e-6,
        "value after reload",
    );

    let mut original_rng = ChaCha12Rng::seed_from_u64(21);
    let mut loaded_rng = ChaCha12Rng::seed_from_u64(21);
    let original_action = agent.act(&observation(), &mut original_rng);
    let loaded_action = loaded.act(&observation(), &mut loaded_rng);
    assert_eq!(original_action.raw_actions, loaded_action.raw_actions);
}

#[test]
fn loading_a_missing_checkpoint_is_an_error() {
    let path = std::env::temp_dir().join("rustwalker-does-not-exist-12345.mpk");
    std::fs::remove_file(&path).ok();
    assert!(Agent::load(OBS, ACT, config(), &cpu_device(), &path).is_err());
}

#[test]
fn config_parses_from_toml() {
    let text = r#"
        hidden_sizes = [64, 32]
        activation = "tanh"
        initial_log_std = -1.0
        min_log_std = -4.0
        max_log_std = 1.0
    "#;
    let config: AgentConfig = toml::from_str(text).expect("parse config");
    assert_eq!(config.hidden_sizes, vec![64, 32]);
    assert_eq!(config.activation, Activation::Tanh);
    assert_eq!(config.initial_log_std, -1.0);
    config.validate(OBS, ACT).expect("valid config");
}

#[test]
fn unknown_config_keys_are_rejected() {
    let text = r#"
        hidden_sizes = [64]
        activation = "relu"
        initial_log_std = -0.5
        min_log_std = -5.0
        max_log_std = 2.0
        surprise = true
    "#;
    assert!(toml::from_str::<AgentConfig>(text).is_err());
}
