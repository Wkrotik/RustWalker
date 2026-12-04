//! End-to-end PPO update tests on a tiny agent.

use burn::tensor::Device;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rw_agent::Agent;
use rw_agent::config::AgentConfig;
use rw_rl::ppo::clipped_surrogate;
use rw_rl::{PpoConfig, PpoTrainer, RolloutBatch, Transition};

const OBS: usize = 5;
const ACT: usize = 2;

fn agent_config() -> AgentConfig {
    AgentConfig {
        hidden_sizes: vec![16, 16],
        initial_log_std: -0.5,
        ..AgentConfig::default()
    }
}

fn make_agent() -> Agent {
    Agent::new(OBS, ACT, agent_config(), &Device::flex().autodiff()).expect("agent")
}

fn observation(index: usize) -> Vec<f32> {
    (0..OBS)
        .map(|feature| ((index * OBS + feature) as f32 * 0.03).sin())
        .collect()
}

fn make_batch(agent: &Agent, count: usize) -> RolloutBatch {
    let mut rng = ChaCha12Rng::seed_from_u64(123);
    let mut transitions = Vec::with_capacity(count);
    for index in 0..count {
        let obs = observation(index);
        let action = agent.act(&obs, &mut rng);
        let next_observation = observation(index + 1);
        let terminal = index + 1 == count;
        let bootstrap_value = if terminal {
            0.0
        } else {
            agent.predict_value(&next_observation)
        };
        transitions.push(Transition {
            env_id: 0,
            observation: obs,
            raw_action: action.raw_actions,
            log_prob: action.log_prob,
            value: action.value,
            reward: 0.1 * index as f32 - 0.4,
            terminated: terminal,
            truncated: false,
            bootstrap_value,
        });
    }
    RolloutBatch::new(transitions).expect("valid batch")
}

fn tiny_trainer() -> PpoTrainer {
    let config = PpoConfig {
        learning_rate: 1e-2,
        epochs: 2,
        minibatch_size: 8,
        seed: 7,
        ..PpoConfig::default()
    };
    PpoTrainer::new(config).expect("trainer")
}

#[test]
fn clipped_surrogate_matches_the_ppo_formula() {
    assert!((clipped_surrogate(1.5, 1.0, 0.2) - 1.2).abs() < 1e-6);
    assert!((clipped_surrogate(0.5, 1.0, 0.2) - 0.5).abs() < 1e-6);
    assert!((clipped_surrogate(1.5, -1.0, 0.2) + 1.5).abs() < 1e-6);
    assert!((clipped_surrogate(0.5, -1.0, 0.2) + 0.8).abs() < 1e-6);
}

#[test]
fn update_completes_and_changes_the_value_function() {
    let agent = make_agent();
    let batch = make_batch(&agent, 16);
    let probe = observation(0);
    let before = agent.predict_value(&probe);

    let mut trainer = tiny_trainer();
    let (agent, stats) = trainer.update(agent, &batch).expect("PPO update succeeds");

    let after = agent.predict_value(&probe);
    assert!(
        (after - before).abs() > 1e-7,
        "optimizer did not change the critic: before={before}, after={after}"
    );
    assert_eq!(stats.samples, 16);
    assert_eq!(stats.epochs, 2);
    assert_eq!(stats.minibatches, 4);
    assert_eq!(trainer.updates(), 1);
    assert!(stats.policy_loss.is_finite());
    assert!(stats.value_loss.is_finite());
    assert!(stats.entropy.is_finite());
    assert!(stats.approx_kl.is_finite());
    assert!((0.0..=1.0).contains(&stats.clip_fraction));
}

#[test]
fn identical_trainers_and_batches_are_reproducible() {
    let agent = make_agent();
    let batch = make_batch(&agent, 12);
    let clone = agent.clone();

    let mut first_trainer = tiny_trainer();
    let mut second_trainer = tiny_trainer();
    let (first, first_stats) = first_trainer.update(agent, &batch).expect("first update");
    let (second, second_stats) = second_trainer.update(clone, &batch).expect("second update");

    let probe = observation(3);
    let first_value = first.predict_value(&probe);
    let second_value = second.predict_value(&probe);
    assert!(
        (first_value - second_value).abs() < 1e-6,
        "identical updates diverged: {first_value} vs {second_value}"
    );
    assert!((first_stats.policy_loss - second_stats.policy_loss).abs() < 1e-6);
    assert!((first_stats.value_loss - second_stats.value_loss).abs() < 1e-6);
}

#[test]
fn minibatch_larger_than_rollout_is_allowed() {
    let agent = make_agent();
    let batch = make_batch(&agent, 5);
    let config = PpoConfig {
        epochs: 1,
        minibatch_size: 128,
        ..PpoConfig::default()
    };
    let mut trainer = PpoTrainer::new(config).expect("trainer");
    let (_agent, stats) = trainer.update(agent, &batch).expect("update");
    assert_eq!(stats.minibatches, 1);
}

#[test]
fn dimension_mismatch_is_rejected() {
    let agent = make_agent();
    let mut transitions = make_batch(&agent, 3).transitions;
    for transition in &mut transitions {
        transition.observation = vec![0.0; OBS + 1];
    }
    let batch = RolloutBatch::new(transitions).expect("shapes internally consistent");
    let mut trainer = tiny_trainer();
    assert!(trainer.update(agent, &batch).is_err());
}

#[test]
fn invalid_hyperparameters_are_rejected() {
    let config = PpoConfig {
        clip_range: -1.0,
        ..PpoConfig::default()
    };
    assert!(PpoTrainer::new(config).is_err());
}
