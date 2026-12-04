//! Evaluation smoke tests: bounded baselines, deterministic episodes, reports.

use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;

use rw_environment::EnvConfig;
use rw_evaluation::{EvaluationConfig, ManualPolicy, Policy, RandomPolicy, Scenario, evaluate};

fn short_config() -> EvaluationConfig {
    EvaluationConfig {
        episodes: 2,
        seed: 3,
        max_steps: Some(5),
    }
}

#[test]
fn random_policy_is_bounded_and_seed_deterministic() {
    let mut first = RandomPolicy::new();
    let mut second = RandomPolicy::new();
    let mut rng_a = ChaCha12Rng::seed_from_u64(11);
    let mut rng_b = ChaCha12Rng::seed_from_u64(11);
    let observation = [0.0; 17];
    let a = first.act(&observation, &mut rng_a);
    let b = second.act(&observation, &mut rng_b);
    assert_eq!(a, b);
    assert!(a.iter().all(|value| (-1.0..=1.0).contains(value)));
}

#[test]
fn manual_policy_is_bounded() {
    let mut policy = ManualPolicy::new(0.0, 0.02);
    let mut rng = ChaCha12Rng::seed_from_u64(11);
    let observation = [0.0; 17];
    for _ in 0..100 {
        let action = policy.act(&observation, &mut rng);
        assert!(action.iter().all(|value| (-1.0..=1.0).contains(value)));
        assert!(action.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn random_episodes_produce_finite_metrics() {
    let config = short_config();
    let scenario = Scenario {
        name: "nominal".to_string(),
        friction: Some(0.9),
        target_velocity: Some(0.0),
    };
    let mut policy = RandomPolicy::new();
    let metrics = evaluate(&EnvConfig::default(), &mut policy, &config, &scenario).unwrap();
    assert_eq!(metrics.episodes, 2);
    assert!(metrics.total_steps > 0);
    assert!(metrics.mean_reward.is_finite());
    assert!(metrics.mean_distance.is_finite());
    assert!(metrics.mean_forward_velocity.is_finite());
    assert!(metrics.fall_rate >= 0.0 && metrics.fall_rate <= 1.0);
    assert!(metrics.success_rate >= 0.0 && metrics.success_rate <= 1.0);
}

#[test]
fn evaluator_applies_scenario_overrides() {
    let config = short_config();
    let scenario = Scenario {
        name: "slippery".to_string(),
        friction: Some(0.2),
        target_velocity: Some(0.5),
    };
    let mut policy = ManualPolicy::new(0.5, 0.02);
    let metrics = evaluate(&EnvConfig::default(), &mut policy, &config, &scenario).unwrap();
    assert_eq!(metrics.episodes, 2);
    assert!(metrics.mean_energy.is_finite());
    assert!(metrics.termination_reasons.len() <= 4);
}
