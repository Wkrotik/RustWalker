//! End-to-end training, checkpoint, and parallel-determinism tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::tensor::Device;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;

use rw_environment::OBSERVATION_DIM;
use rw_training::{CheckpointManager, DeviceChoice, ExperimentConfig, Trainer, UpdateMetrics};

fn scratch(label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rustwalker_{label}_{}_{}",
        std::process::id(),
        stamp
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn test_config(root: &Path, parallel: bool) -> ExperimentConfig {
    let mut config = ExperimentConfig::default();
    config.run.name = "integration".to_string();
    config.run.seed = 42;
    config.run.environments = 2;
    config.run.rollout_steps = 8;
    config.run.updates = 1;
    config.run.checkpoint_every = 1;
    config.run.log_every = 1;
    config.run.parallel = parallel;
    config.run.device = DeviceChoice::Cpu;
    config.run.checkpoint_dir = root.join("checkpoints");
    config.run.results_dir = root.join("results");
    config.agent.hidden_sizes = vec![16, 16];
    config.ppo.epochs = 1;
    config.ppo.minibatch_size = 8;
    config.environment.episode.max_steps = 20;
    config.environment.seed = 7;
    config
}

fn metrics_records(path: &Path) -> Vec<UpdateMetrics> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn training_writes_metrics_checkpoint_and_summary() {
    let root = scratch("train");
    let config = test_config(&root, false);
    let metrics_path = config.run.results_root().join("metrics.jsonl");
    let mut trainer = Trainer::new(config.clone()).unwrap();
    let report = trainer.run_updates(1).unwrap();

    assert_eq!(report.updates_run, 1);
    assert_eq!(report.environment_steps, 2 * 8);
    assert!(report.latest_checkpoint.as_ref().unwrap().is_dir());
    assert!(metrics_path.is_file());
    assert!(config.run.results_root().join("summary.json").is_file());

    let records = metrics_records(&metrics_path);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].update, 1);
    assert_eq!(records[0].environment_steps, 16);
    assert_eq!(records[0].samples, 16);
    assert_eq!(records[0].epochs, 1);

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn checkpoint_round_trip_restores_policy_and_optimizer() {
    let root = scratch("roundtrip");
    let config = test_config(&root, false);
    let mut trainer = Trainer::new(config.clone()).unwrap();
    trainer.run_updates(1).unwrap();

    let manager = CheckpointManager::new(config.run.checkpoint_root());
    let device = Device::flex().autodiff();
    let loaded = manager.load_latest(&config, &device).unwrap().unwrap();
    assert_eq!(loaded.metadata.update, 1);
    assert_eq!(loaded.metadata.environment_steps, 16);
    assert_eq!(loaded.metadata.observation_dim, OBSERVATION_DIM);
    assert_eq!(loaded.metadata.action_dim, 4);

    let observation = vec![0.0; OBSERVATION_DIM];
    let mut rng_before = ChaCha12Rng::seed_from_u64(99);
    let mut rng_after = ChaCha12Rng::seed_from_u64(99);
    let before = trainer.agent().act(&observation, &mut rng_before);
    let after = loaded.agent.act(&observation, &mut rng_after);
    assert_eq!(before.raw_actions, after.raw_actions);
    assert_eq!(before.log_prob.to_bits(), after.log_prob.to_bits());
    assert_eq!(before.value.to_bits(), after.value.to_bits());

    let mut resumed = Trainer::resume(config.clone()).unwrap();
    assert_eq!(resumed.update(), 1);
    assert_eq!(resumed.environment_steps(), 16);
    resumed.run_updates(1).unwrap();
    assert_eq!(resumed.update(), 2);
    assert!(
        config
            .run
            .checkpoint_root()
            .join("update_00000002")
            .is_dir()
    );

    let records = metrics_records(&config.run.results_root().join("metrics.jsonl"));
    assert_eq!(records.len(), 2);
    assert_eq!(records[1].update, 2);

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn checkpoint_rejects_incompatible_hyperparameters() {
    let root = scratch("incompatible");
    let config = test_config(&root, false);
    let mut trainer = Trainer::new(config.clone()).unwrap();
    trainer.run_updates(1).unwrap();

    let mut incompatible = config.clone();
    incompatible.ppo.gamma = 0.5;
    let manager = CheckpointManager::new(config.run.checkpoint_root());
    let device = Device::flex().autodiff();
    assert!(manager.load_latest(&incompatible, &device).is_err());

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn resume_without_checkpoint_is_an_error() {
    let root = scratch("missing");
    let config = test_config(&root, false);
    assert!(Trainer::resume(config).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn fresh_trainers_have_identical_policies() {
    let root_a = scratch("fresh_a");
    let root_b = scratch("fresh_b");
    let config_a = test_config(&root_a, false);
    let config_b = test_config(&root_b, false);
    let a = Trainer::new(config_a.clone()).unwrap();
    let b = Trainer::new(config_b.clone()).unwrap();
    let observation = vec![0.0; OBSERVATION_DIM];
    let mut rng_a = ChaCha12Rng::seed_from_u64(5);
    let mut rng_b = ChaCha12Rng::seed_from_u64(5);
    let action_a = a.agent().act(&observation, &mut rng_a);
    let action_b = b.agent().act(&observation, &mut rng_b);
    assert_eq!(action_a.raw_actions, action_b.raw_actions);
    assert_eq!(action_a.value.to_bits(), action_b.value.to_bits());
    fs::remove_dir_all(root_a).unwrap();
    fs::remove_dir_all(root_b).unwrap();
}

#[test]
fn sequential_training_is_reproducible() {
    let root_a = scratch("seq_a");
    let root_b = scratch("seq_b");
    let config_a = test_config(&root_a, false);
    let config_b = test_config(&root_b, false);
    let mut a = Trainer::new(config_a.clone()).unwrap();
    let mut b = Trainer::new(config_b.clone()).unwrap();
    a.run_updates(1).unwrap();
    b.run_updates(1).unwrap();
    let ma = metrics_records(&config_a.run.results_root().join("metrics.jsonl"));
    let mb = metrics_records(&config_b.run.results_root().join("metrics.jsonl"));
    assert_eq!(ma[0].policy_loss.to_bits(), mb[0].policy_loss.to_bits());
    assert_eq!(ma[0].value_loss.to_bits(), mb[0].value_loss.to_bits());
    assert_eq!(ma[0].entropy.to_bits(), mb[0].entropy.to_bits());
    fs::remove_dir_all(root_a).unwrap();
    fs::remove_dir_all(root_b).unwrap();
}

#[test]
fn parallel_and_sequential_rollouts_match() {
    let root_parallel = scratch("parallel");
    let root_sequential = scratch("sequential");
    let parallel_config = test_config(&root_parallel, true);
    let sequential_config = test_config(&root_sequential, false);

    let mut parallel = Trainer::new(parallel_config.clone()).unwrap();
    let mut sequential = Trainer::new(sequential_config.clone()).unwrap();
    parallel.run_updates(1).unwrap();
    sequential.run_updates(1).unwrap();

    let parallel_metrics =
        metrics_records(&parallel_config.run.results_root().join("metrics.jsonl"));
    let sequential_metrics =
        metrics_records(&sequential_config.run.results_root().join("metrics.jsonl"));
    let a = &parallel_metrics[0];
    let b = &sequential_metrics[0];

    assert_eq!(a.environment_steps, b.environment_steps);
    assert_eq!(a.samples, b.samples);
    assert_eq!(a.mean_episode_reward, b.mean_episode_reward);
    assert!((a.policy_loss - b.policy_loss).abs() < 1e-5);
    assert!((a.value_loss - b.value_loss).abs() < 1e-5);
    assert!((a.entropy - b.entropy).abs() < 1e-5);
    assert!((a.approx_kl - b.approx_kl).abs() < 1e-5);
    assert!((a.clip_fraction - b.clip_fraction).abs() < 1e-5);

    fs::remove_dir_all(root_parallel).unwrap();
    fs::remove_dir_all(root_sequential).unwrap();
}
