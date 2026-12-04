//! Deterministic episode execution and aggregate metrics.

use std::collections::BTreeMap;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use rw_environment::{EnvConfig, Environment};
use rw_training::derive_seed;

use crate::config::{EvaluationConfig, Scenario};
use crate::error::EvaluationError;
use crate::policy::Policy;

/// Metrics from one episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeMetrics {
    pub reward: f32,
    pub length: u64,
    pub distance: f32,
    /// Mean horizontal velocity over the episode (m/s).
    pub mean_forward_velocity: f32,
    /// Actuator energy consumed over the episode (J).
    pub energy: f32,
    pub terminated: bool,
    pub truncated: bool,
    /// Task-specific success: survive and track the target (see `success`).
    pub success: bool,
    pub termination_reason: Option<String>,
}

fn task_success(target_velocity: f32, mean_forward_velocity: f32, terminated: bool) -> bool {
    if terminated {
        return false;
    }
    if target_velocity.abs() < 0.1 {
        // Balance task: stay upright and do not drift away.
        mean_forward_velocity.abs() <= 0.25
    } else {
        mean_forward_velocity >= 0.5 * target_velocity
    }
}

/// Aggregate statistics for one policy/scenario pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateMetrics {
    pub episodes: usize,
    pub total_steps: u64,
    pub mean_reward: f32,
    pub std_reward: f32,
    pub min_reward: f32,
    pub max_reward: f32,
    pub mean_distance: f32,
    pub mean_forward_velocity: f32,
    pub mean_episode_length: f32,
    pub mean_energy: f32,
    pub fall_rate: f32,
    pub truncation_rate: f32,
    pub success_rate: f32,
    pub termination_reasons: BTreeMap<String, usize>,
    pub wall_time_seconds: f64,
    pub steps_per_second: f64,
}

impl AggregateMetrics {
    pub fn from_episodes(
        episodes: &[EpisodeMetrics],
        wall_time_seconds: f64,
    ) -> Result<Self, EvaluationError> {
        if episodes.is_empty() {
            return Err(EvaluationError::invalid(
                "cannot aggregate an empty episode set",
            ));
        }
        let count = episodes.len() as f64;
        let rewards: Vec<f32> = episodes.iter().map(|episode| episode.reward).collect();
        let mean_reward = (rewards.iter().map(|&value| value as f64).sum::<f64>() / count) as f32;
        let variance = rewards
            .iter()
            .map(|&value| {
                let delta = value as f64 - mean_reward as f64;
                delta * delta
            })
            .sum::<f64>()
            / count;
        let total_steps = episodes.iter().map(|episode| episode.length).sum::<u64>();
        let mean = |values: Vec<f64>| -> f32 { (values.iter().sum::<f64>() / count) as f32 };
        let mut termination_reasons = BTreeMap::new();
        for episode in episodes {
            if let Some(reason) = &episode.termination_reason {
                *termination_reasons.entry(reason.clone()).or_insert(0) += 1;
            }
        }
        let falls = episodes.iter().filter(|episode| episode.terminated).count();
        let truncations = episodes.iter().filter(|episode| episode.truncated).count();
        let successes = episodes.iter().filter(|episode| episode.success).count();
        let steps_per_second = if wall_time_seconds > 0.0 {
            total_steps as f64 / wall_time_seconds
        } else {
            0.0
        };
        Ok(Self {
            episodes: episodes.len(),
            total_steps,
            mean_reward,
            std_reward: variance.sqrt() as f32,
            min_reward: rewards.iter().copied().fold(f32::INFINITY, f32::min),
            max_reward: rewards.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            mean_distance: mean(
                episodes
                    .iter()
                    .map(|episode| episode.distance as f64)
                    .collect(),
            ),
            mean_forward_velocity: mean(
                episodes
                    .iter()
                    .map(|episode| episode.mean_forward_velocity as f64)
                    .collect(),
            ),
            mean_episode_length: mean(
                episodes
                    .iter()
                    .map(|episode| episode.length as f64)
                    .collect(),
            ),
            mean_energy: mean(
                episodes
                    .iter()
                    .map(|episode| episode.energy as f64)
                    .collect(),
            ),
            fall_rate: falls as f32 / count as f32,
            truncation_rate: truncations as f32 / count as f32,
            success_rate: successes as f32 / count as f32,
            termination_reasons,
            wall_time_seconds,
            steps_per_second,
        })
    }
}

/// Result of evaluating one policy on one scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyEvaluation {
    pub policy: String,
    pub scenario: String,
    pub metrics: AggregateMetrics,
}

/// Run `episodes` deterministic episodes with one policy.
pub fn evaluate<P: Policy>(
    base: &EnvConfig,
    policy: &mut P,
    config: &EvaluationConfig,
    scenario: &Scenario,
) -> Result<AggregateMetrics, EvaluationError> {
    config.validate()?;
    scenario.validate()?;
    base.validate()?;

    let start = Instant::now();
    let mut episodes = Vec::with_capacity(config.episodes);
    for episode in 0..config.episodes {
        let mut env_config = base.clone();
        let episode_seed = derive_seed(config.seed, episode as u64);
        env_config.seed = episode_seed;
        if let Some(max_steps) = config.max_steps {
            env_config.episode.max_steps = max_steps;
        }
        if let Some(friction) = scenario.friction {
            env_config.physics.terrain.friction = friction;
        }
        if let Some(target) = scenario.target_velocity {
            env_config.target_velocity = target;
        }
        let target_velocity = env_config.target_velocity;
        let control_dt = env_config.physics.control_dt;
        let mut environment = Environment::new(env_config)?;
        let mut rng =
            ChaCha12Rng::seed_from_u64(derive_seed(config.seed ^ 0xA5A5_5A5A, episode as u64));
        episodes.push(run_episode(
            &mut environment,
            policy,
            &mut rng,
            episode_seed,
            target_velocity,
            control_dt,
        )?);
    }
    AggregateMetrics::from_episodes(&episodes, start.elapsed().as_secs_f64())
}

/// Reset one environment and run until termination or truncation.
pub fn run_episode<P: Policy>(
    environment: &mut Environment,
    policy: &mut P,
    rng: &mut ChaCha12Rng,
    seed: u64,
    target_velocity: f32,
    control_dt: f32,
) -> Result<EpisodeMetrics, EvaluationError> {
    environment.reset(seed);

    let mut total_reward = 0.0f32;
    let mut total_energy = 0.0f32;

    let last = loop {
        let action = policy.act(&environment.observation(), rng);
        let result = environment.step(&action);
        total_reward += result.reward;
        total_energy += result.info.energy.actuator_energy;
        if result.terminated || result.truncated {
            break result;
        }
    };
    let length = environment.episode_steps();
    let final_distance = last.info.distance;
    let terminated = last.terminated;
    let truncated = last.truncated;
    let termination_reason = last
        .info
        .termination_reason
        .map(|reason| format!("{reason:?}"));
    let mean_forward_velocity = if length == 0 {
        0.0
    } else {
        final_distance / (length as f32 * control_dt)
    };
    Ok(EpisodeMetrics {
        reward: total_reward,
        length,
        distance: final_distance,
        mean_forward_velocity,
        energy: total_energy,
        terminated,
        truncated,
        success: task_success(target_velocity, mean_forward_velocity, terminated),
        termination_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn episode(reward: f32, length: u64, distance: f32, terminated: bool) -> EpisodeMetrics {
        EpisodeMetrics {
            reward,
            length,
            distance,
            mean_forward_velocity: distance / (length as f32 * 0.02),
            energy: 1.0,
            terminated,
            truncated: !terminated,
            success: !terminated,
            termination_reason: terminated.then(|| "BodyContact".to_string()),
        }
    }

    #[test]
    fn aggregate_rates_and_statistics() {
        let episodes = vec![
            episode(1.0, 10, 0.2, false),
            episode(3.0, 20, 0.6, true),
            episode(2.0, 30, 0.4, false),
        ];
        let metrics = AggregateMetrics::from_episodes(&episodes, 1.0).unwrap();
        assert_eq!(metrics.episodes, 3);
        assert_eq!(metrics.total_steps, 60);
        assert!((metrics.mean_reward - 2.0).abs() < 1e-6);
        assert!((metrics.fall_rate - 1.0 / 3.0).abs() < 1e-6);
        assert!((metrics.success_rate - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(metrics.termination_reasons["BodyContact"], 1);
    }

    #[test]
    fn empty_aggregate_is_rejected() {
        assert!(AggregateMetrics::from_episodes(&[], 0.0).is_err());
    }
}
