//! Proximal Policy Optimization update.

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Tensor, TensorData};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rw_agent::Agent;
use std::path::Path;

use crate::config::PpoConfig;
use crate::error::RlError;
use crate::rollout::{RolloutBatch, normalize_advantages};

/// Metrics from one PPO update.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateStats {
    /// Mean clipped policy loss over all minibatches.
    pub policy_loss: f32,
    /// Mean value-function loss over all minibatches.
    pub value_loss: f32,
    /// Mean pre-squash policy entropy over all minibatches.
    pub entropy: f32,
    /// Mean approximate KL divergence between behavior and updated policies.
    pub approx_kl: f32,
    /// Fraction of samples whose ratio fell outside the trust region.
    pub clip_fraction: f32,
    /// Number of epochs performed.
    pub epochs: usize,
    /// Number of minibatch gradient steps.
    pub minibatches: usize,
    /// Number of transitions in the rollout.
    pub samples: usize,
}

impl UpdateStats {
    fn zero() -> Self {
        Self {
            policy_loss: 0.0,
            value_loss: 0.0,
            entropy: 0.0,
            approx_kl: 0.0,
            clip_fraction: 0.0,
            epochs: 0,
            minibatches: 0,
            samples: 0,
        }
    }
}

/// PPO clipped surrogate for one scalar ratio/advantage pair.
///
/// `min(ratio * A, clip(ratio, 1 - ε, 1 + ε) * A)`. This is exposed for tests
/// and for explaining the objective; the tensor implementation is equivalent.
pub fn clipped_surrogate(ratio: f32, advantage: f32, clip_range: f32) -> f32 {
    let unclipped = ratio * advantage;
    let clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantage;
    unclipped.min(clipped)
}

/// Owns the Adam optimizer state and the PPO hyperparameters.
pub struct PpoTrainer {
    config: PpoConfig,
    optimizer: ModuleOptimizer,
    updates: u64,
}

impl PpoTrainer {
    /// Build an optimizer with global-norm gradient clipping.
    pub fn new(config: PpoConfig) -> Result<Self, RlError> {
        config.validate()?;
        let optimizer = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(config.max_grad_norm)))
            .init();
        Ok(Self {
            config,
            optimizer,
            updates: 0,
        })
    }

    /// PPO hyperparameters.
    pub fn config(&self) -> &PpoConfig {
        &self.config
    }

    /// Number of completed updates.
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Persist the Adam state (including gradient-clipping configuration).
    pub fn save_optimizer(&self, path: &Path) -> Result<(), RlError> {
        self.optimizer
            .save(path)
            .map_err(|error| RlError::Checkpoint(error.to_string()))
    }

    /// Restore an optimizer checkpoint produced by [`save_optimizer`](Self::save_optimizer).
    ///
    /// The supplied `updates` counter is restored separately because it is
    /// training-run metadata rather than optimizer state.
    pub fn load_optimizer(config: PpoConfig, path: &Path, updates: u64) -> Result<Self, RlError> {
        config.validate()?;
        let placeholder = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(config.max_grad_norm)))
            .init();
        let optimizer = placeholder
            .load(path)
            .map_err(|error| RlError::Checkpoint(error.to_string()))?;
        Ok(Self {
            config,
            optimizer,
            updates,
        })
    }

    /// Run GAE and `epochs` passes of minibatch PPO updates.
    ///
    /// The agent is taken by value because Burn's optimizer step returns the
    /// updated module. The optimizer state remains inside this trainer.
    pub fn update(
        &mut self,
        mut agent: Agent,
        batch: &RolloutBatch,
    ) -> Result<(Agent, UpdateStats), RlError> {
        batch.validate_for(agent.observation_dim(), agent.action_dim())?;
        if !agent.device().is_autodiff() {
            return Err(RlError::invalid(
                "PPO requires an autodiff device; construct the Agent with Device::flex().autodiff()",
            ));
        }
        agent = agent.train();

        let gae = batch.gae(self.config.gamma, self.config.gae_lambda);
        let mut advantages = gae.advantages;
        if self.config.normalize_advantages {
            normalize_advantages(&mut advantages);
        }

        let observations: Vec<Vec<f32>> = batch
            .transitions
            .iter()
            .map(|transition| transition.observation.clone())
            .collect();
        let raw_actions: Vec<Vec<f32>> = batch
            .transitions
            .iter()
            .map(|transition| transition.raw_action.clone())
            .collect();
        let old_log_probs: Vec<f32> = batch
            .transitions
            .iter()
            .map(|transition| transition.log_prob)
            .collect();
        let sample_count = batch.len();
        let device = agent.device().clone();

        let observations = agent.observation_tensor(&observations);
        let raw_actions = agent.action_tensor(&raw_actions);
        let old_log_probs =
            Tensor::<1>::from_data(TensorData::new(old_log_probs, [sample_count]), &device);
        let returns = Tensor::<1>::from_data(TensorData::new(gae.returns, [sample_count]), &device);
        let advantages =
            Tensor::<1>::from_data(TensorData::new(advantages, [sample_count]), &device);

        let mut stats = UpdateStats::zero();
        stats.epochs = self.config.epochs;
        stats.samples = sample_count;

        let mut rng = ChaCha12Rng::seed_from_u64(
            self.config
                .seed
                .wrapping_add(self.updates.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );

        for _ in 0..self.config.epochs {
            let mut indices: Vec<usize> = (0..sample_count).collect();
            for index in (1..indices.len()).rev() {
                let swap = rng.random_range(0..=index);
                indices.swap(index, swap);
            }

            for minibatch in indices.chunks(self.config.minibatch_size) {
                let index_tensor = agent.index_tensor(minibatch);
                let minibatch_observations = observations.clone().select(0, index_tensor.clone());
                let minibatch_actions = raw_actions.clone().select(0, index_tensor.clone());
                let minibatch_old_log_probs = old_log_probs.clone().select(0, index_tensor.clone());
                let minibatch_returns = returns.clone().select(0, index_tensor.clone());
                let minibatch_advantages = advantages.clone().select(0, index_tensor);

                let evaluation = agent.evaluate_actions(minibatch_observations, minibatch_actions);
                let log_ratio = evaluation.log_prob - minibatch_old_log_probs;
                let ratio = log_ratio.clone().exp();

                let unclipped = ratio.clone() * minibatch_advantages.clone();
                let clipped = ratio
                    .clone()
                    .clamp(1.0 - self.config.clip_range, 1.0 + self.config.clip_range)
                    * minibatch_advantages;
                let policy_loss = unclipped.min_pair(clipped).mean().mul_scalar(-1.0);
                let value_loss = (evaluation.value - minibatch_returns).square().mean();
                let entropy = evaluation.entropy.mean();
                let total_loss = policy_loss
                    .clone()
                    .add(value_loss.clone().mul_scalar(self.config.value_coef))
                    .sub(entropy.clone().mul_scalar(self.config.entropy_coef));

                let policy_loss_value = policy_loss.into_scalar::<f32>();
                let value_loss_value = value_loss.into_scalar::<f32>();
                let entropy_value = entropy.into_scalar::<f32>();
                let approx_kl = ratio
                    .clone()
                    .sub(log_ratio)
                    .sub_scalar(1.0)
                    .mean()
                    .into_scalar::<f32>();
                let clip_fraction = ratio
                    .sub_scalar(1.0)
                    .abs()
                    .greater_elem(self.config.clip_range)
                    .float()
                    .mean()
                    .into_scalar::<f32>();

                stats.policy_loss += policy_loss_value;
                stats.value_loss += value_loss_value;
                stats.entropy += entropy_value;
                stats.approx_kl += approx_kl;
                stats.clip_fraction += clip_fraction;
                stats.minibatches += 1;

                let gradients = GradientsParams::from_grads(total_loss.backward(), &agent);
                agent = self
                    .optimizer
                    .step(self.config.learning_rate, agent, gradients);
            }
        }

        if stats.minibatches > 0 {
            let count = stats.minibatches as f32;
            stats.policy_loss /= count;
            stats.value_loss /= count;
            stats.entropy /= count;
            stats.approx_kl /= count;
            stats.clip_fraction /= count;
        }
        self.updates += 1;
        Ok((agent, stats))
    }
}
