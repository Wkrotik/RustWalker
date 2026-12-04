//! Burn actor-critic with a tanh-squashed diagonal Gaussian policy.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::store::ModuleRecord;
use burn::tensor::{Bytes, Device, Int, Tensor, TensorData};
use rand::RngExt;
use std::sync::Mutex;

use crate::config::AgentConfig;
use crate::distribution::ActionDistribution;
use crate::error::AgentError;
use crate::mlp::Mlp;

/// Output of a policy forward pass, with tensors for PPO.
#[derive(Debug)]
pub struct AgentEvaluation {
    /// Log probability of the supplied pre-squash actions, shape `[batch]`.
    pub log_prob: Tensor<1>,
    /// Pre-squash Gaussian entropy per sample, shape `[batch]`.
    pub entropy: Tensor<1>,
    /// State value per sample, shape `[batch]`.
    pub value: Tensor<1>,
}

/// One sampled environment interaction, all values on the host.
#[derive(Debug, Clone)]
pub struct AgentAction {
    /// Pre-squash policy sample, kept for exact PPO log-probability recomputation.
    pub raw_actions: Vec<f32>,
    /// Bounded actions `tanh(raw_actions)` in `[-1, 1]`.
    pub actions: Vec<f32>,
    /// Log probability of `raw_actions`, including the tanh correction.
    pub log_prob: f32,
    /// Estimated state value.
    pub value: f32,
    /// Policy mean in pre-squash space.
    pub mean: Vec<f32>,
    /// Policy standard deviation in pre-squash space.
    pub std: Vec<f32>,
    /// Pre-squash entropy.
    pub entropy: f32,
}

/// Actor MLP: shared trunk plus a mean head and a learnable log-std vector.
#[derive(Module, Debug)]
pub struct Actor {
    trunk: Mlp,
    mean: Linear,
    log_std: Param<Tensor<1>>,
    #[module(skip)]
    config: AgentConfig,
}

impl Actor {
    fn new(
        observation_dim: usize,
        action_dim: usize,
        config: &AgentConfig,
        device: &Device,
    ) -> Self {
        let trunk = Mlp::new(
            observation_dim,
            &config.hidden_sizes,
            config.activation,
            device,
        );
        let hidden = config.last_hidden_width();
        let mean = LinearConfig::new(hidden, action_dim).init(device);
        let log_std = Param::from_tensor(Tensor::<1>::full(
            [action_dim],
            config.initial_log_std,
            device,
        ));
        Self {
            trunk,
            mean,
            log_std,
            config: config.clone(),
        }
    }

    /// Materialize lazily-created parameters while the caller's device RNG is
    /// still freshly seeded.
    fn initialize(&self) {
        self.trunk.initialize();
        let _ = self.mean.weight.val();
        if let Some(bias) = &self.mean.bias {
            let _ = bias.val();
        }
        let _ = self.log_std.val();
    }

    /// Return `(mean, log_std)` with shapes `[batch, action_dim]`.
    fn forward(&self, observation: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let hidden = self.trunk.forward(observation);
        let mean = self.mean.forward(hidden);
        let batch = mean.dims()[0];
        let log_std = self
            .log_std
            .val()
            .clamp(self.config.min_log_std, self.config.max_log_std)
            .unsqueeze::<2>()
            .repeat_dim(0, batch);
        (mean, log_std)
    }
}

/// Critic MLP with a scalar value head.
#[derive(Module, Debug)]
pub struct Critic {
    trunk: Mlp,
    value: Linear,
}

impl Critic {
    fn new(observation_dim: usize, config: &AgentConfig, device: &Device) -> Self {
        let trunk = Mlp::new(
            observation_dim,
            &config.hidden_sizes,
            config.activation,
            device,
        );
        let value = LinearConfig::new(config.last_hidden_width(), 1).init(device);
        Self { trunk, value }
    }

    fn initialize(&self) {
        self.trunk.initialize();
        let _ = self.value.weight.val();
        if let Some(bias) = &self.value.bias {
            let _ = bias.val();
        }
    }

    fn forward(&self, observation: Tensor<2>) -> Tensor<2> {
        let hidden = self.trunk.forward(observation);
        self.value.forward(hidden)
    }
}

/// Burn Flex keeps its random generator in process-global state. Seed and
/// parameter materialization must be one atomic operation, otherwise two
/// agents constructed concurrently can consume each other's random draws.
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Actor-critic agent. Cloneable so checkpoints can be written without giving
/// up the live model.
#[derive(Module, Debug)]
pub struct Agent {
    actor: Actor,
    critic: Critic,
    #[module(skip)]
    config: AgentConfig,
    #[module(skip)]
    observation_dim: usize,
    #[module(skip)]
    action_dim: usize,
    #[module(skip)]
    device: Device,
}

impl Agent {
    /// Construct an untrained agent for the given environment dimensions.
    pub fn new(
        observation_dim: usize,
        action_dim: usize,
        config: AgentConfig,
        device: &Device,
    ) -> Result<Self, AgentError> {
        config.validate(observation_dim, action_dim)?;
        let actor = Actor::new(observation_dim, action_dim, &config, device);
        let critic = Critic::new(observation_dim, &config, device);
        let agent = Self {
            actor,
            critic,
            config,
            observation_dim,
            action_dim,
            device: device.clone(),
        };
        // Burn parameters are lazy. Materialize actor then critic in a fixed
        // order so reseeding the backend produces identical initial weights.
        agent.actor.initialize();
        agent.critic.initialize();
        Ok(agent)
    }

    /// Construct an agent whose initial weights are reproducible from `seed`.
    ///
    /// Burn parameters are lazy: the initialization closures run on first
    /// `.val()`. This method seeds the backend and forces every parameter to
    /// materialize while holding a process-wide lock, so concurrent trainer
    /// construction cannot interleave draws on Flex's global RNG.
    pub fn new_seeded(
        observation_dim: usize,
        action_dim: usize,
        config: AgentConfig,
        device: &Device,
        seed: u64,
    ) -> Result<Self, AgentError> {
        let _guard = INIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        device.seed(seed);
        Self::new(observation_dim, action_dim, config, device)
    }

    /// Architecture configuration.
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Observation vector length expected by the networks.
    pub fn observation_dim(&self) -> usize {
        self.observation_dim
    }

    /// Action vector length produced by the policy.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Device on which the networks live.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Sample an action for one observation. The caller owns the RNG so that
    /// rollouts remain reproducible for a fixed seed.
    pub fn act<R: RngExt + ?Sized>(&self, observation: &[f32], rng: &mut R) -> AgentAction {
        self.assert_observation(observation);
        let input = Tensor::<2>::from_data(
            TensorData::new(observation.to_vec(), [1, self.observation_dim]),
            &self.device,
        );
        let (mean, log_std) = self.actor.forward(input.clone());
        let value = self.critic.forward(input).into_scalar::<f32>();

        let mean = mean
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("policy mean is f32");
        let log_std = log_std
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("policy log_std is f32");
        let distribution = ActionDistribution::new(
            mean,
            log_std,
            self.config.min_log_std,
            self.config.max_log_std,
        );
        let raw_actions = distribution.sample(rng);
        let actions = distribution.squash(&raw_actions);
        let log_prob = distribution.log_prob(&raw_actions);
        let entropy = distribution.entropy();
        AgentAction {
            raw_actions,
            actions,
            log_prob,
            value,
            mean: distribution.mean().to_vec(),
            std: distribution.std().to_vec(),
            entropy,
        }
    }

    /// Estimate the value of one observation without sampling an action.
    pub fn predict_value(&self, observation: &[f32]) -> f32 {
        self.assert_observation(observation);
        let input = Tensor::<2>::from_data(
            TensorData::new(observation.to_vec(), [1, self.observation_dim]),
            &self.device,
        );
        self.critic.forward(input).into_scalar::<f32>()
    }

    /// Evaluate pre-squash actions for PPO. Shapes:
    /// `observation [batch, obs]`, `raw_actions [batch, act]`; outputs `[batch]`.
    pub fn evaluate_actions(
        &self,
        observation: Tensor<2>,
        raw_actions: Tensor<2>,
    ) -> AgentEvaluation {
        let (mean, log_std) = self.actor.forward(observation.clone());
        let std = log_std.clone().exp();

        let normalized = (raw_actions.clone() - mean).div(std.clone());
        let gaussian = normalized
            .square()
            .mul_scalar(-0.5)
            .sub(log_std.clone())
            .sub_scalar(0.5 * crate::distribution::LOG_2PI);

        let squashed = raw_actions.tanh();
        let jacobian = squashed
            .clone()
            .square()
            .mul_scalar(-1.0)
            .add_scalar(1.0 + crate::distribution::SQUASH_EPSILON)
            .log();

        let gaussian_sum = gaussian.sum_dim(1).squeeze_dims::<1>(&[1]);
        let jacobian_sum = jacobian.sum_dim(1).squeeze_dims::<1>(&[1]);
        // log π(a) = log N(u) + log |da/du|; the Jacobian term is negative.
        let log_prob = gaussian_sum + jacobian_sum;
        let entropy = log_std
            .add_scalar(crate::distribution::STANDARD_NORMAL_ENTROPY)
            .sum_dim(1)
            .squeeze_dims::<1>(&[1]);
        let value = self.critic.forward(observation).squeeze_dims::<1>(&[1]);

        AgentEvaluation {
            log_prob,
            entropy,
            value,
        }
    }

    /// Save the actor and critic weights. Burn's `save_file` consumes the
    /// module, so callers usually pass a clone.
    pub fn save(&self, path: &std::path::Path) -> Result<(), AgentError> {
        self.clone()
            .save_file(path)
            .map_err(|error| AgentError::Checkpoint(error.to_string()))
    }

    /// Load weights into a freshly constructed agent with the same architecture.
    pub fn load(
        observation_dim: usize,
        action_dim: usize,
        config: AgentConfig,
        device: &Device,
        path: &std::path::Path,
    ) -> Result<Self, AgentError> {
        let placeholder = Self::new(observation_dim, action_dim, config, device)?;
        // Burn's file reader keeps tensors lazily backed by the checkpoint file.
        // Read the bytes ourselves so the loaded model owns its weights and does
        // not break if the checkpoint is later replaced or removed.
        let bytes =
            std::fs::read(path).map_err(|error| AgentError::Checkpoint(error.to_string()))?;
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(bytes))
            .map_err(|error| AgentError::Checkpoint(error.to_string()))?;
        placeholder
            .try_load_record(record)
            .map_err(|error| AgentError::Checkpoint(error.to_string()))
    }

    fn assert_observation(&self, observation: &[f32]) {
        assert_eq!(
            observation.len(),
            self.observation_dim,
            "expected observation of length {}, got {}",
            self.observation_dim,
            observation.len()
        );
        assert!(
            observation.iter().all(|value| value.is_finite()),
            "observation contains non-finite values"
        );
    }

    /// Read the learnable log standard deviation (diagnostics/tests).
    pub fn log_std_parameter(&self) -> Vec<f32> {
        self.actor
            .log_std
            .val()
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("log_std is f32")
    }

    /// Build a `[batch, obs]` tensor on the agent's device.
    pub fn observation_tensor(&self, observations: &[Vec<f32>]) -> Tensor<2> {
        assert!(
            observations
                .iter()
                .all(|row| row.len() == self.observation_dim),
            "observation row length mismatch"
        );
        let flat: Vec<f32> = observations.iter().flatten().copied().collect();
        Tensor::<2>::from_data(
            TensorData::new(flat, [observations.len(), self.observation_dim]),
            &self.device,
        )
    }

    /// Build a `[batch, act]` tensor on the agent's device.
    pub fn action_tensor(&self, actions: &[Vec<f32>]) -> Tensor<2> {
        assert!(
            actions.iter().all(|row| row.len() == self.action_dim),
            "action row length mismatch"
        );
        let flat: Vec<f32> = actions.iter().flatten().copied().collect();
        Tensor::<2>::from_data(
            TensorData::new(flat, [actions.len(), self.action_dim]),
            &self.device,
        )
    }

    /// Build an index tensor for minibatch selection.
    pub fn index_tensor(&self, indices: &[usize]) -> Tensor<1, Int> {
        let indices: Vec<i32> = indices.iter().map(|&index| index as i32).collect();
        let len = indices.len();
        Tensor::<1, Int>::from_data(TensorData::new(indices, [len]), &self.device)
    }
}
