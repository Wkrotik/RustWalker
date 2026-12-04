//! Fully connected trunk shared by the actor and the critic.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Device, Tensor};

use crate::config::Activation;

/// A stack of linear layers with an activation after every hidden layer.
///
/// The output layer is not part of `Mlp`: actor and critic add their own heads
/// so that the trunk can be constructed once for a given hidden width.
#[derive(Module, Debug)]
pub struct Mlp {
    layers: Vec<Linear>,
    #[module(skip)]
    activation: Activation,
}

impl Mlp {
    /// Build a trunk with `input_dim -> hidden_sizes...`.
    ///
    /// `hidden_sizes` must be non-empty; `AgentConfig::validate` enforces this
    /// before construction.
    pub fn new(
        input_dim: usize,
        hidden_sizes: &[usize],
        activation: Activation,
        device: &Device,
    ) -> Self {
        let mut layers = Vec::with_capacity(hidden_sizes.len());
        let mut previous = input_dim;
        for &width in hidden_sizes {
            layers.push(LinearConfig::new(previous, width).init(device));
            previous = width;
        }
        assert!(!layers.is_empty(), "Mlp requires at least one hidden layer");
        Self { layers, activation }
    }

    /// Force every lazily-created parameter to materialize now.
    ///
    /// Burn 0.22 constructs `Linear` parameters with `Param::uninitialized`;
    /// the random initialization closure only runs on first `.val()`. If two
    /// agents are constructed before either is used, the global backend RNG
    /// can advance between them and their initial weights differ even after
    /// reseeding. Touching every parameter here makes construction consume the
    /// RNG deterministically and pins the weights immediately.
    pub fn initialize(&self) {
        for layer in &self.layers {
            let _ = layer.weight.val();
            if let Some(bias) = &layer.bias {
                let _ = bias.val();
            }
        }
    }

    /// Width of the trunk output (the last hidden layer).
    pub fn output_dim(&self) -> usize {
        self.layers
            .last()
            .expect("Mlp always has at least one layer")
            .weight
            .dims()[0]
    }

    /// Apply all linear layers and activations.
    pub fn forward<const D: usize>(&self, mut input: Tensor<D>) -> Tensor<D> {
        let last = self.layers.len() - 1;
        for (index, layer) in self.layers.iter().enumerate() {
            input = layer.forward(input);
            if index != last {
                input = apply_activation(self.activation, input);
            }
        }
        input
    }
}

/// Apply the configured activation to an arbitrary-rank tensor.
pub fn apply_activation<const D: usize>(activation: Activation, input: Tensor<D>) -> Tensor<D> {
    match activation {
        Activation::Relu => burn::tensor::activation::relu(input),
        Activation::Tanh => input.tanh(),
        Activation::Gelu => burn::tensor::activation::gelu(input),
        Activation::Silu => burn::tensor::activation::silu(input),
    }
}
