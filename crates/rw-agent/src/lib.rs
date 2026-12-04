//! Actor-critic networks and the squashed Gaussian policy for RustWalker.
//!
//! Burn 0.22 selects its backend at runtime through [`burn::tensor::Device`],
//! so this crate contains no backend-specific code. Enable the `cpu` feature
//! (default) for the pure-Rust Flex backend or `gpu` for WGPU.
//!
//! # Policy parameterization
//!
//! The actor outputs a diagonal Gaussian over *pre-squash* actions
//! `u ~ N(mean, std²)`. Actions passed to the environment are
//! `a = tanh(u) ∈ (-1, 1)`. PPO must score the pre-squash sample and include
//! the change-of-variables term `-Σ ln(1 - tanh(u)² + ε)`; see
//! [`distribution`] for the exact formulas and numerical floor.

pub mod agent;
pub mod config;
pub mod distribution;
pub mod error;
pub mod mlp;

pub use agent::{Actor, Agent, AgentAction, AgentEvaluation, Critic};
pub use config::{Activation, AgentConfig};
pub use distribution::{
    ActionDistribution, gaussian_log_prob, sample_standard_normal, squash_log_jacobian,
};
pub use error::AgentError;
pub use mlp::Mlp;
