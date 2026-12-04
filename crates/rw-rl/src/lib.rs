//! Proximal Policy Optimization for RustWalker.
//!
//! This crate implements PPO directly rather than delegating to a training
//! framework. The pieces are deliberately separable:
//!
//! - [`rollout`] stores transitions and computes GAE.
//! - [`ppo`] performs the clipped-surrogate, value, and entropy optimization.
//! - [`config`] holds serializable hyperparameters.
//!
//! The policy itself lives in `rw-agent`; this crate never assumes a specific
//! backend beyond Burn's runtime `Device`.

pub mod config;
pub mod error;
pub mod ppo;
pub mod rollout;

pub use config::PpoConfig;
pub use error::RlError;
pub use ppo::{PpoTrainer, UpdateStats, clipped_surrogate};
pub use rollout::{GaeResult, RolloutBatch, Transition, compute_gae, normalize_advantages};
