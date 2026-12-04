//! Training orchestration for RustWalker.
//!
//! This crate connects the independently testable physics, environment, agent,
//! and PPO crates:
//!
//! 1. [`Trainer`] owns a set of independent [`rw_environment::Environment`]s.
//! 2. Each rollout step samples actions from the Burn actor and steps the
//!    environments (optionally in parallel with Rayon).
//! 3. Completed episodes are measured; transitions are flattened env-major and
//!    handed to [`rw_rl::PpoTrainer`] for GAE and minibatch optimization.
//! 4. Metrics are appended to JSONL and checkpoints are written atomically.
//!
//! Reproducibility is seed-driven: master seeds are split with SplitMix64 for
//! environment resets, while policy sampling uses a ChaCha12 stream. PPO
//! minibatch shuffling is seeded from the PPO seed and update index, so resume
//! produces the same optimizer trajectory for the same loaded state.

pub mod checkpoint;
pub mod config;
pub mod error;
pub mod metrics;
pub mod trainer;

pub use checkpoint::{
    CHECKPOINT_FORMAT_VERSION, CheckpointManager, CheckpointMetadata, LoadedCheckpoint,
    SavedCheckpoint,
};
pub use config::{DeviceChoice, ExperimentConfig, RunConfig};
pub use error::TrainingError;
pub use metrics::{EpisodeRecord, MetricsWriter, TrainingSummary, UpdateMetrics};
pub use trainer::{TrainReport, Trainer, derive_seed};
