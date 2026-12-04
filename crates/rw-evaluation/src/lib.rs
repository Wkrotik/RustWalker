//! Policy evaluation and honest baseline comparison.
//!
//! Evaluation constructs independent [`rw_environment::Environment`] instances
//! from an experiment configuration, runs a [`Policy`] for a fixed number of
//! seeded episodes, and aggregates measured quantities. The random and manual
//! policies are baselines; only [`AgentPolicy`] contains learned weights.

pub mod config;
pub mod error;
pub mod policy;
pub mod report;
pub mod runner;

pub use config::{EvaluationConfig, Scenario};
pub use error::EvaluationError;
pub use policy::{AgentPolicy, ManualPolicy, Policy, RandomPolicy};
pub use report::EvaluationReport;
pub use runner::{AggregateMetrics, EpisodeMetrics, PolicyEvaluation, evaluate, run_episode};
