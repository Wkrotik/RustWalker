//! Update-level metrics and episode records.
//!
//! Training writes one JSON object per PPO update (JSON Lines) plus a final
//! summary. Records are intentionally plain data so they can be consumed by
//! plotting tools, notebooks in other languages, or the evaluation binary.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use rw_rl::UpdateStats;

use crate::error::TrainingError;

/// One completed environment episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub reward: f32,
    pub length: u64,
    pub distance: f32,
    pub energy: f32,
    pub terminated: bool,
    pub truncated: bool,
}

/// Metrics for a single PPO update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateMetrics {
    pub update: u64,
    pub environment_steps: u64,
    pub episodes_finished: usize,
    pub total_episodes: u64,
    pub mean_episode_reward: Option<f32>,
    pub mean_episode_length: Option<f32>,
    pub mean_episode_distance: Option<f32>,
    pub mean_episode_energy: Option<f32>,
    pub fall_rate: Option<f32>,
    pub truncation_rate: Option<f32>,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub clip_fraction: f32,
    pub epochs: usize,
    pub minibatches: usize,
    pub samples: usize,
    pub wall_time_seconds: f64,
    pub steps_per_second: f64,
}

impl UpdateMetrics {
    /// Build metrics from the episodes that ended during this update.
    pub fn new(
        update: u64,
        environment_steps: u64,
        total_episodes: u64,
        episodes: &[EpisodeRecord],
        stats: &UpdateStats,
        wall_time_seconds: f64,
        steps_per_second: f64,
    ) -> Self {
        let count = episodes.len();
        let mean = |values: Vec<f32>| -> Option<f32> {
            if values.is_empty() {
                None
            } else {
                Some(values.iter().sum::<f32>() / values.len() as f32)
            }
        };
        let mean_episode_reward = mean(episodes.iter().map(|e| e.reward).collect());
        let mean_episode_length =
            mean(episodes.iter().map(|e| e.length as f32).collect::<Vec<_>>());
        let mean_episode_distance = mean(episodes.iter().map(|e| e.distance).collect());
        let mean_episode_energy = mean(episodes.iter().map(|e| e.energy).collect());
        let fall_rate = if count == 0 {
            None
        } else {
            Some(episodes.iter().filter(|e| e.terminated).count() as f32 / count as f32)
        };
        let truncation_rate = if count == 0 {
            None
        } else {
            Some(episodes.iter().filter(|e| e.truncated).count() as f32 / count as f32)
        };

        Self {
            update,
            environment_steps,
            episodes_finished: count,
            total_episodes,
            mean_episode_reward,
            mean_episode_length,
            mean_episode_distance,
            mean_episode_energy,
            fall_rate,
            truncation_rate,
            policy_loss: stats.policy_loss,
            value_loss: stats.value_loss,
            entropy: stats.entropy,
            approx_kl: stats.approx_kl,
            clip_fraction: stats.clip_fraction,
            epochs: stats.epochs,
            minibatches: stats.minibatches,
            samples: stats.samples,
            wall_time_seconds,
            steps_per_second,
        }
    }
}

/// Final summary for one training invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingSummary {
    pub updates: u64,
    pub environment_steps: u64,
    pub episodes: u64,
    pub mean_episode_reward: Option<f32>,
    pub mean_episode_length: Option<f32>,
    pub mean_episode_distance: Option<f32>,
    pub mean_episode_energy: Option<f32>,
    pub wall_time_seconds: f64,
    pub steps_per_second: f64,
    pub checkpoint: Option<PathBuf>,
}

impl TrainingSummary {
    /// Build a summary from all episodes recorded during this invocation.
    pub fn new(
        updates: u64,
        environment_steps: u64,
        episodes: u64,
        records: &[EpisodeRecord],
        wall_time_seconds: f64,
        steps_per_second: f64,
        checkpoint: Option<PathBuf>,
    ) -> Self {
        let mean = |values: Vec<f32>| -> Option<f32> {
            if values.is_empty() {
                None
            } else {
                Some(values.iter().sum::<f32>() / values.len() as f32)
            }
        };
        Self {
            updates,
            environment_steps,
            episodes,
            mean_episode_reward: mean(records.iter().map(|e| e.reward).collect()),
            mean_episode_length: mean(records.iter().map(|e| e.length as f32).collect::<Vec<_>>()),
            mean_episode_distance: mean(records.iter().map(|e| e.distance).collect()),
            mean_episode_energy: mean(records.iter().map(|e| e.energy).collect()),
            wall_time_seconds,
            steps_per_second,
            checkpoint,
        }
    }
}

/// Append-only JSONL writer for update metrics.
pub struct MetricsWriter {
    path: PathBuf,
    file: BufWriter<File>,
}

impl MetricsWriter {
    /// Open `path`, truncating when `fresh` is true and appending otherwise.
    pub fn open(path: impl AsRef<Path>, fresh: bool) -> Result<Self, TrainingError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(!fresh)
            .truncate(fresh)
            .open(&path)?;
        Ok(Self {
            path,
            file: BufWriter::new(file),
        })
    }

    /// Path of the JSONL file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one update record.
    pub fn write_update(&mut self, metrics: &UpdateMetrics) -> Result<(), TrainingError> {
        serde_json::to_writer(&mut self.file, metrics)?;
        self.file.write_all(b"\n")?;
        self.file.flush()?;
        Ok(())
    }

    /// Write/overwrite the summary next to the JSONL file.
    pub fn write_summary(&self, summary: &TrainingSummary) -> Result<PathBuf, TrainingError> {
        let path = self
            .path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("summary.json");
        let text = serde_json::to_string_pretty(summary)?;
        fs::write(&path, text)?;
        Ok(path)
    }
}
