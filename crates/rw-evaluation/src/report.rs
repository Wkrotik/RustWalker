//! Machine-readable and human-readable evaluation reports.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::EvaluationError;
use crate::runner::PolicyEvaluation;

/// Full comparison report for one invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub checkpoint: Option<String>,
    pub episodes_per_run: usize,
    pub seed: u64,
    pub runs: Vec<PolicyEvaluation>,
}

impl EvaluationReport {
    pub fn new(
        checkpoint: Option<String>,
        episodes_per_run: usize,
        seed: u64,
        runs: Vec<PolicyEvaluation>,
    ) -> Self {
        Self {
            checkpoint,
            episodes_per_run,
            seed,
            runs,
        }
    }

    pub fn to_json(&self) -> Result<String, EvaluationError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn write_json(&self, path: &Path) -> Result<(), EvaluationError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_json()?)?;
        Ok(())
    }

    /// CSV with one row per policy/scenario run.
    pub fn to_csv(&self) -> String {
        let mut text = String::from(
            "policy,scenario,episodes,mean_reward,std_reward,mean_distance,\
             mean_forward_velocity,mean_episode_length,mean_energy,fall_rate,\
             truncation_rate,success_rate,steps_per_second\n",
        );
        for run in &self.runs {
            let m = &run.metrics;
            text.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3}\n",
                run.policy,
                run.scenario,
                m.episodes,
                m.mean_reward,
                m.std_reward,
                m.mean_distance,
                m.mean_forward_velocity,
                m.mean_episode_length,
                m.mean_energy,
                m.fall_rate,
                m.truncation_rate,
                m.success_rate,
                m.steps_per_second,
            ));
        }
        text
    }

    pub fn write_csv(&self, path: &Path) -> Result<(), EvaluationError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_csv())?;
        Ok(())
    }

    /// Markdown comparison table. This is a report, not a plot: every number is
    /// copied directly from the measured JSON output.
    pub fn to_markdown(&self) -> String {
        let mut text = String::from("# RustWalker evaluation\n\n");
        if let Some(checkpoint) = &self.checkpoint {
            text.push_str(&format!("Checkpoint: `{checkpoint}`\n\n"));
        }
        text.push_str(&format!(
            "{} episodes per policy/scenario, evaluation seed {}.\n\n",
            self.episodes_per_run, self.seed
        ));
        text.push_str(
            "| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |\n",
        );
        text.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for run in &self.runs {
            let m = &run.metrics;
            text.push_str(&format!(
                "| {} | {} | {:.3} | {:.3} | {:.3} | {:.1} | {:.2} | {:.1}% | {:.1}% | {:.0} |\n",
                run.policy,
                run.scenario,
                m.mean_reward,
                m.mean_distance,
                m.mean_forward_velocity,
                m.mean_episode_length,
                m.mean_energy,
                m.fall_rate * 100.0,
                m.success_rate * 100.0,
                m.steps_per_second,
            ));
        }
        text.push_str(
            "\nSuccess: for target velocity >= 0.1 m/s, survive and reach at least half \
             the target mean velocity; for balance targets, survive without drifting \
             faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit \
             truncations.\n",
        );
        text
    }

    pub fn write_markdown(&self, path: &Path) -> Result<(), EvaluationError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_markdown())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::AggregateMetrics;
    use std::collections::BTreeMap;

    fn run() -> PolicyEvaluation {
        PolicyEvaluation {
            policy: "ppo".to_string(),
            scenario: "nominal".to_string(),
            metrics: AggregateMetrics {
                episodes: 2,
                total_steps: 100,
                mean_reward: 1.5,
                std_reward: 0.5,
                min_reward: 1.0,
                max_reward: 2.0,
                mean_distance: 1.0,
                mean_forward_velocity: 0.5,
                mean_episode_length: 50.0,
                mean_energy: 3.0,
                fall_rate: 0.0,
                truncation_rate: 1.0,
                success_rate: 1.0,
                termination_reasons: BTreeMap::new(),
                wall_time_seconds: 0.1,
                steps_per_second: 1000.0,
            },
        }
    }

    #[test]
    fn markdown_and_csv_include_measured_values() {
        let report = EvaluationReport::new(Some("checkpoints/x".to_string()), 2, 7, vec![run()]);
        let markdown = report.to_markdown();
        assert!(markdown.contains("| ppo | nominal | 1.500 | 1.000 | 0.500 |"));
        let csv = report.to_csv();
        assert!(csv.contains("ppo,nominal,2,1.500000"));
        let json = report.to_json().unwrap();
        assert!(json.contains("\"success_rate\": 1.0"));
    }
}
