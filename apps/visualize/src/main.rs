//! Interactive RustWalker visualization.
//!
//! Examples:
//! ```text
//! cargo run --release -p rw-visualize -- --mode live
//! cargo run --release -p rw-visualize -- --mode playback \
//!   --checkpoint checkpoints/walk/update_00000200
//! cargo run --release -p rw-visualize -- --mode training \
//!   --checkpoint checkpoints/walk/update_00000200
//! ```

use std::path::PathBuf;

use anyhow::Result;
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use clap::Parser;

use rw_training::{CheckpointManager, ExperimentConfig};
use rw_visualization::{Viewer, VisualizationMode, build_plugin};

#[derive(Debug, Parser)]
#[command(name = "rw-visualize", about = "Watch a RustWalker policy walk")]
struct Cli {
    /// Experiment used when no checkpoint is supplied.
    #[arg(short, long, default_value = "experiments/train_walk.toml")]
    config: PathBuf,

    /// Checkpoint directory (for example checkpoints/walk/update_00000200).
    #[arg(long)]
    checkpoint: Option<PathBuf>,

    /// live, playback, or training.
    #[arg(long, default_value = "live")]
    mode: String,

    /// Simulation speed multiplier at startup.
    #[arg(long, default_value_t = 1.0)]
    speed: f32,

    /// Run without a window; useful for CI and headless smoke tests.
    #[arg(long)]
    headless: bool,

    /// Number of control steps to run in headless mode.
    #[arg(long, default_value_t = 500)]
    steps: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mode = VisualizationMode::parse(&cli.mode).map_err(anyhow::Error::msg)?;
    let experiment = anyhow::Context::with_context(ExperimentConfig::load(&cli.config), || {
        format!("loading experiment {}", cli.config.display())
    })?;

    let environment = if let Some(directory) = &cli.checkpoint {
        anyhow::Context::with_context(CheckpointManager::read_metadata(directory), || {
            format!("reading checkpoint {}", directory.display())
        })?
        .config
        .environment
    } else {
        experiment.environment
    };

    let mut viewer = Viewer::new(environment, cli.checkpoint, mode)?;

    if cli.headless {
        viewer.advance_steps(cli.steps);
        let state = viewer.environment.measure();
        println!(
            "headless ok: steps={} episodes={} return={:.3} torso=({:.3}, {:.3})",
            viewer.total_steps,
            viewer.episodes,
            viewer.episode_reward,
            state.torso_position[0],
            state.torso_position[1],
        );
        return Ok(());
    }

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "RustWalker".to_string(),
                resolution: WindowResolution::new(1280, 720),
                present_mode: PresentMode::AutoVsync,
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(Color::srgb(0.055, 0.065, 0.08)))
        .insert_resource(viewer)
        .add_plugins(build_plugin)
        .run();
    Ok(())
}
