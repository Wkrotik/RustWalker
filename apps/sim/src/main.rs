//! Minimal headless physics driver.
//!
//! This binary exists to verify the simulation standalone, before the
//! environment and learning crates exist. It applies constant normalized joint
//! torques (zero by default) and reports physical state. It is not a gait and
//! does not claim to produce walking.

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use rw_physics::{JointId, PhysicsConfig, Simulation};
use tracing::info;

#[derive(Debug, Parser)]
#[command(about = "Run the RustWalker physics simulation without learning")]
struct Args {
    /// TOML physics configuration.
    #[arg(long, default_value = "experiments/physics.toml")]
    config: PathBuf,

    /// Number of control steps to simulate.
    #[arg(long, default_value_t = 2_000)]
    steps: u64,

    /// Print a state line every N control steps.
    #[arg(long, default_value_t = 100)]
    report_every: u64,

    /// Constant normalized left hip command in [-1, 1].
    #[arg(long, default_value_t = 0.0)]
    left_hip: f32,

    /// Constant normalized left knee command in [-1, 1].
    #[arg(long, default_value_t = 0.0)]
    left_knee: f32,

    /// Constant normalized right hip command in [-1, 1].
    #[arg(long, default_value_t = 0.0)]
    right_hip: f32,

    /// Constant normalized right knee command in [-1, 1].
    #[arg(long, default_value_t = 0.0)]
    right_knee: f32,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rw_sim=info,rw_physics=info".into()),
        )
        .with_target(false)
        .init();

    let args = Args::parse();
    let text = fs::read_to_string(&args.config)
        .with_context(|| format!("reading config {}", args.config.display()))?;
    let config: PhysicsConfig = toml::from_str(&text)
        .with_context(|| format!("parsing config {}", args.config.display()))?;
    config.validate()?;

    let mut sim = Simulation::new(config)?;
    let actions = [
        args.left_hip,
        args.left_knee,
        args.right_hip,
        args.right_knee,
    ];

    info!(
        control_dt = sim.config.control_dt,
        physics_dt = sim.config.physics_dt(),
        substeps = sim.config.substeps,
        mass = sim.config.humanoid.total_mass(),
        "simulation initialized"
    );

    let initial = sim.measure();
    println!("step,time_s,torso_x,torso_y,torso_angle,left_foot,right_foot,body_contact,energy_j");
    println!(
        "0,0.000,{:.4},{:.4},{:.4},{},{},{},{:.3}",
        initial.torso_position[0],
        initial.torso_position[1],
        initial.torso_angle,
        initial.contacts.left_foot,
        initial.contacts.right_foot,
        initial.contacts.body,
        sim.energy().total
    );

    for step in 1..=args.steps {
        let result = sim.step(&actions);
        if args.report_every > 0 && step % args.report_every == 0 {
            println!(
                "{},{:.3},{:.4},{:.4},{:.4},{},{},{},{:.3}",
                step,
                sim.control_steps as f64 * sim.config.control_dt as f64,
                result.state.torso_position[0],
                result.state.torso_position[1],
                result.state.torso_angle,
                result.state.contacts.left_foot,
                result.state.contacts.right_foot,
                result.state.contacts.body,
                result.energy.total
            );
        }
    }

    let state = sim.measure();
    let energy = sim.energy();
    println!(
        "done: steps={} simulated_s={:.3} torso=({:.3},{:.3}) distance={:.3} joint_angles={:?} energy={:.3}",
        sim.control_steps,
        sim.control_steps as f64 * sim.config.control_dt as f64,
        state.torso_position[0],
        state.torso_position[1],
        state.torso_position[0] - sim.humanoid.spawn.pelvis[0],
        state.joint_angles,
        energy.total
    );
    for id in JointId::ALL {
        println!(
            "joint {} angle={:.4} rad vel={:.4} rad/s",
            id.name(),
            sim.joint_angle(id),
            sim.joint_velocity(id)
        );
    }

    Ok(())
}
