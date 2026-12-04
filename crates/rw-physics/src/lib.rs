//! RustWalker physics: rigid-body humanoid, terrain, and fixed-step simulation.
//!
//! This crate deliberately contains no reinforcement learning. It exposes a
//! deterministic, testable simulation that the environment crate can drive.

pub mod collision;
pub mod config;
pub mod error;
pub mod humanoid;
pub mod simulation;
pub mod terrain;

pub use config::{
    FootConfig, HumanoidConfig, JointConfig, LimbConfig, PhysicsConfig, SpawnConfig,
    TERRAIN_SAMPLES, TerrainConfig, TerrainProfile, TorsoConfig,
};
pub use error::PhysicsError;
pub use humanoid::{
    GroundContacts, Humanoid, JointId, JointKind, Leg, PartId, RobotState, Side, sanitize_action,
    spawn_pose, wrap_angle,
};
pub use simulation::{EnergyMetrics, PhysicsStep, Simulation};
pub use terrain::Terrain;
