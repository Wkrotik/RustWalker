//! Static terrain construction.
//!
//! The first training phases use a flat, finite slab. It is deliberately a
//! rigid body with a cuboid collider rather than a half-space so that later
//! terrain variants (slopes, steps, patches with different friction) can reuse
//! the same construction mechanism.

use rapier2d::prelude::*;

use crate::collision::terrain_groups;
use crate::config::{TERRAIN_SAMPLES, TerrainConfig};

/// Handles identifying the ground in a Rapier world.
#[derive(Debug, Clone, Copy)]
pub struct Terrain {
    pub body: RigidBodyHandle,
    pub collider: ColliderHandle,
}

impl Terrain {
    /// Insert a fixed heightfield into `world`.
    ///
    /// The heightfield is sampled from [`TerrainConfig::profile`] and spans
    /// `[-half_width, +half_width]`. Its body sits at `ground_y`, so the
    /// collider's local heights are relative to the flat baseline.
    pub fn build(world: &mut PhysicsWorld, config: &TerrainConfig) -> Self {
        let body = world
            .insert_body(RigidBodyBuilder::fixed().translation(Vector::new(0.0, config.ground_y)));
        let heights = (0..TERRAIN_SAMPLES)
            .map(|index| config.sample_y(index) - config.ground_y)
            .collect();
        let collider = world.insert_collider(
            ColliderBuilder::heightfield(heights, Vector::new(2.0 * config.half_width, 1.0))
                .friction(config.friction)
                .restitution(config.restitution)
                .collision_groups(terrain_groups()),
            Some(body),
        );
        Self { body, collider }
    }
}
