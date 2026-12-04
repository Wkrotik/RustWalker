//! Static terrain construction.
//!
//! The first training phases use a flat, finite slab. It is deliberately a
//! rigid body with a cuboid collider rather than a half-space so that later
//! terrain variants (slopes, steps, patches with different friction) can reuse
//! the same construction mechanism.

use rapier2d::prelude::*;

use crate::collision::terrain_groups;
use crate::config::TerrainConfig;

/// Handles identifying the ground in a Rapier world.
#[derive(Debug, Clone, Copy)]
pub struct Terrain {
    pub body: RigidBodyHandle,
    pub collider: ColliderHandle,
}

impl Terrain {
    /// Insert a fixed ground slab into `world`.
    ///
    /// The top surface lies at `config.ground_y`; the body origin is placed at
    /// the centre of the slab so that the collider's half extents are exact.
    pub fn build(world: &mut PhysicsWorld, config: &TerrainConfig) -> Self {
        let body = world.insert_body(
            RigidBodyBuilder::fixed()
                .translation(Vector::new(0.0, config.ground_y - config.thickness * 0.5)),
        );
        let collider = world.insert_collider(
            ColliderBuilder::cuboid(config.half_width, config.thickness * 0.5)
                .friction(config.friction)
                .restitution(config.restitution)
                .collision_groups(terrain_groups()),
            Some(body),
        );
        Self { body, collider }
    }
}
