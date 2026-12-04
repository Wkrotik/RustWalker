//! Collision filtering.
//!
//! The humanoid does not collide with itself: adjacent segments are connected by
//! joints, and self-collisions between the legs would introduce a constraint the
//! simple 2D model is not designed to handle. Humanoid colliders therefore only
//! interact with the terrain group (and, later, obstacle colliders placed in that
//! group).
//!
//! Contact between the two feet is intentionally not modelled. The 2D model has
//! no lateral separation, so foot-foot contact would be an artificial constraint
//! rather than a physical one.

use rapier2d::prelude::{Group, InteractionGroups, InteractionTestMode};

/// Membership bit used by all static terrain colliders.
pub const GROUP_TERRAIN: Group = Group::GROUP_1;
/// Membership bit used by all humanoid colliders.
pub const GROUP_ROBOT: Group = Group::GROUP_2;

/// Interaction groups for terrain: collides with the robot only.
pub fn terrain_groups() -> InteractionGroups {
    InteractionGroups::new(GROUP_TERRAIN, GROUP_ROBOT, InteractionTestMode::And)
}

/// Interaction groups for the humanoid: collides with terrain only.
pub fn robot_groups() -> InteractionGroups {
    InteractionGroups::new(GROUP_ROBOT, GROUP_TERRAIN, InteractionTestMode::And)
}
