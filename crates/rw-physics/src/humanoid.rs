//! Articulated 2D humanoid: construction, actuation, state, and contacts.
//!
//! # Model
//!
//! Five rigid bodies: torso, two thighs, two shins. Each shin carries a foot
//! collider rigidly attached to it (no ankle joint in the initial model), so the
//! only actuated degrees of freedom are the two hips and two knees. All joints
//! are revolute with hard angular limits.
//!
//! # Conventions
//!
//! * +X is forward, +Y is up, rotations are counter-clockwise.
//! * A joint angle is the world rotation of the child body minus that of the
//!   parent, wrapped to (-pi, pi]. A positive hip angle swings the leg forward.
//!   A negative knee angle bends the knee backwards (the anatomical direction).
//! * Actions are normalised torques in [-1, 1]. Positive torque increases the
//!   corresponding joint angle.
//! * Joint torques are applied as equal-and-opposite angular impulses to the two
//!   connected bodies. This keeps the actuation internal to the articulated
//!   system instead of letting the character "swim" through the air.
//!
//! # Actions
//!
//! The action vector is ordered as:
//!
//! | index | joint      |
//! |-------|------------|
//! | 0     | left hip   |
//! | 1     | left knee  |
//! | 2     | right hip  |
//! | 3     | right knee |

use rapier2d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::collision::robot_groups;
use crate::config::{HumanoidConfig, PhysicsConfig};

/// Which side of the body a part belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub const ALL: [Side; 2] = [Side::Left, Side::Right];

    pub fn index(self) -> usize {
        match self {
            Side::Left => 0,
            Side::Right => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Side::Left => "left",
            Side::Right => "right",
        }
    }
}

/// The four actuated joints, in canonical action order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum JointId {
    LeftHip = 0,
    LeftKnee = 1,
    RightHip = 2,
    RightKnee = 3,
}

impl JointId {
    pub const COUNT: usize = 4;
    pub const ALL: [JointId; Self::COUNT] = [
        JointId::LeftHip,
        JointId::LeftKnee,
        JointId::RightHip,
        JointId::RightKnee,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn side(self) -> Side {
        match self {
            JointId::LeftHip | JointId::LeftKnee => Side::Left,
            JointId::RightHip | JointId::RightKnee => Side::Right,
        }
    }

    pub fn kind(self) -> JointKind {
        match self {
            JointId::LeftHip | JointId::RightHip => JointKind::Hip,
            JointId::LeftKnee | JointId::RightKnee => JointKind::Knee,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            JointId::LeftHip => "left_hip",
            JointId::LeftKnee => "left_knee",
            JointId::RightHip => "right_hip",
            JointId::RightKnee => "right_knee",
        }
    }
}

/// Joint type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JointKind {
    Hip,
    Knee,
}

/// Identifies a collider-bearing part for contact reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartId {
    Torso,
    LeftThigh,
    LeftShin,
    LeftFoot,
    RightThigh,
    RightShin,
    RightFoot,
}

impl PartId {
    pub fn index(self) -> usize {
        match self {
            PartId::Torso => 0,
            PartId::LeftThigh => 1,
            PartId::LeftShin => 2,
            PartId::LeftFoot => 3,
            PartId::RightThigh => 4,
            PartId::RightShin => 5,
            PartId::RightFoot => 6,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PartId::Torso => "torso",
            PartId::LeftThigh => "left_thigh",
            PartId::LeftShin => "left_shin",
            PartId::LeftFoot => "left_foot",
            PartId::RightThigh => "right_thigh",
            PartId::RightShin => "right_shin",
            PartId::RightFoot => "right_foot",
        }
    }
}

/// Geometry of one leg at spawn time, in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegSpawnPose {
    pub hip: [f32; 2],
    pub thigh_center: [f32; 2],
    pub knee: [f32; 2],
    pub shin_center: [f32; 2],
    pub ankle: [f32; 2],
    pub foot_center: [f32; 2],
    pub thigh_angle: f32,
    pub shin_angle: f32,
    /// Lowest world-space Y reached by the foot's solid box.
    pub foot_lowest_y: f32,
}

/// Full spawn geometry for both legs and the torso.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnPose {
    pub pelvis: [f32; 2],
    pub torso_center: [f32; 2],
    pub left: LegSpawnPose,
    pub right: LegSpawnPose,
}

/// Compute the spawn geometry that places the lowest foot point exactly
/// `spawn.clearance` above `ground_y`.
///
/// The initial pose is a small crouch with both feet under the pelvis. It is a
/// kinematic placement, not an animation: after spawning, the character is
/// driven only by gravity, contacts, and joint torques.
pub fn spawn_pose(config: &HumanoidConfig, ground_y: f32) -> SpawnPose {
    let angles = (
        config.spawn.hip_angle,
        config.spawn.knee_angle,
        config.spawn.x,
    );
    let (hip_angle, knee_angle, spawn_x) = angles;

    // First pass at the origin to find the lowest point relative to the pelvis.
    let probe = leg_pose(Vector::new(0.0, 0.0), hip_angle, knee_angle, config);
    let lowest = probe.foot_lowest_y;
    let pelvis_y = ground_y + config.spawn.clearance - lowest;
    let pelvis = Vector::new(spawn_x, pelvis_y);

    let left = leg_pose(pelvis, hip_angle, knee_angle, config);
    let right = leg_pose(pelvis, hip_angle, knee_angle, config);

    SpawnPose {
        pelvis: [pelvis.x, pelvis.y],
        torso_center: [pelvis.x, pelvis.y + config.torso.height * 0.5],
        left,
        right,
    }
}

fn leg_pose(hip: Vector, hip_angle: f32, knee_angle: f32, config: &HumanoidConfig) -> LegSpawnPose {
    let thigh_rotation = Rotation::new(hip_angle);
    let thigh_center = hip + thigh_rotation * Vector::new(0.0, -config.thigh.length * 0.5);
    let knee = hip + thigh_rotation * Vector::new(0.0, -config.thigh.length);

    let shin_angle = hip_angle + knee_angle;
    let shin_rotation = Rotation::new(shin_angle);
    let shin_center = knee + shin_rotation * Vector::new(0.0, -config.shin.length * 0.5);
    let ankle = knee + shin_rotation * Vector::new(0.0, -config.shin.length);

    // The foot is a box rigidly attached to the shin, offset forward from the
    // ankle. Its centre in shin-local coordinates:
    let foot_local = Vector::new(
        config.foot.forward_offset,
        -config.shin.length * 0.5 - config.foot.height * 0.5,
    );
    let foot_center = shin_center + shin_rotation * foot_local;

    // World-space vertical half-extent of a rotated box with half extents
    // (length/2, height/2): |sin| * hx + |cos| * hy.
    let (sin, cos) = shin_angle.sin_cos();
    let lowest_y = foot_center.y
        - (sin.abs() * config.foot.length * 0.5 + cos.abs() * config.foot.height * 0.5);

    LegSpawnPose {
        hip: [hip.x, hip.y],
        thigh_center: [thigh_center.x, thigh_center.y],
        knee: [knee.x, knee.y],
        shin_center: [shin_center.x, shin_center.y],
        ankle: [ankle.x, ankle.y],
        foot_center: [foot_center.x, foot_center.y],
        thigh_angle: hip_angle,
        shin_angle,
        foot_lowest_y: lowest_y,
    }
}

/// One leg's rigid-body handles and collider handles.
#[derive(Debug, Clone, Copy)]
pub struct Leg {
    pub side: Side,
    pub thigh: RigidBodyHandle,
    pub shin: RigidBodyHandle,
    pub thigh_collider: ColliderHandle,
    pub shin_collider: ColliderHandle,
    pub foot_collider: ColliderHandle,
}

/// A revolute joint with limits and actuator metadata.
#[derive(Debug, Clone, Copy)]
pub struct HingeJoint {
    pub id: JointId,
    pub handle: ImpulseJointHandle,
    pub parent: RigidBodyHandle,
    pub child: RigidBodyHandle,
    pub local_anchor1: Vector,
    pub local_anchor2: Vector,
    pub config: crate::config::JointConfig,
}

/// The complete humanoid model: handles plus the configuration used to build it.
#[derive(Debug, Clone)]
pub struct Humanoid {
    pub torso: RigidBodyHandle,
    pub torso_collider: ColliderHandle,
    pub legs: [Leg; 2],
    pub joints: [HingeJoint; JointId::COUNT],
    pub spawn: SpawnPose,
    pub config: HumanoidConfig,
}

impl Humanoid {
    /// Build the humanoid in its spawn pose.
    pub fn spawn(world: &mut PhysicsWorld, config: &HumanoidConfig, ground_y: f32) -> Self {
        let pose = spawn_pose(config, ground_y);

        let torso = world.insert_body(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(pose.torso_center[0], pose.torso_center[1]))
                .rotation(0.0)
                .can_sleep(false)
                .linear_damping(config.linear_damping)
                .angular_damping(config.angular_damping),
        );
        let torso_collider = world.insert_collider(
            ColliderBuilder::cuboid(config.torso.width * 0.5, config.torso.height * 0.5)
                .mass(config.torso.mass)
                .friction(config.friction)
                .collision_groups(robot_groups()),
            Some(torso),
        );

        let mut legs = [Leg {
            side: Side::Left,
            thigh: torso,
            shin: torso,
            thigh_collider: torso_collider,
            shin_collider: torso_collider,
            foot_collider: torso_collider,
        }; 2];

        for side in Side::ALL {
            let pose_side = match side {
                Side::Left => &pose.left,
                Side::Right => &pose.right,
            };
            let thigh = world.insert_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(
                        pose_side.thigh_center[0],
                        pose_side.thigh_center[1],
                    ))
                    .rotation(pose_side.thigh_angle)
                    .can_sleep(false)
                    .linear_damping(config.linear_damping)
                    .angular_damping(config.angular_damping),
            );
            let thigh_collider = world.insert_collider(
                ColliderBuilder::capsule_y(
                    config.thigh.length * 0.5 - config.thigh.radius,
                    config.thigh.radius,
                )
                .mass(config.thigh.mass)
                .friction(config.friction)
                .collision_groups(robot_groups()),
                Some(thigh),
            );

            let shin = world.insert_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(
                        pose_side.shin_center[0],
                        pose_side.shin_center[1],
                    ))
                    .rotation(pose_side.shin_angle)
                    .can_sleep(false)
                    .linear_damping(config.linear_damping)
                    .angular_damping(config.angular_damping),
            );
            let shin_collider = world.insert_collider(
                ColliderBuilder::capsule_y(
                    config.shin.length * 0.5 - config.shin.radius,
                    config.shin.radius,
                )
                .mass(config.shin.mass)
                .friction(config.friction)
                .collision_groups(robot_groups()),
                Some(shin),
            );
            let foot_collider = world.insert_collider(
                ColliderBuilder::cuboid(config.foot.length * 0.5, config.foot.height * 0.5)
                    .translation(Vector::new(
                        config.foot.forward_offset,
                        -config.shin.length * 0.5 - config.foot.height * 0.5,
                    ))
                    .mass(config.foot.mass)
                    .friction(config.friction)
                    .collision_groups(robot_groups()),
                Some(shin),
            );

            legs[side.index()] = Leg {
                side,
                thigh,
                shin,
                thigh_collider,
                shin_collider,
                foot_collider,
            };
        }

        let torso_hip_anchor = Vector::new(0.0, -config.torso.height * 0.5);
        let thigh_hip_anchor = Vector::new(0.0, config.thigh.length * 0.5);
        let thigh_knee_anchor = Vector::new(0.0, -config.thigh.length * 0.5);
        let shin_knee_anchor = Vector::new(0.0, config.shin.length * 0.5);

        let mut joints = [HingeJoint {
            id: JointId::LeftHip,
            handle: ImpulseJointHandle::invalid(),
            parent: torso,
            child: torso,
            local_anchor1: Vector::ZERO,
            local_anchor2: Vector::ZERO,
            config: config.hip,
        }; JointId::COUNT];

        for id in JointId::ALL {
            let side = id.side();
            let leg = &legs[side.index()];
            let (parent, child, anchor1, anchor2, joint_cfg) = match id.kind() {
                JointKind::Hip => (
                    torso,
                    leg.thigh,
                    torso_hip_anchor,
                    thigh_hip_anchor,
                    &config.hip,
                ),
                JointKind::Knee => (
                    leg.thigh,
                    leg.shin,
                    thigh_knee_anchor,
                    shin_knee_anchor,
                    &config.knee,
                ),
            };

            let handle = world.insert_impulse_joint(
                parent,
                child,
                RevoluteJointBuilder::new()
                    .local_anchor1(anchor1)
                    .local_anchor2(anchor2)
                    .limits([joint_cfg.min_angle, joint_cfg.max_angle])
                    .contacts_enabled(false),
            );

            joints[id.index()] = HingeJoint {
                id,
                handle,
                parent,
                child,
                local_anchor1: anchor1,
                local_anchor2: anchor2,
                config: *joint_cfg,
            };
        }

        Self {
            torso,
            torso_collider,
            legs,
            joints,
            spawn: pose,
            config: config.clone(),
        }
    }

    /// All five rigid-body handles, in a stable order.
    pub fn bodies(&self) -> [RigidBodyHandle; 5] {
        [
            self.torso,
            self.legs[0].thigh,
            self.legs[0].shin,
            self.legs[1].thigh,
            self.legs[1].shin,
        ]
    }

    /// Point-in-world of a joint on a body.
    pub fn world_anchor(
        &self,
        world: &PhysicsWorld,
        body: RigidBodyHandle,
        local_anchor: Vector,
    ) -> Option<Vector> {
        let body = world.bodies.get(body)?;
        Some(body.position().translation + *body.rotation() * local_anchor)
    }

    /// Distance between the two anchor points of a joint. A healthy constraint
    /// keeps this close to zero.
    pub fn anchor_gap(&self, world: &PhysicsWorld, id: JointId) -> Option<f32> {
        let joint = &self.joints[id.index()];
        let a = self.world_anchor(world, joint.parent, joint.local_anchor1)?;
        let b = self.world_anchor(world, joint.child, joint.local_anchor2)?;
        Some((a - b).length())
    }

    /// Relative joint angle in radians, wrapped to (-pi, pi].
    pub fn joint_angle(&self, world: &PhysicsWorld, id: JointId) -> Option<f32> {
        let joint = &self.joints[id.index()];
        let parent = world.bodies.get(joint.parent)?;
        let child = world.bodies.get(joint.child)?;
        Some(wrap_angle(
            child.rotation().angle() - parent.rotation().angle(),
        ))
    }

    /// Relative angular velocity in rad/s (child minus parent).
    pub fn joint_velocity(&self, world: &PhysicsWorld, id: JointId) -> Option<f32> {
        let joint = &self.joints[id.index()];
        let parent = world.bodies.get(joint.parent)?;
        let child = world.bodies.get(joint.child)?;
        Some(child.angvel() - parent.angvel())
    }

    /// Map a collider handle to the body part it belongs to.
    pub fn part_of_collider(&self, collider: ColliderHandle) -> Option<PartId> {
        if collider == self.torso_collider {
            return Some(PartId::Torso);
        }
        for leg in &self.legs {
            if collider == leg.thigh_collider {
                return Some(match leg.side {
                    Side::Left => PartId::LeftThigh,
                    Side::Right => PartId::RightThigh,
                });
            }
            if collider == leg.shin_collider {
                return Some(match leg.side {
                    Side::Left => PartId::LeftShin,
                    Side::Right => PartId::RightShin,
                });
            }
            if collider == leg.foot_collider {
                return Some(match leg.side {
                    Side::Left => PartId::LeftFoot,
                    Side::Right => PartId::RightFoot,
                });
            }
        }
        None
    }

    /// Which humanoid parts touch the terrain in the current contact state.
    pub fn ground_contacts(
        &self,
        world: &PhysicsWorld,
        terrain_collider: ColliderHandle,
    ) -> GroundContacts {
        let mut contacts = GroundContacts::default();
        for pair in world.narrow_phase.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let other = if pair.collider1 == terrain_collider {
                pair.collider2
            } else if pair.collider2 == terrain_collider {
                pair.collider1
            } else {
                continue;
            };
            match self.part_of_collider(other) {
                Some(PartId::LeftFoot) => contacts.left_foot = true,
                Some(PartId::RightFoot) => contacts.right_foot = true,
                Some(_) => contacts.body = true,
                None => {}
            }
        }
        contacts
    }

    /// Snapshot of the robot state used by the environment.
    pub fn state(
        &self,
        world: &PhysicsWorld,
        contacts: GroundContacts,
        ground_y: f32,
    ) -> RobotState {
        let torso = &world.bodies[self.torso];
        let mut joint_angles = [0.0; JointId::COUNT];
        let mut joint_velocities = [0.0; JointId::COUNT];
        for id in JointId::ALL {
            joint_angles[id.index()] = self.joint_angle(world, id).unwrap_or(0.0);
            joint_velocities[id.index()] = self.joint_velocity(world, id).unwrap_or(0.0);
        }
        RobotState {
            torso_position: [torso.translation().x, torso.translation().y],
            torso_angle: wrap_angle(torso.rotation().angle()),
            torso_linear_velocity: [torso.linvel().x, torso.linvel().y],
            torso_angular_velocity: torso.angvel(),
            torso_height: torso.translation().y - ground_y,
            joint_angles,
            joint_velocities,
            contacts,
        }
    }

    /// Convert a normalised action to an actuator torque.
    pub fn action_torque(&self, id: JointId, action: f32) -> f32 {
        sanitize_action(action) * self.joints[id.index()].config.max_torque
    }
}

/// Contact flags against the terrain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundContacts {
    pub left_foot: bool,
    pub right_foot: bool,
    /// Any non-foot part (torso, thigh, shin) touches the ground.
    pub body: bool,
}

/// Measured state of the humanoid after a control step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RobotState {
    pub torso_position: [f32; 2],
    pub torso_angle: f32,
    pub torso_linear_velocity: [f32; 2],
    pub torso_angular_velocity: f32,
    /// Torso centre height above the terrain surface, in metres.
    pub torso_height: f32,
    /// Joint angles in [`JointId`] order.
    pub joint_angles: [f32; JointId::COUNT],
    /// Joint angular velocities in [`JointId`] order.
    pub joint_velocities: [f32; JointId::COUNT],
    pub contacts: GroundContacts,
}

impl RobotState {
    /// Linear speed of the torso in the horizontal plane.
    pub fn forward_velocity(&self) -> f32 {
        self.torso_linear_velocity[0]
    }

    /// Tilt of the torso from upright, in radians, always non-negative.
    pub fn torso_tilt(&self) -> f32 {
        self.torso_angle.abs()
    }

    /// Whether every measured quantity is finite. A non-finite state means the
    /// physics simulation has diverged and the episode must terminate.
    pub fn is_finite(&self) -> bool {
        self.torso_position.iter().all(|value| value.is_finite())
            && self.torso_angle.is_finite()
            && self
                .torso_linear_velocity
                .iter()
                .all(|value| value.is_finite())
            && self.torso_angular_velocity.is_finite()
            && self.torso_height.is_finite()
            && self.joint_angles.iter().all(|value| value.is_finite())
            && self.joint_velocities.iter().all(|value| value.is_finite())
    }
}

/// Clamp/repair a normalised action.
///
/// NaN and infinities are treated as zero so a numerical failure in a policy
/// cannot poison the physics state.
pub fn sanitize_action(action: f32) -> f32 {
    if action.is_finite() {
        action.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Wrap an angle to (-pi, pi].
pub fn wrap_angle(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let mut a = angle % TAU;
    if a <= -PI {
        a += TAU;
    } else if a > PI {
        a -= TAU;
    }
    a
}

/// Convenience: build a world configured for stepping, without bodies.
pub(crate) fn configured_world(config: &PhysicsConfig) -> PhysicsWorld {
    let mut world = PhysicsWorld {
        gravity: Vector::new(0.0, config.gravity),
        ..Default::default()
    };
    world.integration_parameters.dt = config.physics_dt();
    world.integration_parameters.num_solver_iterations = config.solver_iterations;
    world.integration_parameters.contact_recycling = config.contact_recycling;
    world
}
