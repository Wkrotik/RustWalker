//! Deterministic fixed-step simulation wrapper around Rapier2D.
//!
//! One control step advances the physics world by `PhysicsConfig::substeps`
//! fixed substeps. Applying torques per substep (rather than once per control
//! step) keeps the actuator impulse consistent with the actual integration
//! timestep and makes the dynamics independent of the control decimation.

use rapier2d::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::trace;

use crate::config::PhysicsConfig;
use crate::error::PhysicsError;
use crate::humanoid::{
    GroundContacts, Humanoid, JointId, RobotState, configured_world, sanitize_action,
};
use crate::terrain::Terrain;

/// Result of advancing the simulation by one control step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicsStep {
    /// Robot state after the step.
    pub state: RobotState,
    /// Mechanical energy after the step plus actuator power during it.
    pub energy: EnergyMetrics,
    /// Actions after clamping and NaN repair.
    pub actions: [f32; JointId::COUNT],
    /// Torques actually commanded, in N*m.
    pub torques: [f32; JointId::COUNT],
    /// Duration of the control step, in seconds.
    pub dt: f32,
}

/// Mechanical energy of the articulated body and actuator usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyMetrics {
    /// Translational + rotational kinetic energy, in joules.
    pub kinetic: f32,
    /// Gravitational potential energy relative to the ground, in joules.
    pub potential: f32,
    /// `kinetic + potential`, in joules.
    pub total: f32,
    /// Mean absolute mechanical actuator power over the step, in watts.
    pub actuator_power: f32,
    /// Absolute mechanical actuator work over the step, in joules.
    pub actuator_energy: f32,
}

/// Owns the Rapier world, terrain, and humanoid.
pub struct Simulation {
    pub world: PhysicsWorld,
    pub terrain: Terrain,
    pub humanoid: Humanoid,
    pub config: PhysicsConfig,
    /// Number of control steps since construction/reset.
    pub control_steps: u64,
    last_actuator_power: f32,
}

impl Simulation {
    /// Build a fresh world, terrain, and humanoid.
    pub fn new(config: PhysicsConfig) -> Result<Self, PhysicsError> {
        config.validate()?;
        let mut world = configured_world(&config);
        let terrain = Terrain::build(&mut world, &config.terrain);
        let humanoid = Humanoid::spawn(&mut world, &config.humanoid, config.terrain.ground_y);

        Ok(Self {
            world,
            terrain,
            humanoid,
            config,
            control_steps: 0,
            last_actuator_power: 0.0,
        })
    }

    /// Rebuild the entire world, restoring the spawn pose and resetting time.
    ///
    /// Rebuilding is deliberate: residual contact manifolds, island state, and
    /// joint warm-start impulses from the previous episode would otherwise make
    /// the first steps after a reset depend on how the previous episode ended.
    pub fn reset(&mut self) -> Result<(), PhysicsError> {
        let mut world = configured_world(&self.config);
        let terrain = Terrain::build(&mut world, &self.config.terrain);
        let humanoid = Humanoid::spawn(
            &mut world,
            &self.config.humanoid,
            self.config.terrain.ground_y,
        );

        self.world = world;
        self.terrain = terrain;
        self.humanoid = humanoid;
        self.control_steps = 0;
        self.last_actuator_power = 0.0;
        Ok(())
    }

    /// Advance one control step with normalised torques in [-1, 1].
    ///
    /// Out-of-range values are clamped and non-finite values become zero.
    /// Actuator torques are applied as equal-and-opposite angular impulses to
    /// the parent and child bodies, so the actuation is internal to the
    /// articulated system.
    pub fn step(&mut self, actions: &[f32; JointId::COUNT]) -> PhysicsStep {
        let dt = self.config.physics_dt();
        let mut sanitized = [0.0; JointId::COUNT];
        let mut torques = [0.0; JointId::COUNT];

        for id in JointId::ALL {
            let action = sanitize_action(actions[id.index()]);
            sanitized[id.index()] = action;
            torques[id.index()] = self.humanoid.action_torque(id, action);
        }

        let mut actuator_work = 0.0_f32;
        for _ in 0..self.config.substeps {
            let mut impulses = [0.0; JointId::COUNT];
            for id in JointId::ALL {
                let joint = &self.humanoid.joints[id.index()];
                let velocity = self.humanoid.joint_velocity(&self.world, id).unwrap_or(0.0);
                let damping_torque = (-joint.config.viscous_damping * velocity)
                    .clamp(-joint.config.max_torque, joint.config.max_torque);
                let total_torque = torques[id.index()] + damping_torque;
                impulses[id.index()] = total_torque * dt;
                actuator_work += torques[id.index()].abs() * velocity.abs() * dt;
            }

            for id in JointId::ALL {
                let joint = self.humanoid.joints[id.index()];
                let impulse = impulses[id.index()];
                if impulse == 0.0 {
                    continue;
                }
                if let Some(parent) = self.world.bodies.get_mut(joint.parent) {
                    parent.apply_torque_impulse(-impulse, true);
                }
                if let Some(child) = self.world.bodies.get_mut(joint.child) {
                    child.apply_torque_impulse(impulse, true);
                }
            }

            self.world.step();
        }

        self.control_steps += 1;
        self.last_actuator_power = if self.config.control_dt > 0.0 {
            actuator_work / self.config.control_dt
        } else {
            0.0
        };

        let state = self.measure();
        let mut energy = self.energy();
        energy.actuator_power = self.last_actuator_power;
        energy.actuator_energy = self.last_actuator_power * self.config.control_dt;

        trace!(
            control_step = self.control_steps,
            torso_x = state.torso_position[0],
            torso_y = state.torso_position[1],
            torso_angle = state.torso_angle,
            kinetic = energy.kinetic,
            "physics step"
        );

        PhysicsStep {
            state,
            energy,
            actions: sanitized,
            torques,
            dt: self.config.control_dt,
        }
    }

    /// Current robot state.
    pub fn measure(&self) -> RobotState {
        let contacts = self.ground_contacts();
        let torso_x = self.world.bodies[self.humanoid.torso].translation().x;
        self.humanoid.state(
            &self.world,
            contacts,
            self.config.terrain.surface_y(torso_x),
        )
    }

    /// Current terrain contact flags.
    pub fn ground_contacts(&self) -> GroundContacts {
        self.humanoid
            .ground_contacts(&self.world, self.terrain.collider)
    }

    /// Joint angle in radians for a joint.
    pub fn joint_angle(&self, id: JointId) -> f32 {
        self.humanoid.joint_angle(&self.world, id).unwrap_or(0.0)
    }

    /// Joint angular velocity in rad/s for a joint.
    pub fn joint_velocity(&self, id: JointId) -> f32 {
        self.humanoid.joint_velocity(&self.world, id).unwrap_or(0.0)
    }

    /// Current mechanical energy and last actuator usage.
    pub fn energy(&self) -> EnergyMetrics {
        let gravity = -self.world.gravity.y;
        let mut kinetic = 0.0;
        let mut potential = 0.0;

        for handle in self.humanoid.bodies() {
            let body = &self.world.bodies[handle];
            let mass = body.mass();
            let inertia = body.mass_properties().effective_angular_inertia();
            let velocity = body.linvel();
            let angular_velocity = body.angvel();
            kinetic += 0.5 * mass * (velocity.x * velocity.x + velocity.y * velocity.y)
                + 0.5 * inertia * angular_velocity * angular_velocity;
            let surface = self.config.terrain.surface_y(body.translation().x);
            potential += mass * gravity * (body.translation().y - surface);
        }

        EnergyMetrics {
            kinetic,
            potential,
            total: kinetic + potential,
            actuator_power: self.last_actuator_power,
            actuator_energy: self.last_actuator_power * self.config.control_dt,
        }
    }

    /// Flat baseline height. For the local surface under a point, use
    /// [`Self::surface_y`].
    pub fn ground_y(&self) -> f32 {
        self.config.terrain.ground_y
    }

    /// Terrain surface height at world x.
    pub fn surface_y(&self, x: f32) -> f32 {
        self.config.terrain.surface_y(x)
    }

    /// Collider handle of the ground, for contact queries.
    pub fn terrain_collider(&self) -> ColliderHandle {
        self.terrain.collider
    }

    /// Horizontal distance travelled from the throwaway spawn position.
    pub fn distance_from_spawn(&self) -> f32 {
        self.measure().torso_position[0] - self.humanoid.spawn.pelvis[0]
    }

    /// Set the torso velocity, used by the environment for deterministic
    /// initial-state randomisation. Legs follow through the joint constraints.
    pub fn set_torso_velocity(&mut self, linear: [f32; 2], angular: f32) {
        if let Some(torso) = self.world.bodies.get_mut(self.humanoid.torso) {
            torso.set_linvel(Vector::new(linear[0], linear[1]), true);
            torso.set_angvel(angular, true);
        }
    }
}
