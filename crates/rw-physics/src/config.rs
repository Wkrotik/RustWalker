//! Simulation, terrain, and humanoid configuration.
//!
//! Every value here is expressed in SI units: metres, kilograms, seconds, and
//! radians. The configuration is deliberately serializable so experiments can
//! be pinned in checked-in TOML files and reproduced later.
//!
//! The defaults are a reasonable starting point, not tuned values.

use serde::{Deserialize, Serialize};

use crate::error::PhysicsError;

/// Full physics configuration for one simulation instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicsConfig {
    /// Gravitational acceleration along +Y. Must be finite; negative points down.
    pub gravity: f32,
    /// Duration of one *control* step (one environment action), in seconds.
    pub control_dt: f32,
    /// Number of physics substeps per control step. The physics timestep is
    /// `control_dt / substeps`.
    pub substeps: u32,
    /// Iterations of Rapier's constraint solver per substep.
    pub solver_iterations: usize,
    /// Whether Rapier may reuse contact manifolds between frames. Disabled by
    /// default because ground-contact flags are part of the observation and
    /// must not be stale.
    pub contact_recycling: bool,
    /// The articulated humanoid.
    pub humanoid: HumanoidConfig,
    /// The ground.
    pub terrain: TerrainConfig,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: -9.81,
            control_dt: 0.02,
            substeps: 4,
            solver_iterations: 8,
            contact_recycling: false,
            humanoid: HumanoidConfig::default(),
            terrain: TerrainConfig::default(),
        }
    }
}

impl PhysicsConfig {
    /// The physics timestep actually handed to Rapier.
    pub fn physics_dt(&self) -> f32 {
        self.control_dt / self.substeps as f32
    }

    /// Validate all values that could otherwise produce a broken simulation.
    ///
    /// Returns the first problem found. Callers should treat a validation error
    /// as fatal: constructing a world from an invalid configuration is not
    /// attempted.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.gravity.is_finite() {
            return Err(PhysicsError::config("gravity must be finite"));
        }
        if !(0.0..=0.1).contains(&self.control_dt) || self.control_dt <= 0.0 {
            return Err(PhysicsError::config(
                "control_dt must be in (0.0, 0.1] seconds",
            ));
        }
        if self.substeps == 0 || self.substeps > 64 {
            return Err(PhysicsError::config("substeps must be in 1..=64"));
        }
        if self.solver_iterations == 0 || self.solver_iterations > 64 {
            return Err(PhysicsError::config("solver_iterations must be in 1..=64"));
        }
        self.terrain.validate()?;
        self.humanoid.validate(&self.terrain)?;
        Ok(())
    }
}

/// Ground surface profile.
///
/// The collision geometry is sampled from this profile into a single Rapier
/// heightfield. `Flat` is the phase-1 baseline; `Hills` creates a smooth,
/// deterministic course that begins after a flat spawn apron. All heights are
/// relative to [`TerrainConfig::ground_y`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TerrainProfile {
    /// A perfectly flat surface.
    #[default]
    Flat,
    /// Smooth sinusoidal hills, ramped in after `start` metres.
    Hills {
        /// Peak-to-centre amplitude in metres.
        amplitude: f32,
        /// Distance between successive hill crests in metres.
        wavelength: f32,
        /// Flat distance before the first hill begins, in metres.
        start: f32,
        /// Distance over which the hill envelope ramps in, in metres.
        ramp: f32,
    },
}

impl TerrainProfile {
    /// Terrain height at world x, relative to `ground_y`.
    ///
    /// This is the analytic profile. [`TerrainConfig::surface_y`] applies the
    /// same linear sampling as the physics heightfield.
    pub fn height_at(&self, x: f32) -> f32 {
        match self {
            Self::Flat => 0.0,
            Self::Hills {
                amplitude,
                wavelength,
                start,
                ramp,
            } => {
                if x <= *start {
                    return 0.0;
                }
                let t = ((x - start) / ramp).clamp(0.0, 1.0);
                let envelope = t * t * (3.0 - 2.0 * t);
                let phase = std::f32::consts::TAU * (x - start) / wavelength;
                amplitude * envelope * phase.sin()
            }
        }
    }

    fn validate(&self) -> Result<(), PhysicsError> {
        if let Self::Hills {
            amplitude,
            wavelength,
            start,
            ramp,
        } = self
        {
            if !amplitude.is_finite() || *amplitude < 0.0 {
                return Err(PhysicsError::config(
                    "terrain.profile.amplitude must be non-negative and finite",
                ));
            }
            if !wavelength.is_finite() || *wavelength <= 0.0 {
                return Err(PhysicsError::config(
                    "terrain.profile.wavelength must be positive and finite",
                ));
            }
            if !start.is_finite() || *start < 0.0 {
                return Err(PhysicsError::config(
                    "terrain.profile.start must be non-negative and finite",
                ));
            }
            if !ramp.is_finite() || *ramp <= 0.0 {
                return Err(PhysicsError::config(
                    "terrain.profile.ramp must be positive and finite",
                ));
            }
        }
        Ok(())
    }
}

/// Number of height samples used to build the terrain heightfield.
pub const TERRAIN_SAMPLES: usize = 257;

/// A finite ground surface, flat or hilly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainConfig {
    /// Coefficient of friction of the ground.
    pub friction: f32,
    /// Coefficient of restitution of the ground. Kept at zero by default: a
    /// bouncy floor rewards hopping rather than walking.
    pub restitution: f32,
    /// Half-width of the ground in metres.
    pub half_width: f32,
    /// Vertical thickness of the ground slab in metres. Used by the viewer;
    /// physics uses a heightfield surface.
    pub thickness: f32,
    /// World-space Y coordinate of the flat baseline surface.
    pub ground_y: f32,
    /// Shape of the surface above the baseline.
    pub profile: TerrainProfile,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            friction: 0.9,
            restitution: 0.0,
            half_width: 50.0,
            thickness: 0.2,
            ground_y: 0.0,
            profile: TerrainProfile::Flat,
        }
    }
}

impl TerrainConfig {
    fn validate(&self) -> Result<(), PhysicsError> {
        if !self.friction.is_finite() || self.friction < 0.0 {
            return Err(PhysicsError::config(
                "terrain.friction must be finite and non-negative",
            ));
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(PhysicsError::config(
                "terrain.restitution must be in [0.0, 1.0]",
            ));
        }
        if !self.half_width.is_finite() || self.half_width <= 0.0 {
            return Err(PhysicsError::config("terrain.half_width must be positive"));
        }
        if !self.thickness.is_finite() || self.thickness <= 0.0 {
            return Err(PhysicsError::config("terrain.thickness must be positive"));
        }
        if !self.ground_y.is_finite() {
            return Err(PhysicsError::config("terrain.ground_y must be finite"));
        }
        self.profile.validate()
    }

    /// x coordinate of one heightfield sample.
    pub fn sample_x(&self, index: usize) -> f32 {
        let t = index as f32 / (TERRAIN_SAMPLES - 1) as f32;
        -self.half_width + t * 2.0 * self.half_width
    }

    /// World-space surface height at one heightfield sample.
    pub fn sample_y(&self, index: usize) -> f32 {
        self.ground_y + self.profile.height_at(self.sample_x(index))
    }

    /// World-space terrain height at `x`, linearly interpolated between the
    /// same samples used by the collider.
    pub fn surface_y(&self, x: f32) -> f32 {
        let width = 2.0 * self.half_width;
        let t = ((x + self.half_width) / width).clamp(0.0, 1.0);
        let position = t * (TERRAIN_SAMPLES - 1) as f32;
        let lower = position.floor() as usize;
        let upper = (lower + 1).min(TERRAIN_SAMPLES - 1);
        let blend = position - lower as f32;
        self.sample_y(lower) * (1.0 - blend) + self.sample_y(upper) * blend
    }

    /// Polyline of world-space surface points for rendering.
    pub fn surface_points(&self) -> Vec<[f32; 2]> {
        (0..TERRAIN_SAMPLES)
            .map(|index| [self.sample_x(index), self.sample_y(index)])
            .collect()
    }
}

/// Dimensions and masses of the humanoid.
///
/// Segment lengths are joint-to-joint distances. Collider radii are cosmetic
/// and collision-relevant but do not change where the joints sit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumanoidConfig {
    pub torso: TorsoConfig,
    pub thigh: LimbConfig,
    pub shin: LimbConfig,
    pub foot: FootConfig,
    pub hip: JointConfig,
    pub knee: JointConfig,
    pub spawn: SpawnConfig,
    /// Rapier linear damping applied to every humanoid body (air drag).
    pub linear_damping: f32,
    /// Rapier angular damping applied to every humanoid body.
    pub angular_damping: f32,
    /// Friction of humanoid colliders.
    pub friction: f32,
}

impl Default for HumanoidConfig {
    fn default() -> Self {
        Self {
            torso: TorsoConfig::default(),
            thigh: LimbConfig {
                length: 0.42,
                radius: 0.07,
                mass: 2.0,
            },
            shin: LimbConfig {
                length: 0.42,
                radius: 0.055,
                mass: 1.4,
            },
            foot: FootConfig::default(),
            hip: JointConfig {
                min_angle: -1.2,
                max_angle: 1.2,
                max_torque: 40.0,
                viscous_damping: 0.5,
            },
            knee: JointConfig {
                min_angle: -1.9,
                max_angle: 0.05,
                max_torque: 30.0,
                viscous_damping: 0.5,
            },
            spawn: SpawnConfig::default(),
            linear_damping: 0.0,
            angular_damping: 0.0,
            friction: 0.8,
        }
    }
}

impl HumanoidConfig {
    /// Total mass of all five rigid bodies.
    pub fn total_mass(&self) -> f32 {
        self.torso.mass + 2.0 * (self.thigh.mass + self.shin.mass + self.foot.mass)
    }

    /// Distance from hip joint to the sole when the leg is fully extended.
    pub fn leg_reach(&self) -> f32 {
        self.thigh.length + self.shin.length + self.foot.height
    }

    fn validate(&self, terrain: &TerrainConfig) -> Result<(), PhysicsError> {
        self.torso.validate("humanoid.torso")?;
        self.thigh.validate("humanoid.thigh")?;
        self.shin.validate("humanoid.shin")?;
        self.foot.validate()?;

        // A capsule must be long enough to contain its two end caps.
        if self.thigh.length <= 2.0 * self.thigh.radius {
            return Err(PhysicsError::config(
                "humanoid.thigh.length must exceed twice its radius",
            ));
        }
        if self.shin.length <= 2.0 * self.shin.radius {
            return Err(PhysicsError::config(
                "humanoid.shin.length must exceed twice its radius",
            ));
        }

        self.hip.validate("humanoid.hip")?;
        self.knee.validate("humanoid.knee")?;

        if !self.spawn.hip_angle.is_finite() || !self.spawn.knee_angle.is_finite() {
            return Err(PhysicsError::config("spawn joint angles must be finite"));
        }
        if self.spawn.hip_angle < self.hip.min_angle || self.spawn.hip_angle > self.hip.max_angle {
            return Err(PhysicsError::config(
                "spawn.hip_angle lies outside the hip joint limits",
            ));
        }
        if self.spawn.knee_angle < self.knee.min_angle
            || self.spawn.knee_angle > self.knee.max_angle
        {
            return Err(PhysicsError::config(
                "spawn.knee_angle lies outside the knee joint limits",
            ));
        }
        if !self.spawn.clearance.is_finite() || self.spawn.clearance < 0.0 {
            return Err(PhysicsError::config(
                "spawn.clearance must be finite and non-negative",
            ));
        }
        if !self.spawn.x.is_finite() {
            return Err(PhysicsError::config("spawn.x must be finite"));
        }
        if self.spawn.x.abs() + 1.0 >= terrain.half_width {
            return Err(PhysicsError::config(
                "spawn.x is outside the generated terrain",
            ));
        }
        if !self.linear_damping.is_finite() || !self.angular_damping.is_finite() {
            return Err(PhysicsError::config(
                "humanoid damping coefficients must be finite",
            ));
        }
        if self.linear_damping < 0.0 || self.angular_damping < 0.0 {
            return Err(PhysicsError::config(
                "humanoid damping coefficients must be non-negative",
            ));
        }
        if !self.friction.is_finite() || self.friction < 0.0 {
            return Err(PhysicsError::config(
                "humanoid.friction must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Rectangular torso.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TorsoConfig {
    pub width: f32,
    pub height: f32,
    pub mass: f32,
}

impl Default for TorsoConfig {
    fn default() -> Self {
        Self {
            width: 0.34,
            height: 0.62,
            mass: 8.0,
        }
    }
}

impl TorsoConfig {
    fn validate(&self, path: &str) -> Result<(), PhysicsError> {
        positive_finite(self.width, &format!("{path}.width"))?;
        positive_finite(self.height, &format!("{path}.height"))?;
        positive_finite(self.mass, &format!("{path}.mass"))?;
        Ok(())
    }
}

/// Capsule-shaped limb segment defined by the distance between its two joints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimbConfig {
    pub length: f32,
    pub radius: f32,
    pub mass: f32,
}

impl Default for LimbConfig {
    fn default() -> Self {
        Self {
            length: 0.42,
            radius: 0.06,
            mass: 1.5,
        }
    }
}

impl LimbConfig {
    fn validate(&self, path: &str) -> Result<(), PhysicsError> {
        positive_finite(self.length, &format!("{path}.length"))?;
        positive_finite(self.radius, &format!("{path}.radius"))?;
        positive_finite(self.mass, &format!("{path}.mass"))?;
        Ok(())
    }
}

/// Foot rigidly attached to the lower leg. It projects forward from the ankle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FootConfig {
    pub length: f32,
    pub height: f32,
    /// Forward offset of the foot centre from the ankle, along the shin's
    /// local +X axis.
    pub forward_offset: f32,
    pub mass: f32,
}

impl Default for FootConfig {
    fn default() -> Self {
        Self {
            length: 0.24,
            height: 0.07,
            forward_offset: 0.06,
            mass: 0.4,
        }
    }
}

impl FootConfig {
    fn validate(&self) -> Result<(), PhysicsError> {
        positive_finite(self.length, "humanoid.foot.length")?;
        positive_finite(self.height, "humanoid.foot.height")?;
        positive_finite(self.mass, "humanoid.foot.mass")?;
        if !self.forward_offset.is_finite() {
            return Err(PhysicsError::config(
                "humanoid.foot.forward_offset must be finite",
            ));
        }
        // The ankle must be able to support the foot: the foot must extend
        // behind the ankle, otherwise the character is a unicycle.
        if self.forward_offset > self.length / 2.0 {
            return Err(PhysicsError::config(
                "humanoid.foot.forward_offset must not exceed half the foot length",
            ));
        }
        if self.forward_offset < -self.length / 2.0 {
            return Err(PhysicsError::config(
                "humanoid.foot.forward_offset must be within the foot",
            ));
        }
        Ok(())
    }
}

/// One actuated revolute joint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JointConfig {
    /// Lower angular limit in radians (relative angle, child minus parent).
    pub min_angle: f32,
    /// Upper angular limit in radians.
    pub max_angle: f32,
    /// Maximum absolute torque the actuator may apply, in newton-metres.
    pub max_torque: f32,
    /// Passive viscous damping at the joint, in N·m·s/rad. This is a property of
    /// the joint (soft tissue / bearing friction), not of the learned policy.
    pub viscous_damping: f32,
}

impl Default for JointConfig {
    fn default() -> Self {
        Self {
            min_angle: -1.2,
            max_angle: 1.2,
            max_torque: 40.0,
            viscous_damping: 0.5,
        }
    }
}

impl JointConfig {
    fn validate(&self, path: &str) -> Result<(), PhysicsError> {
        if !self.min_angle.is_finite() || !self.max_angle.is_finite() {
            return Err(PhysicsError::config(format!(
                "{path} limits must be finite"
            )));
        }
        if self.min_angle >= self.max_angle {
            return Err(PhysicsError::config(format!(
                "{path}.min_angle must be strictly less than max_angle"
            )));
        }
        let span = self.max_angle - self.min_angle;
        if span > std::f32::consts::TAU {
            return Err(PhysicsError::config(format!(
                "{path} range must be at most one full turn"
            )));
        }
        positive_finite(self.max_torque, &format!("{path}.max_torque"))?;
        if !self.viscous_damping.is_finite() || self.viscous_damping < 0.0 {
            return Err(PhysicsError::config(format!(
                "{path}.viscous_damping must be finite and non-negative"
            )));
        }
        Ok(())
    }
}

/// Initial pose of the humanoid at reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpawnConfig {
    /// World-space X of the pelvis.
    pub x: f32,
    /// Initial hip joint angle, applied to both legs.
    pub hip_angle: f32,
    /// Initial knee joint angle, applied to both legs.
    pub knee_angle: f32,
    /// Gap between the lowest point of the feet and the ground, in metres.
    pub clearance: f32,
}

impl Default for SpawnConfig {
    fn default() -> Self {
        Self {
            x: 0.0,
            // A small crouch avoids the singular fully-extended knee pose and
            // keeps the feet under the centre of mass.
            hip_angle: 0.06,
            knee_angle: -0.12,
            clearance: 0.005,
        }
    }
}

fn positive_finite(value: f32, path: &str) -> Result<(), PhysicsError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(PhysicsError::config(format!(
            "{path} must be finite and positive"
        )));
    }
    Ok(())
}
