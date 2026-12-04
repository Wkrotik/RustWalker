//! Integration tests for the physics layer.
//!
//! These tests exercise the public simulation API rather than Rapier internals,
//! so they also catch mistakes in configuration plumbing and unit conversions.

use rw_physics::{
    JointId, PhysicsConfig, Simulation, TerrainProfile, sanitize_action, spawn_pose, wrap_angle,
};

fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn spawn_places_feet_at_clearance_above_ground() {
    let config = PhysicsConfig::default();
    let sim = Simulation::new(config.clone()).expect("default config must be valid");
    let pose = spawn_pose(&config.humanoid, config.terrain.ground_y);

    let expected = config.terrain.ground_y + config.humanoid.spawn.clearance;
    assert!(approx(pose.left.foot_lowest_y, expected, 1e-5));
    assert!(approx(pose.right.foot_lowest_y, expected, 1e-5));
    assert!(approx(
        pose.left.foot_lowest_y,
        pose.right.foot_lowest_y,
        1e-6
    ));

    // Symmetric spawn: hips share the same height, torso centred above pelvis.
    assert!(approx(pose.left.hip[1], pose.right.hip[1], 1e-6));
    assert!(approx(
        pose.torso_center[1] - pose.pelvis[1],
        config.humanoid.torso.height * 0.5,
        1e-6
    ));

    let state = sim.measure();
    assert!(!state.contacts.left_foot);
    assert!(!state.contacts.right_foot);
    assert!(!state.contacts.body);
    assert!(state.torso_height > 1.0);
}

#[test]
fn gravity_pulls_the_humanoid_down() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    let before = sim.measure();
    for _ in 0..5 {
        sim.step(&[0.0; JointId::COUNT]);
    }
    let after = sim.measure();
    assert!(
        after.torso_height < before.torso_height,
        "gravity must reduce torso height: {} -> {}",
        before.torso_height,
        after.torso_height
    );
    assert!(after.torso_position[1].is_finite());
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn positive_hip_torque_increases_hip_angle() {
    let mut config = PhysicsConfig::default();
    // Suspend the robot: with no gravity, the only motion comes from the
    // actuator, which isolates the torque path from contact dynamics.
    config.gravity = 0.0;
    config.humanoid.hip.max_torque = 2.0;
    config.humanoid.knee.max_torque = 2.0;
    config.humanoid.hip.viscous_damping = 0.0;
    config.humanoid.knee.viscous_damping = 0.0;
    config.humanoid.spawn.hip_angle = 0.0;
    config.humanoid.spawn.knee_angle = 0.0;

    let mut sim = Simulation::new(config.clone()).expect("valid config");
    let mut baseline = Simulation::new(config).expect("valid config");
    let before_left = sim.joint_angle(JointId::LeftHip);
    let before_right = sim.joint_angle(JointId::RightHip);
    let baseline_left = baseline.joint_angle(JointId::LeftHip);
    let baseline_right = baseline.joint_angle(JointId::RightHip);

    for _ in 0..5 {
        sim.step(&[1.0, 0.0, 0.0, 0.0]);
        baseline.step(&[0.0; JointId::COUNT]);
    }

    let left_delta = sim.joint_angle(JointId::LeftHip) - before_left;
    let right_delta = sim.joint_angle(JointId::RightHip) - before_right;
    let baseline_left_delta = baseline.joint_angle(JointId::LeftHip) - baseline_left;
    let baseline_right_delta = baseline.joint_angle(JointId::RightHip) - baseline_right;

    let actuated_left = left_delta - baseline_left_delta;
    let unactuated_right = right_delta - baseline_right_delta;
    assert!(
        actuated_left > 0.01,
        "positive torque must increase the left hip angle: {actuated_left}"
    );
    assert!(
        actuated_left > unactuated_right.abs() + 0.005,
        "left hip should move much more than the passively coupled right hip: \
         left={actuated_left}, right={unactuated_right}"
    );
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn joint_limits_are_enforced() {
    let mut config = PhysicsConfig::default();
    config.gravity = 0.0;
    config.humanoid.hip.viscous_damping = 0.0;
    config.humanoid.knee.viscous_damping = 0.0;

    let mut sim = Simulation::new(config.clone()).expect("valid config");
    for _ in 0..200 {
        // Saturate every actuator in the direction of its upper limit.
        sim.step(&[1.0; JointId::COUNT]);
    }

    let hip_limit = config.humanoid.hip.max_angle;
    let knee_limit = config.humanoid.knee.max_angle;
    for id in JointId::ALL {
        let angle = sim.joint_angle(id);
        let limit = match id.kind() {
            rw_physics::JointKind::Hip => hip_limit,
            rw_physics::JointKind::Knee => knee_limit,
        };
        assert!(
            angle <= limit + 0.03,
            "{} exceeded its upper limit: {angle} > {limit}",
            id.name()
        );
        assert!(angle.is_finite());
    }
}

#[test]
fn feet_make_ground_contact_without_body_contact() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    for _ in 0..20 {
        sim.step(&[0.0; JointId::COUNT]);
    }
    let state = sim.measure();
    assert!(
        state.contacts.left_foot,
        "left foot should touch the ground"
    );
    assert!(
        state.contacts.right_foot,
        "right foot should touch the ground"
    );
    assert!(
        !state.contacts.body,
        "no non-foot body part should touch the ground while standing"
    );
    assert!(state.torso_height > 1.0);
}

#[test]
fn falling_eventually_produces_body_contact() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    for _ in 0..200 {
        sim.step(&[0.0; JointId::COUNT]);
    }
    let state = sim.measure();
    assert!(
        state.contacts.body,
        "a passive humanoid should eventually fall and touch the ground with its body"
    );
    assert!(state.torso_height < 1.0);
    assert!(state.torso_angle.abs() > 0.5);
}

#[test]
fn joint_anchors_remain_coincident() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    for _ in 0..20 {
        sim.step(&[0.0; JointId::COUNT]);
    }
    for id in JointId::ALL {
        let gap = sim
            .humanoid
            .anchor_gap(&sim.world, id)
            .expect("joint body handles must be valid");
        assert!(gap < 1e-2, "{} anchors drifted apart by {gap} m", id.name());
    }
}

#[test]
fn energy_is_finite_and_additive() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    for _ in 0..20 {
        sim.step(&[0.2, -0.1, 0.1, -0.2]);
    }
    let energy = sim.energy();
    assert!(energy.kinetic.is_finite() && energy.kinetic >= 0.0);
    assert!(energy.potential.is_finite());
    assert!(energy.total.is_finite());
    assert!(approx(
        energy.total,
        energy.kinetic + energy.potential,
        1e-3
    ));
    assert!(energy.actuator_power.is_finite() && energy.actuator_power >= 0.0);
    assert!(approx(
        energy.actuator_energy,
        energy.actuator_power * sim.config.control_dt,
        1e-4
    ));
}

#[test]
fn simulation_is_deterministic_for_fixed_actions() {
    let config = PhysicsConfig::default();
    let mut a = Simulation::new(config.clone()).expect("valid config");
    let mut b = Simulation::new(config).expect("valid config");

    for step in 0..120 {
        let t = step as f32 * 0.02;
        let actions = [
            0.4 * (t * 3.0).sin(),
            0.3 * (t * 5.0).cos(),
            0.4 * (t * 3.0 + 1.0).sin(),
            0.3 * (t * 5.0 + 1.0).cos(),
        ];
        let sa = a.step(&actions);
        let sb = b.step(&actions);
        assert_eq!(sa.actions, sb.actions);

        let diff = (sa.state.torso_position[0] - sb.state.torso_position[0]).abs()
            + (sa.state.torso_position[1] - sb.state.torso_position[1]).abs()
            + (sa.state.torso_angle - sb.state.torso_angle).abs()
            + (sa.state.joint_angles[0] - sb.state.joint_angles[0]).abs();
        assert!(
            diff < 1e-5,
            "simulations diverged at step {step}: diff={diff}"
        );
    }
}

#[test]
fn reset_restores_the_initial_state() {
    let config = PhysicsConfig::default();
    let mut sim = Simulation::new(config).expect("valid config");
    let initial = sim.measure();
    let initial_energy = sim.energy();

    for _ in 0..50 {
        sim.step(&[0.3, -0.4, 0.2, -0.1]);
    }
    assert_ne!(sim.control_steps, 0);

    sim.reset().expect("reset must succeed");
    let after = sim.measure();
    assert_eq!(sim.control_steps, 0);
    assert!(approx(
        after.torso_position[0],
        initial.torso_position[0],
        1e-6
    ));
    assert!(approx(
        after.torso_position[1],
        initial.torso_position[1],
        1e-6
    ));
    assert!(approx(after.torso_angle, initial.torso_angle, 1e-6));
    assert!(approx(sim.energy().total, initial_energy.total, 1e-4));
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn invalid_configurations_are_rejected() {
    let mut config = PhysicsConfig::default();
    config.control_dt = 0.0;
    assert!(Simulation::new(config).is_err());

    let mut config = PhysicsConfig::default();
    config.substeps = 0;
    assert!(Simulation::new(config).is_err());

    let mut config = PhysicsConfig::default();
    config.humanoid.thigh.radius = config.humanoid.thigh.length * 0.5;
    assert!(Simulation::new(config).is_err());

    let mut config = PhysicsConfig::default();
    config.humanoid.spawn.knee_angle = 1.0; // above the default knee limit
    assert!(Simulation::new(config).is_err());
}

#[test]
fn action_sanitisation_is_total() {
    assert_eq!(sanitize_action(f32::NAN), 0.0);
    assert_eq!(sanitize_action(f32::INFINITY), 0.0);
    assert_eq!(sanitize_action(f32::NEG_INFINITY), 0.0);
    assert_eq!(sanitize_action(2.0), 1.0);
    assert_eq!(sanitize_action(-2.0), -1.0);
    assert_eq!(sanitize_action(0.25), 0.25);
    assert_eq!(sanitize_action(-0.25), -0.25);
}

#[test]
fn angle_wrapping_is_canonical() {
    use std::f32::consts::PI;
    assert!(approx(wrap_angle(0.0), 0.0, 1e-6));
    assert!(approx(wrap_angle(2.0 * PI + 0.1), 0.1, 1e-5));
    assert!(approx(wrap_angle(-2.0 * PI - 0.1), -0.1, 1e-5));
    let w = wrap_angle(3.0 * PI);
    assert!(w > -PI && w <= PI);
}

#[test]
fn checked_in_physics_config_parses_and_validates() {
    let text = include_str!("../../../experiments/physics.toml");
    let config: PhysicsConfig = toml::from_str(text).expect("sample config must parse");
    config.validate().expect("sample config must validate");
    let sim = Simulation::new(config).expect("sample config must build a simulation");
    assert!(sim.config.humanoid.total_mass() > 0.0);
}

#[test]
fn hilly_terrain_has_flat_spawn_and_supports_feet() {
    let mut config = PhysicsConfig::default();
    config.terrain.profile = TerrainProfile::Hills {
        amplitude: 0.16,
        wavelength: 4.0,
        start: 2.0,
        ramp: 2.0,
    };

    let mut sim = Simulation::new(config).expect("hilly config must be valid");
    assert!(approx(sim.surface_y(0.0), 0.0, 1e-6));
    assert!(
        sim.surface_y(3.0) > 0.05,
        "the first hill should rise above the spawn apron"
    );

    let mut touched_ground = false;
    for _ in 0..120 {
        sim.step(&[0.0; JointId::COUNT]);
        let contacts = sim.ground_contacts();
        touched_ground |= contacts.left_foot || contacts.right_foot;
    }
    let state = sim.measure();
    assert!(touched_ground, "feet must collide with the heightfield");
    assert!(state.torso_height.is_finite());
    assert!(
        state.torso_position[1] > sim.surface_y(state.torso_position[0]) - 0.1,
        "the torso must stay above the local terrain surface"
    );
}
