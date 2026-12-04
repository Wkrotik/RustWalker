//! Bevy visualization for RustWalker.
//!
//! The physics environment is the single source of truth: every rendered limb
//! is placed from the Rapier body pose after the most recent control step. No
//! animation is authored. The HUD exposes the exact observation, action, reward,
//! and checkpoint metadata so a viewer can distinguish a learned policy from a
//! baseline.
//!
//! Controls: Space pause/resume, R reset, Up/Down simulation speed, Left/Right
//! target velocity, L reload the checkpoint.

use std::path::{Path, PathBuf};

use bevy::camera::ScalingMode;
use bevy::prelude::*;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use tracing::{info, warn};

use rw_agent::Agent;
use rw_environment::{ACTION_DIM, EnvConfig, Environment, OBSERVATION_DIM};
use rw_evaluation::{AgentPolicy, ManualPolicy, Policy, RandomPolicy};
use rw_physics::{JointId, PartId};
use rw_training::CheckpointManager;

const CONTROL_Z: f32 = 1.0;
const JOINT_Z: f32 = 2.0;
const GROUND_Z: f32 = -1.0;

/// Which behavior is being shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualizationMode {
    /// Interactive physics with a learned policy or baseline.
    Live,
    /// A saved policy played back deterministically with the same environment.
    Playback,
    /// A saved policy shown with its training-progress metrics.
    Training,
}

impl VisualizationMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "live" => Ok(Self::Live),
            "playback" => Ok(Self::Playback),
            "training" => Ok(Self::Training),
            other => Err(format!(
                "unknown mode {other:?}; expected live, playback, or training"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Playback => "playback",
            Self::Training => "training",
        }
    }
}

enum Controller {
    Agent(Box<AgentPolicy>),
    Manual(ManualPolicy),
    Random(RandomPolicy),
}

impl Controller {
    fn act(&mut self, observation: &[f32], rng: &mut ChaCha12Rng) -> [f32; ACTION_DIM] {
        match self {
            Self::Agent(policy) => policy.act(observation, rng),
            Self::Manual(policy) => policy.act(observation, rng),
            Self::Random(policy) => policy.act(observation, rng),
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Agent(_) => "PPO",
            Self::Manual(_) => "manual baseline",
            Self::Random(_) => "random baseline",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainingMetric {
    update: u64,
    reward: Option<f32>,
    length: Option<f32>,
    steps_per_second: f64,
}

/// All mutable visualization state. Physics runs on a fixed control clock; the
/// renderer never integrates poses itself.
#[derive(Resource)]
pub struct Viewer {
    pub environment: Environment,
    pub mode: VisualizationMode,
    pub paused: bool,
    pub speed: f32,
    pub accumulator: f32,
    pub seed: u64,
    pub checkpoint: Option<PathBuf>,
    pub episode_reward: f32,
    pub episodes: u32,
    pub total_steps: u64,
    pub actions: [f32; ACTION_DIM],
    pub training_metric: Option<TrainingMetric>,
    metric_path: Option<PathBuf>,
    controller: Controller,
    rng: ChaCha12Rng,
}

impl Viewer {
    /// Build a viewer from an environment configuration and optional checkpoint.
    /// Playback/training require a checkpoint; live falls back to a deterministic
    /// manual baseline only when no checkpoint is supplied, and labels it as such.
    pub fn new(
        mut environment: EnvConfig,
        checkpoint: Option<PathBuf>,
        mode: VisualizationMode,
    ) -> anyhow::Result<Self> {
        if matches!(
            mode,
            VisualizationMode::Playback | VisualizationMode::Training
        ) && checkpoint.is_none()
        {
            anyhow::bail!("--mode {} requires --checkpoint", mode.label());
        }

        let (controller, checkpoint, training_metric, metric_path) =
            if let Some(directory) = checkpoint {
                let metadata = CheckpointManager::read_metadata(&directory)?;
                // The checkpoint is the authority for the environment used in
                // training; otherwise observation/reward/target would silently
                // differ from what the policy learned on.
                environment = metadata.config.environment.clone();
                let device = burn::tensor::Device::flex();
                let agent = Agent::load(
                    OBSERVATION_DIM,
                    ACTION_DIM,
                    metadata.config.agent.clone(),
                    &device,
                    &directory.join("agent.bin"),
                )?;
                let metric_path = (mode == VisualizationMode::Training)
                    .then(|| metadata.config.run.results_root().join("metrics.jsonl"));
                let metric = metric_path.as_deref().and_then(load_last_metric);
                (
                    Controller::Agent(Box::new(AgentPolicy::new(agent))),
                    Some(directory),
                    metric,
                    metric_path,
                )
            } else {
                if environment.target_velocity.abs() < 1e-6 {
                    (
                        Controller::Manual(ManualPolicy::new(0.0, environment.physics.control_dt)),
                        None,
                        None,
                        None,
                    )
                } else {
                    (Controller::Random(RandomPolicy::new()), None, None, None)
                }
            };

        let seed = environment.seed;
        let mut sim_environment = Environment::new(environment)?;
        // Environment::new seeds its own reset; force the configured seed.
        sim_environment.reset(seed);
        let mut viewer = Self {
            environment: sim_environment,
            mode,
            paused: false,
            speed: 1.0,
            accumulator: 0.0,
            seed,
            checkpoint,
            episode_reward: 0.0,
            episodes: 0,
            total_steps: 0,
            actions: [0.0; ACTION_DIM],
            training_metric,
            metric_path,
            controller,
            rng: ChaCha12Rng::seed_from_u64(seed),
        };
        viewer.reset();
        Ok(viewer)
    }

    pub fn reset(&mut self) {
        self.environment.reset(self.seed ^ self.episodes as u64);
        self.episode_reward = 0.0;
        self.accumulator = 0.0;
        self.actions = [0.0; ACTION_DIM];
    }

    pub fn reload_checkpoint(&mut self) -> anyhow::Result<()> {
        self.reload_checkpoint_inner(true)
    }

    fn reload_checkpoint_inner(&mut self, pause: bool) -> anyhow::Result<()> {
        let Some(directory) = self.checkpoint.clone() else {
            return Ok(());
        };
        let metadata = CheckpointManager::read_metadata(&directory)?;
        let device = burn::tensor::Device::flex();
        let agent = Agent::load(
            OBSERVATION_DIM,
            ACTION_DIM,
            metadata.config.agent.clone(),
            &device,
            &directory.join("agent.bin"),
        )?;
        self.controller = Controller::Agent(Box::new(AgentPolicy::new(agent)));
        self.metric_path = (self.mode == VisualizationMode::Training)
            .then(|| metadata.config.run.results_root().join("metrics.jsonl"));
        self.training_metric = self.metric_path.as_deref().and_then(load_last_metric);
        if pause {
            self.paused = true;
        }
        info!(checkpoint = %directory.display(), "reloaded policy");
        Ok(())
    }

    /// In training mode, follow the run's `latest` pointer so the rendered
    /// body advances to newly written checkpoints without interrupting an
    /// interactive session. The trainer writes checkpoint directories and the
    /// `latest` file atomically, so polling this file is safe.
    fn follow_latest_checkpoint(&mut self) {
        if self.mode != VisualizationMode::Training {
            return;
        }
        let Some(current) = self.checkpoint.clone() else {
            return;
        };
        let Some(root) = current.parent() else {
            return;
        };
        let name = match std::fs::read_to_string(root.join("latest")) {
            Ok(pointer) => pointer.trim().to_owned(),
            Err(_) => return,
        };
        if name.is_empty() {
            return;
        }
        let latest = if Path::new(&name).is_absolute() {
            PathBuf::from(&name)
        } else {
            root.join(&name)
        };
        if latest == current {
            return;
        }
        let previous = self.checkpoint.replace(latest.clone());
        if let Err(error) = self.reload_checkpoint_inner(false) {
            warn!(
                checkpoint = %latest.display(),
                %error,
                "could not reload latest checkpoint; keeping previous policy"
            );
            self.checkpoint = previous;
        }
    }

    /// Advance the simulation by a fixed number of control steps without a
    /// renderer. Deterministic and used by headless smoke tests.
    pub fn advance_steps(&mut self, steps: usize) {
        for _ in 0..steps {
            self.fixed_step();
        }
    }

    fn fixed_step(&mut self) {
        let observation = self.environment.observation();
        let action = self.controller.act(&observation, &mut self.rng);
        let result = self.environment.step(&action);
        self.actions = action;
        self.episode_reward += result.reward;
        self.total_steps += 1;
        if result.terminated || result.truncated {
            self.episodes += 1;
            let seed = self.rng.random::<u64>();
            self.environment.reset(seed);
            self.episode_reward = 0.0;
        }
    }
}

fn load_last_metric(path: &Path) -> Option<TrainingMetric> {
    let text = std::fs::read_to_string(path).ok()?;
    let last = text.lines().rfind(|line| !line.trim().is_empty())?;
    let value: serde_json::Value = serde_json::from_str(last).ok()?;
    Some(TrainingMetric {
        update: value.get("update")?.as_u64()?,
        reward: value
            .get("mean_episode_reward")
            .and_then(serde_json::Value::as_f64)
            .map(|value| value as f32),
        length: value
            .get("mean_episode_length")
            .and_then(serde_json::Value::as_f64)
            .map(|value| value as f32),
        steps_per_second: value
            .get("steps_per_second")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0),
    })
}

#[derive(Component)]
struct HumanoidPart(PartId);

#[derive(Component)]
struct JointMarker(JointId);

#[derive(Component)]
struct HudText;

#[derive(Component)]
struct CameraRig;

/// Add all visualization systems to a Bevy app.
pub fn build_plugin(app: &mut App) {
    app.add_systems(Startup, setup_scene).add_systems(
        Update,
        (
            keyboard_input,
            step_simulation,
            refresh_training_metric,
            sync_parts,
            sync_joints,
            camera_follow,
            draw_gizmos,
            update_hud,
        )
            .chain(),
    );
}

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    viewer: Res<Viewer>,
) {
    commands.spawn((
        Camera2d,
        Projection::from(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical {
                viewport_height: 3.0,
            },
            ..OrthographicProjection::default_2d()
        }),
        Transform::from_xyz(1.0, 1.2, 10.0),
        CameraRig,
    ));

    let terrain = &viewer.environment.simulation().config.terrain;
    let points = terrain.surface_points();
    let segment_mesh = meshes.add(Rectangle::new(1.0, 1.0));
    let segment_material = materials.add(Color::srgb(0.20, 0.23, 0.26));
    for pair in points.windows(2) {
        let [x0, y0] = pair[0];
        let [x1, y1] = pair[1];
        let dx = x1 - x0;
        let dy = y1 - y0;
        let length = dx.hypot(dy);
        let angle = dy.atan2(dx);
        let normal = Vec2::new(-angle.sin(), angle.cos());
        let centre =
            Vec2::new((x0 + x1) * 0.5, (y0 + y1) * 0.5) - normal * (terrain.thickness * 0.5);
        commands.spawn((
            Mesh2d(segment_mesh.clone()),
            MeshMaterial2d(segment_material.clone()),
            Transform {
                translation: Vec3::new(centre.x, centre.y, GROUND_Z),
                rotation: Quat::from_rotation_z(angle),
                scale: Vec3::new(length, terrain.thickness, 1.0),
            },
            Name::new("ground segment"),
        ));
    }

    let humanoid = &viewer.environment.simulation().humanoid;
    let config = &humanoid.config;
    let torso_color = Color::srgb(0.86, 0.87, 0.90);
    let leg_color = Color::srgb(0.52, 0.70, 0.92);
    let foot_color = Color::srgb(0.95, 0.72, 0.35);

    commands.spawn((
        Mesh2d(meshes.add(Rectangle::new(config.torso.width, config.torso.height))),
        MeshMaterial2d(materials.add(torso_color)),
        Transform::from_xyz(0.0, 0.0, CONTROL_Z),
        HumanoidPart(PartId::Torso),
        Name::new("torso"),
    ));

    for part in [
        PartId::LeftThigh,
        PartId::LeftShin,
        PartId::RightThigh,
        PartId::RightShin,
    ] {
        let (width, height) = match part {
            PartId::LeftThigh | PartId::RightThigh => {
                (config.thigh.radius * 2.0, config.thigh.length)
            }
            PartId::LeftShin | PartId::RightShin => (config.shin.radius * 2.0, config.shin.length),
            _ => unreachable!(),
        };
        commands.spawn((
            Mesh2d(meshes.add(Rectangle::new(width, height))),
            MeshMaterial2d(materials.add(leg_color)),
            Transform::from_xyz(0.0, 0.0, CONTROL_Z),
            HumanoidPart(part),
            Name::new(part.name()),
        ));
    }

    for part in [PartId::LeftFoot, PartId::RightFoot] {
        commands.spawn((
            Mesh2d(meshes.add(Rectangle::new(config.foot.length, config.foot.height))),
            MeshMaterial2d(materials.add(foot_color)),
            Transform::from_xyz(0.0, 0.0, CONTROL_Z),
            HumanoidPart(part),
            Name::new(part.name()),
        ));
    }

    for id in JointId::ALL {
        commands.spawn((
            Mesh2d(meshes.add(Circle::new(0.035))),
            MeshMaterial2d(materials.add(Color::srgb(0.98, 0.35, 0.30))),
            Transform::from_xyz(0.0, 0.0, JOINT_Z),
            JointMarker(id),
            Name::new(format!("joint_{:?}", id)),
        ));
    }

    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: px(16),
            top: px(14),
            ..default()
        },
        Text::new("RustWalker"),
        TextFont::from_font_size(14.0),
        TextColor(Color::WHITE),
        HudText,
    ));
}

fn keyboard_input(
    keys: Res<ButtonInput<KeyCode>>,
    mut viewer: ResMut<Viewer>,
    mut exit: MessageWriter<AppExit>,
) {
    if keys.just_pressed(KeyCode::Space) {
        viewer.paused = !viewer.paused;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        viewer.reset();
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        viewer.speed = (viewer.speed + 0.25).min(8.0);
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        viewer.speed = (viewer.speed - 0.25).max(0.25);
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        let target = (viewer.environment.target_velocity() + 0.1).min(2.0);
        viewer.environment.set_target_velocity(target);
    }
    if keys.just_pressed(KeyCode::ArrowLeft) {
        let target = (viewer.environment.target_velocity() - 0.1).max(0.0);
        viewer.environment.set_target_velocity(target);
    }
    if keys.just_pressed(KeyCode::KeyL)
        && let Err(error) = viewer.reload_checkpoint()
    {
        warn!("could not reload checkpoint: {error:#}");
    }
    if keys.just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
    }
}

fn step_simulation(time: Res<Time>, mut viewer: ResMut<Viewer>) {
    if viewer.paused {
        return;
    }
    let dt = viewer.environment.config().physics.control_dt;
    viewer.accumulator += time.delta_secs() * viewer.speed;
    // Bound catch-up work after a stall so rendering stays responsive.
    let max_steps = 80;
    let mut steps = 0;
    while viewer.accumulator >= dt && steps < max_steps {
        viewer.fixed_step();
        viewer.accumulator -= dt;
        steps += 1;
    }
    if steps == max_steps {
        viewer.accumulator = 0.0;
    }
}

fn sync_parts(viewer: Res<Viewer>, mut query: Query<(&HumanoidPart, &mut Transform)>) {
    let simulation = viewer.environment.simulation();
    let world = &simulation.world;
    let humanoid = &simulation.humanoid;
    for (part, mut transform) in &mut query {
        let (body, local_offset) = match part.0 {
            PartId::Torso => (humanoid.torso, [0.0, 0.0]),
            PartId::LeftThigh => (humanoid.legs[0].thigh, [0.0, 0.0]),
            PartId::LeftShin => (humanoid.legs[0].shin, [0.0, 0.0]),
            PartId::RightThigh => (humanoid.legs[1].thigh, [0.0, 0.0]),
            PartId::RightShin => (humanoid.legs[1].shin, [0.0, 0.0]),
            PartId::LeftFoot => (
                humanoid.legs[0].shin,
                [
                    humanoid.config.foot.forward_offset,
                    -humanoid.config.shin.length * 0.5 - humanoid.config.foot.height * 0.5,
                ],
            ),
            PartId::RightFoot => (
                humanoid.legs[1].shin,
                [
                    humanoid.config.foot.forward_offset,
                    -humanoid.config.shin.length * 0.5 - humanoid.config.foot.height * 0.5,
                ],
            ),
        };
        let Some(rigid_body) = world.bodies.get(body) else {
            continue;
        };
        let pose = rigid_body.position();
        let angle = pose.rotation.angle();
        let (sin, cos) = angle.sin_cos();
        let x = pose.translation.x + local_offset[0] * cos - local_offset[1] * sin;
        let y = pose.translation.y + local_offset[0] * sin + local_offset[1] * cos;
        transform.translation = Vec3::new(x, y, CONTROL_Z);
        transform.rotation = Quat::from_rotation_z(angle);
    }
}

fn sync_joints(viewer: Res<Viewer>, mut query: Query<(&JointMarker, &mut Transform)>) {
    let simulation = viewer.environment.simulation();
    let world = &simulation.world;
    let humanoid = &simulation.humanoid;
    for (marker, mut transform) in &mut query {
        let joint = &humanoid.joints[marker.0.index()];
        if let Some(point) = humanoid.world_anchor(world, joint.parent, joint.local_anchor1) {
            transform.translation = Vec3::new(point.x, point.y, JOINT_Z);
        }
    }
}

fn camera_follow(
    time: Res<Time>,
    viewer: Res<Viewer>,
    mut query: Query<&mut Transform, With<CameraRig>>,
) {
    let torso = viewer.environment.simulation().measure().torso_position;
    let target_x = torso[0] + 0.8;
    let target_y = viewer.environment.simulation().surface_y(torso[0]) + 1.15;
    for mut transform in &mut query {
        let blend = (time.delta_secs() * 4.0).min(1.0);
        transform.translation.x += (target_x - transform.translation.x) * blend;
        transform.translation.y += (target_y - transform.translation.y) * blend;
    }
}

fn draw_gizmos(mut gizmos: Gizmos, viewer: Res<Viewer>) {
    let state = viewer.environment.measure();
    let x = state.torso_position[0];
    let ground = viewer.environment.simulation().surface_y(x);
    let direction = Color::srgb(0.55, 0.85, 0.65);
    gizmos.line_2d(
        Vec2::new(x, ground + 0.02),
        Vec2::new(x + 0.6, ground + 0.02),
        direction,
    );
    gizmos.line_2d(
        Vec2::new(x, ground + 0.02),
        Vec2::new(x, ground + 0.18),
        direction,
    );

    // One-metre ground ticks make displacement legible as the camera follows.
    let first = (x - 6.0).floor();
    for offset in 0..13 {
        let tick = first + offset as f32;
        gizmos.line_2d(
            Vec2::new(tick, ground - 0.02),
            Vec2::new(tick, ground - 0.12),
            Color::srgba(1.0, 1.0, 1.0, 0.18),
        );
    }
}

fn refresh_training_metric(time: Res<Time>, mut viewer: ResMut<Viewer>, mut elapsed: Local<f32>) {
    if viewer.mode != VisualizationMode::Training {
        return;
    }
    *elapsed += time.delta_secs();
    if *elapsed < 1.0 {
        return;
    }
    *elapsed = 0.0;
    viewer.follow_latest_checkpoint();
    let Some(path) = viewer.metric_path.clone() else {
        return;
    };
    if let Some(metric) = load_last_metric(&path) {
        viewer.training_metric = Some(metric);
    }
}

fn update_hud(viewer: Res<Viewer>, mut query: Query<&mut Text, With<HudText>>) {
    if let Some(mut text) = query.iter_mut().next() {
        let state = viewer.environment.measure();
        let target = viewer.environment.target_velocity();
        let contacts = state.contacts;
        let status = if viewer.paused { "PAUSED" } else { "running" };
        let mode = viewer.mode.label();
        let source = viewer
            .checkpoint
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "no checkpoint".to_string());
        let training = viewer
            .training_metric
            .as_ref()
            .map(|metric| {
                format!(
                    "\ntraining update {}  reward {}  length {}  steps/s {:.0}",
                    metric.update,
                    metric
                        .reward
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "-".to_string()),
                    metric
                        .length
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "-".to_string()),
                    metric.steps_per_second,
                )
            })
            .unwrap_or_default();
        text.0 = format!(
            "RustWalker  [{mode}]  {status}  speed {:.2}x\n\
             policy: {}\nsource: {source}\n\
             step {}  episode {}  return {:.3}  target {:.2} m/s\n\
             torso x {:.3} y {:.3} angle {:+.3} rad\n\
             velocity ({:+.3}, {:+.3}) m/s  height {:.3} m\n\
             contacts  left {}  right {}  body {}\n\
             joints (rad)  L hip {:+.3}  L knee {:+.3}  R hip {:+.3}  R knee {:+.3}\n\
             joint vel     L hip {:+.2}  L knee {:+.2}  R hip {:+.2}  R knee {:+.2}\n\
             action        L hip {:+.2}  L knee {:+.2}  R hip {:+.2}  R knee {:+.2}\n\
             keys: Space pause  R reset  Up/Down speed  Left/Right target  L reload  Esc quit{}",
            viewer.speed,
            viewer.controller.label(),
            viewer.total_steps,
            viewer.episodes,
            viewer.episode_reward,
            target,
            state.torso_position[0],
            state.torso_position[1],
            state.torso_angle,
            state.torso_linear_velocity[0],
            state.torso_linear_velocity[1],
            state.torso_height,
            contacts.left_foot as u8,
            contacts.right_foot as u8,
            contacts.body as u8,
            state.joint_angles[0],
            state.joint_angles[1],
            state.joint_angles[2],
            state.joint_angles[3],
            state.joint_velocities[0],
            state.joint_velocities[1],
            state.joint_velocities[2],
            state.joint_velocities[3],
            viewer.actions[0],
            viewer.actions[1],
            viewer.actions[2],
            viewer.actions[3],
            training,
        );
    }
}
