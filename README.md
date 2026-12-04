# RustWalker

RustWalker is a from-scratch 2D humanoid walking project in Rust. It combines a
Rapier2D physics simulation, a Burn neural network, a hand-written PPO trainer,
deterministic evaluation, and a Bevy viewer. There is no Python in the training
or evaluation path, no pretrained policy, and no scripted gait used as the
learned result.

The project deliberately separates simulation, learning, orchestration,
evaluation, and presentation. That is why the workspace is split into several
small crates rather than one large binary: each boundary has an independently
testable contract.

## Status

| Phase | Task | Result |
|---|---|---|
| 1 | Stand and balance | Learned. 100% success over 20 episodes, 0% falls, full 20 s horizon. |
| 2 | Forward walking | Partially learned. The best checkpoint reaches 0.299 m/s nominally (68% success at the 0.4 m/s target), 0.351 m/s on high friction, but only 0.210 m/s on low friction. |
| 3 | Terrain curriculum | Not implemented yet. Flat-ground training, friction evaluation, and reset-state randomisation exist. |

All reported numbers come from `rw-evaluate` output in `results/`. No result is
hand-entered or estimated.

## Quick start

Prerequisites: Rust 1.90 or newer and a working GPU/display for the viewer.
The training and evaluation commands are CPU-only by default.

```bash
# Build everything.
cargo build --release

# Train the balance task from scratch (about 2 minutes on a modern CPU).
cargo run --release --bin rw-train -- --config experiments/train_balance.toml

# Continue a run.
cargo run --release --bin rw-train -- --config experiments/train_balance.toml --resume

# Fine-tune the balance policy on forward walking.
cargo run --release --bin rw-train -- \
  --config experiments/train_walk_slow.toml \
  --init-from checkpoints/balance/update_00000200

# Fine-tune the speed-shaped reward from the walk_slow checkpoint.
cargo run --release --bin rw-train -- \
  --config experiments/train_walk_speed.toml \
  --init-from checkpoints/walk_slow/update_00000450

# Continue a run. --updates is the number of updates in this invocation.
cargo run --release --bin rw-train -- \
  --config experiments/train_walk_speed.toml --resume --updates 200

# Evaluate the current best checkpoint plus manual and random baselines.
cargo run --release --bin rw-evaluate -- \
  --config experiments/train_walk_speed.toml \
  --checkpoint checkpoints/walk_speed/update_00000500 \
  --episodes 50 --policies ppo,manual,random --friction-suite \
  --output results/walk_speed_500

# Watch the balance policy.
cargo run --release --bin rw-visualize -- \
  --mode playback --checkpoint checkpoints/balance/update_00000200

# Watch the walking policy.
cargo run --release --bin rw-visualize -- \
  --mode playback --checkpoint checkpoints/walk_speed/update_00000500

# Headless smoke test (no window or display required).
cargo run --release --bin rw-visualize -- \
  --headless --steps 1000 --mode playback \
  --checkpoint checkpoints/walk_speed/update_00000500
```

The viewer uses a real window by default. `--headless --steps N` advances the
simulation without creating a window and prints a deterministic summary, which
is useful for CI and remote machines. A virtual display such as `xvfb-run` is
still required if you want to render on a host without a compositor.

## Workspace layout

```text
crates/rw-physics       Rapier world, humanoid, terrain, contacts, energy
crates/rw-environment   observations, rewards, termination, episode state
crates/rw-agent         Burn actor-critic, action distribution, checkpoint I/O
crates/rw-rl            N-step rollout, GAE, PPO update
crates/rw-training      vectorised collection, metrics, checkpoints, CLI config
crates/rw-evaluation    deterministic episodes, aggregate metrics, baselines
crates/rw-visualization Bevy scene, HUD, viewer state
apps/sim                tiny simulation smoke CLI
apps/train              PPO training CLI
apps/evaluate           evaluation CLI
apps/visualize          interactive viewer
experiments/            checked-in TOML experiment definitions
```

Dataflow:

```text
EnvConfig -> Environment -> observation (17 f32)
                            |
                     Agent (tanh-Gaussian)
                            |
                     action (4 f32) -> Rapier substeps
                            |
                      reward + next state
                            |
             RolloutBatch -> GAE -> PPO -> updated Agent
                            |
                 metrics / checkpoint / evaluation
```

## Simulation

The humanoid has five dynamic rigid bodies: torso, left/right thigh, and
left/right shin. A foot collider is rigidly attached to each shin; there is no
ankle joint. Four revolute motors actuate the hips and knees. Joint limits,
maximum torque, passive viscous damping, friction, gravity, solver iterations,
and substeps are all explicit configuration values.

- Control rate: 50 Hz (`control_dt = 0.02 s`).
- Physics: four Rapier substeps per control step by default.
- Forward is +X, up is +Y, rotations are counter-clockwise.
- Torques are applied as equal-and-opposite angular impulses to the connected
  bodies, so the robot cannot "swim" through the air.
- The world is rebuilt on reset. This removes residual contact manifolds and
  warm-start impulses that would otherwise make an episode depend on the
  previous one.

### Observation (17 values)

| Index | Value |
|---:|---|
| 0 | torso angle / pi |
| 1 | torso angular velocity / 10 |
| 2 | torso X velocity / 5 |
| 3 | torso Y velocity / 5 |
| 4-7 | left hip, left knee, right hip, right knee angle / pi |
| 8-11 | corresponding joint angular velocities / 20 |
| 12 | left foot terrain contact (0/1) |
| 13 | right foot terrain contact (0/1) |
| 14 | non-foot body terrain contact (0/1) |
| 15 | torso height above ground / leg reach |
| 16 | target velocity / 3 |

### Action (4 values)

`[left hip, left knee, right hip, right knee]`, each in `[-1, 1]` and scaled by
that joint's `max_torque`. Non-finite actions become zero; out-of-range actions
are clamped.

### Reward

For control step `dt`, with measured forward displacement `dx` and torso angle
`theta`:

```text
forward   =  w_forward  * clip(dx/dt, -v_cap, +v_cap) * dt
tracking  = -w_tracking * (v_x - v_target)^2 * dt
stability = -w_stability * max(0, |theta| - deadzone)^2 * dt
angular   = -w_angular * omega^2 * dt
energy    = -w_energy * mean(tau_i^2) * dt
survival  =  w_survival * dt                 (zero on termination)
fall      = -w_fall                          (terminal step only)
```

An episode terminates on non-finite state, non-foot ground contact, torso height
below the threshold, or excessive tilt. The time limit is a truncation, not a
fall; GAE bootstraps from the value function on truncation.

## Learning

The agent is a two-hidden-layer actor-critic with `tanh`-squashed Gaussian
actions. The value head shares the trunk. The policy is stochastic during
rollouts and deterministic (mean action) during evaluation.

PPO features:

- GAE(lambda) with configurable gamma and lambda.
- Clipped surrogate objective and value loss.
- Entropy bonus.
- Global gradient-norm clipping.
- Adam optimizer.
- Advantage standardisation.
- Deterministic minibatch shuffling per update.
- Independent environments derived from a master seed.
- Optional Rayon parallel stepping; each environment is owned by one worker.
- Periodic checkpoints containing policy, optimizer state, counters, and the
  complete experiment configuration.

Seeds are explicit and SplitMix64-derived. A fresh run with the same seed
materializes identical initial parameters. Resume restores the policy, optimizer,
update counter, step counter, episode counter, and configuration.

### Checkpoints

```text
checkpoints/<run>/latest
checkpoints/<run>/update_00000200/
  metadata.json
  agent.bin
  optimizer.bin
```

`metadata.json` records the format version, algorithm, observation/action
dimensions, backend, seed, counters, and the full `ExperimentConfig`. Loading a
checkpoint for visualization or evaluation uses the environment stored in that
metadata, so the policy sees the same target velocity, reward, and physics it
was trained with.

## Evaluation

`rw-evaluate` runs deterministic episodes and reports:

- mean, standard deviation, minimum, and maximum reward;
- mean distance and mean forward velocity;
- mean episode length and actuator energy;
- fall rate, truncation rate, and task success rate;
- termination-reason counts;
- environment steps per second.

It always includes honest non-learned baselines:

- `manual`: a hand-written PD balance controller, plus a fixed-frequency swing
  for positive targets. This is explicitly a baseline, not a learned gait.
- `random`: uniform random torques.

Task success is defined as: survive the episode and, for a moving target, reach
at least half the target mean velocity. For a balance target, survive without
drifting faster than 0.25 m/s.

The friction suite evaluates nominal, low, and high ground friction. Reports are
written as JSON, CSV, and Markdown beside the requested output path.

## Visualization

The viewer renders only physics body poses; it does not animate a gait. Limb
positions come from Rapier after every control step. The HUD shows the exact
observation, action, reward, joint angles, contacts, and checkpoint metadata.

Modes:

- `live`: no checkpoint, deterministic manual controller for balance tasks and
  random control for moving targets. Clearly labelled as a baseline.
- `playback`: a checkpoint replayed deterministically in the environment stored
  in its metadata.
- `training`: a checkpoint plus training metrics. The viewer tails the run's
  `metrics.jsonl` and polls the run's `latest` pointer once per second. When the
  trainer writes a new checkpoint, the viewer hot-reloads that policy without
  interrupting or pausing the simulation.

Controls:

| Key | Action |
|---|---|
| Space | pause/resume |
| R | reset |
| Up / Down | simulation speed |
| Left / Right | change target velocity |
| L | reload the checkpoint |
| Esc | quit |

## Reproducibility and tests

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

Tests cover physics invariants, joint limits, reset determinism, observation
bounds, reward components, PPO clipping and GAE, checkpoint round-trips,
training resume, evaluation aggregates, and the no-checkpoint viewer path.

Determinism guarantees apply to the same binary, platform, and thread count.
Rapier is built with `enhanced-determinism`; environment resets rebuild the
world. Rayon parallel stepping is deterministic because environments are
independent and results are collected in index order.

## Current measured results

Balance checkpoint `checkpoints/balance/update_00000200`, 20 episodes per
policy/scenario:

| policy | scenario | reward | distance | velocity | fall rate | success |
|---|---|---:|---:|---:|---:|---:|
| PPO | nominal | 8.150 | -1.235 m | -0.062 m/s | 0% | 100% |
| PPO | low friction | 8.143 | -1.300 m | -0.065 m/s | 0% | 100% |
| PPO | high friction | 8.154 | -1.216 m | -0.061 m/s | 0% | 100% |
| manual | nominal | -5.321 | -0.125 m | -0.389 m/s | 100% | 0% |
| random | nominal | -5.681 | -0.424 m | -0.566 m/s | 100% | 0% |

Walking checkpoint `checkpoints/walk_speed/update_00000500`, 50 episodes per
policy/scenario:

| policy | scenario | reward | distance | velocity | length | fall rate | success |
|---|---|---:|---:|---:|---:|---:|---:|
| PPO | nominal | -3.447 | 5.989 m | 0.299 m/s | 1000.0 | 0% | 68% |
| PPO | low friction | -6.820 | 3.709 m | 0.210 m/s | 911.3 | 10% | 10% |
| PPO | high friction | -1.386 | 7.011 m | 0.351 m/s | 1000.0 | 0% | 92% |
| manual | nominal | -9.318 | -0.104 m | -0.342 m/s | 15.1 | 100% | 0% |
| random | nominal | -12.751 | -0.440 m | -0.587 m/s | 35.8 | 100% | 0% |

The walking policy is a genuine learned forward gait, not a scripted animation.
It clears the 0.2 m/s success threshold in 68% of nominal and 92% of high-friction
episodes. Low friction remains the weak point: the policy reaches 0.210 m/s but
falls in 10% of episodes and succeeds only 10% of the time. The remaining work is
robustness and terrain generalisation, not a claim that walking is solved.

## Limitations and next work

- Ankles are not modelled; the foot is rigidly attached to the shin.
- Phase 2 walking is reliable on nominal and high friction, but not yet on low friction (10% success).
- Terrain is a flat finite slab. Slopes, steps, obstacles, and friction patches
  are designed for in the collision groups but not implemented.
- Domain randomisation currently covers reset velocity only. Mass, motor
  strength, latency, and sensor noise are not randomised.
- The viewer's `training` mode tails the last metric and hot-reloads new
  checkpoints, but it does not plot metric history or launch training itself.
  Start training separately and point the viewer at a checkpoint in that run;
  the run's `latest` pointer keeps it current.
- GPU training is feature-gated (`--features gpu`) and has not been benchmarked
  on this machine.
- Metrics are JSONL; there is no dashboard or plotting dependency.

## License

MIT OR Apache-2.0.
