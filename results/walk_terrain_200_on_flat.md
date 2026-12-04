# RustWalker evaluation

Checkpoint: `checkpoints/walk_terrain/update_00000200`

50 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -3.235 | 5.953 | 0.298 | 1000.0 | 3238.43 | 0.0% | 86.0% | 11778 |
| ppo | low_friction | -10.103 | 2.785 | 0.139 | 1000.0 | 1306.38 | 0.0% | 4.0% | 11254 |
| ppo | high_friction | -2.201 | 6.481 | 0.324 | 1000.0 | 3594.53 | 0.0% | 96.0% | 12150 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
