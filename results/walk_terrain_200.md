# RustWalker evaluation

Checkpoint: `checkpoints/walk_terrain/update_00000200`

50 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -3.573 | 4.557 | 0.222 | 981.0 | 2322.43 | 2.0% | 86.0% | 12200 |
| ppo | low_friction | -7.105 | 2.470 | 0.134 | 960.5 | 1254.49 | 8.0% | 4.0% | 11042 |
| ppo | high_friction | -2.930 | 4.993 | 0.250 | 1000.0 | 2647.01 | 0.0% | 98.0% | 11985 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
