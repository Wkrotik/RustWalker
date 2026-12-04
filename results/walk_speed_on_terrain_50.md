# RustWalker evaluation

Checkpoint: `checkpoints/walk_speed/update_00000500`

50 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -9.747 | 3.844 | 0.286 | 750.3 | 1833.82 | 72.0% | 12.0% | 11978 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
