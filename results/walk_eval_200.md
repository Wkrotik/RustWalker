# RustWalker evaluation

Checkpoint: `checkpoints/walk/update_00000200`

10 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | 3.126 | 2.571 | 0.129 | 998.4 | 1127.97 | 10.0% | 0.0% | 13340 |
| manual | nominal | -5.605 | -0.103 | -0.346 | 14.8 | 138.96 | 100.0% | 0.0% | 32838 |
| random | nominal | -6.326 | -0.370 | -0.553 | 32.0 | 204.19 | 100.0% | 0.0% | 32682 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
