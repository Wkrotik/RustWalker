# RustWalker evaluation

Checkpoint: `checkpoints/walk_speed/update_00000500`

50 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -3.447 | 5.989 | 0.299 | 1000.0 | 3027.34 | 0.0% | 68.0% | 10161 |
| ppo | low_friction | -6.820 | 3.709 | 0.210 | 911.3 | 1481.74 | 10.0% | 10.0% | 9624 |
| ppo | high_friction | -1.386 | 7.011 | 0.351 | 1000.0 | 3611.14 | 0.0% | 92.0% | 12082 |
| manual | nominal | -9.318 | -0.104 | -0.342 | 15.1 | 150.33 | 100.0% | 0.0% | 31584 |
| manual | low_friction | -9.298 | -0.103 | -0.343 | 15.0 | 143.58 | 100.0% | 0.0% | 29705 |
| manual | high_friction | -9.349 | -0.107 | -0.347 | 15.2 | 153.65 | 100.0% | 0.0% | 33135 |
| random | nominal | -12.751 | -0.440 | -0.587 | 35.8 | 219.93 | 100.0% | 0.0% | 33079 |
| random | low_friction | -12.690 | -0.433 | -0.579 | 36.2 | 220.60 | 100.0% | 0.0% | 30163 |
| random | high_friction | -13.013 | -0.464 | -0.610 | 36.4 | 221.33 | 100.0% | 0.0% | 29720 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
