# RustWalker evaluation

Checkpoint: `checkpoints/walk_slow/update_00000450`

20 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | 6.146 | 3.419 | 0.171 | 1000.0 | 1532.65 | 0.0% | 0.0% | 15122 |
| ppo | low_friction | 4.770 | 3.180 | 0.173 | 907.0 | 1296.13 | 20.0% | 0.0% | 14290 |
| ppo | high_friction | 4.602 | 2.795 | 0.140 | 1000.0 | 1707.74 | 0.0% | 0.0% | 12357 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
