# RustWalker evaluation

Checkpoint: `checkpoints/walk_speed/update_00000300`

30 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -4.991 | 4.575 | 0.232 | 981.3 | 2204.39 | 3.3% | 50.0% | 13899 |
| ppo | low_friction | -7.434 | 3.160 | 0.215 | 818.4 | 1306.94 | 23.3% | 6.7% | 12902 |
| ppo | high_friction | -3.907 | 5.134 | 0.271 | 955.6 | 2556.19 | 6.7% | 73.3% | 14804 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
