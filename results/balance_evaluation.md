# RustWalker evaluation

Checkpoint: `checkpoints/balance/update_00000200`

20 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | 8.150 | -1.235 | -0.062 | 1000.0 | 1626.61 | 0.0% | 100.0% | 13166 |
| ppo | low_friction | 8.143 | -1.300 | -0.065 | 1000.0 | 1621.17 | 0.0% | 100.0% | 13215 |
| ppo | high_friction | 8.154 | -1.216 | -0.061 | 1000.0 | 1623.51 | 0.0% | 100.0% | 12791 |
| manual | nominal | -5.321 | -0.125 | -0.389 | 16.0 | 92.97 | 100.0% | 0.0% | 33495 |
| manual | low_friction | -5.534 | -0.204 | -0.486 | 21.0 | 329.92 | 100.0% | 0.0% | 33956 |
| manual | high_friction | -5.460 | -0.114 | -0.381 | 15.0 | 142.33 | 100.0% | 0.0% | 33497 |
| random | nominal | -5.681 | -0.424 | -0.566 | 35.8 | 219.91 | 100.0% | 0.0% | 34070 |
| random | low_friction | -5.654 | -0.420 | -0.556 | 37.5 | 223.84 | 100.0% | 0.0% | 30897 |
| random | high_friction | -5.680 | -0.441 | -0.575 | 35.8 | 215.78 | 100.0% | 0.0% | 33366 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
