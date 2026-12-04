# RustWalker evaluation

Checkpoint: `checkpoints/balance/update_00000002`

2 episodes per policy/scenario, evaluation seed 10000.

| policy | scenario | reward | distance (m) | velocity (m/s) | length | energy (J) | fall rate | success | steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ppo | nominal | -5.802 | -0.839 | -0.719 | 57.0 | 219.35 | 100.0% | 0.0% | 599 |
| ppo | low_friction | -5.745 | -0.726 | -0.658 | 51.0 | 202.65 | 100.0% | 0.0% | 574 |
| ppo | high_friction | -5.800 | -0.745 | -0.686 | 50.5 | 196.01 | 100.0% | 0.0% | 639 |
| manual | nominal | -5.321 | -0.125 | -0.389 | 16.0 | 92.97 | 100.0% | 0.0% | 826 |
| manual | low_friction | -5.534 | -0.204 | -0.486 | 21.0 | 329.92 | 100.0% | 0.0% | 928 |
| manual | high_friction | -5.460 | -0.114 | -0.381 | 15.0 | 142.33 | 100.0% | 0.0% | 826 |
| random | nominal | -5.452 | -0.249 | -0.469 | 25.5 | 160.56 | 100.0% | 0.0% | 979 |
| random | low_friction | -5.450 | -0.246 | -0.462 | 25.5 | 160.02 | 100.0% | 0.0% | 940 |
| random | high_friction | -5.445 | -0.250 | -0.470 | 25.5 | 159.92 | 100.0% | 0.0% | 932 |

Success: for target velocity >= 0.1 m/s, survive and reach at least half the target mean velocity; for balance targets, survive without drifting faster than 0.25 m/s. Fall rate counts terminal episodes, not time-limit truncations.
