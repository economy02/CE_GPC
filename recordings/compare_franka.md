# Flow + MPPI Comparison

| Robot | Method | Success | Diverged | Final Error | Min Error | Reached Step | Solve Time |
|---|---|---:|---:|---:|---:|---:|---:|
| franka | goal_mppi | 100.0% | 0.0% | 3.42 cm | 3.42 cm | 25.8 | 0.151s |
| franka | ur5e_lite6_to_franka_zero | 85.0% | 0.0% | 6.42 cm | 3.96 cm | 29.3 | 0.159s |
| franka | ur5e_lite6_franka_fewshot20 | 75.0% | 0.0% | 11.90 cm | 4.02 cm | 34.3 | 0.090s |
| franka | all_relaxed | 85.0% | 0.0% | 4.77 cm | 3.91 cm | 36.6 | 0.164s |
| franka | balanced160 | 90.0% | 0.0% | 4.62 cm | 4.04 cm | 33.4 | 0.164s |
