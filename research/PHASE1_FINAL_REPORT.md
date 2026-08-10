# PHASE1_FINAL_REPORT.md

## Phase 1 Objective

Phase 1 tested a practical cross-embodiment control structure for Lite6, UR5e,
and Franka.

Final tested architecture:

```text
robot-specific MPPI teacher
-> common task-space trajectory dataset
-> shared task-space Flow policy
-> robot-specific executor
```

Shared representation:

```text
obs = [current_ee, goal, goal - current_ee]
y = future_ee - current_ee
```

Key decision:

```text
The shared policy does not output joint actions.
It outputs task-space end-effector reference trajectories.
Robot-specific MPPI/IK handles execution.
```

## Implemented Scripts

| File | Purpose |
|---|---|
| `examples/evaluate_teacher_mppi.py` | MPPI teacher success evaluation |
| `examples/collect_task_space_dataset.py` | Task-space dataset collection from MPPI |
| `examples/merge_task_space_datasets.py` | Dataset merging/replacement |
| `examples/make_fewshot_task_space_dataset.py` | Source-full + target few-shot dataset |
| `examples/balance_task_space_dataset.py` | Equal sample-count dataset |
| `examples/plot_task_space_dataset.py` | Dataset sanity plots |
| `examples/train_task_space_flow.py` | Shared task-space Flow training |
| `examples/plot_task_space_flow_outputs.py` | Teacher-vs-Flow trajectory plots |
| `examples/evaluate_task_space_ik.py` | Flow/Goal + IK evaluation |
| `examples/evaluate_flow_mppi_tracking.py` | Flow/Goal + MPPI evaluation |
| `examples/compare_flow_mppi_policies.py` | Automatic comparison table |
| `examples/view_flow_reference.py` | Flow-only viewer |
| `examples/view_flow_mppi_tracking.py` | Flow/Goal + MPPI viewer |

## Teacher MPPI

| Robot | Setting | Success | Mean Final Error | Interpretation |
|---|---|---:|---:|---|
| Franka | strict | 100% | 2.02 cm | strong teacher |
| UR5e | strict | 100% | 2.44 cm | strong teacher |
| Lite6 | 3 cm strict | 50% | 3.29 cm | precision-sensitive |
| Lite6 | 5 cm relaxed | 100% | 4.60 cm | reliable practical teacher |

Lite6 radius sensitivity:

| Radius | Success |
|---|---:|
| 3 cm | 5% |
| 4 cm | 5% |
| 5 cm | 100% |
| 6 cm | 100% |

Conclusion:

```text
Lite6 is not a failed robot. It is a smaller, tolerance-sensitive embodiment
that reliably reaches around the 4.5-5.0 cm band.
```

## Dataset Results

Original all-robot dataset:

```text
recordings/task_space_mppi_dataset_all.npz
N = 876
y shape = [876, 15, 3]
```

| Robot | Samples | Positive Improvement | Goal Cosine | Mean Improvement |
|---|---:|---:|---:|---:|
| Franka | 160 | 100.0% | 0.937 | 3.81 cm |
| Lite6 | 428 | 99.8% | 0.811 | 0.97 cm |
| UR5e | 288 | 100.0% | 0.887 | 1.73 cm |

Balanced dataset:

```text
recordings/task_space_mppi_dataset_all_balanced160.npz
Franka 160, Lite6 160, UR5e 160
```

| Robot | Samples | Positive Improvement | Goal Cosine | Mean Improvement |
|---|---:|---:|---:|---:|
| Franka | 160 | 100.0% | 0.937 | 3.81 cm |
| Lite6 | 160 | 100.0% | 0.817 | 0.98 cm |
| UR5e | 160 | 100.0% | 0.881 | 1.74 cm |

Conclusion:

```text
The common task-space representation is directionally valid. The teacher
trajectories usually move toward the goal, but they are local receding-horizon
references rather than full demonstrations.
```

## Flow-Only Results

All-robot model with relaxed Lite6:

```text
recordings/task_space_flow_all_lite6_relaxed.pkl
```

| Metric | Value |
|---|---:|
| Model improvement | 1.62 cm |
| Model cosine | 0.711 |

Balanced all-robot model:

```text
recordings/task_space_flow_all_balanced160.pkl
```

| Metric | Value |
|---|---:|
| Model improvement | 2.07 cm |
| Model cosine | 0.766 |

Balanced robot-wise output:

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.946 | 0.880 | 3.63 cm | 2.81 cm |
| Lite6 | 0.839 | 0.633 | 1.00 cm | 1.53 cm |
| UR5e | 0.857 | 0.719 | 1.56 cm | 1.32 cm |

Conclusion:

```text
Balanced sampling improves Flow-only trajectory quality. The shared Flow model
does learn directional task-space priors, but Lite6 remains the hardest robot.
```

## Transfer Checks

Franka+UR5e -> Lite6:

| Model | Lite6 Flow Cosine | Lite6 Flow Improve |
|---|---:|---:|
| Zero-shot | 0.428 | 0.90 cm |
| Lite6 few-shot 20% | 0.569 | 1.43 cm |

UR5e+Lite6 -> Franka:

| Model | Franka Flow Cosine | Franka Flow Improve |
|---|---:|---:|
| Zero-shot | 0.778 | 1.70 cm |
| Franka few-shot 20% | 0.832 | 2.16 cm |

Interpretation:

```text
Few-shot target-robot calibration improves direction metrics, but it does not
fully solve execution stability.
```

## Flow + MPPI Execution Comparison

Automatic comparison results:

```text
recordings/compare_lite6.md
recordings/compare_franka.md
```

Lite6, practical 5 cm success radius:

| Method | Success | Diverged | Final Error | Min Error |
|---|---:|---:|---:|---:|
| Goal+MPPI | 100% | 0% | 4.87 cm | 4.87 cm |
| Franka+UR5e -> Lite6 zero-shot Flow | 40% | 0% | 11.17 cm | 6.01 cm |
| Franka+UR5e + Lite6 few-shot20 Flow | 50% | 0% | 9.51 cm | 5.86 cm |
| All relaxed Flow | 40% | 0% | 7.20 cm | 6.04 cm |
| Balanced160 Flow | 60% | 0% | 7.78 cm | 5.78 cm |

Franka, 4 cm success radius:

| Method | Success | Diverged | Final Error | Min Error |
|---|---:|---:|---:|---:|
| Goal+MPPI | 100% | 0% | 3.42 cm | 3.42 cm |
| UR5e+Lite6 -> Franka zero-shot Flow | 85% | 0% | 6.42 cm | 3.96 cm |
| UR5e+Lite6 + Franka few-shot20 Flow | 75% | 0% | 11.90 cm | 4.02 cm |
| All relaxed Flow | 85% | 0% | 4.77 cm | 3.91 cm |
| Balanced160 Flow | 90% | 0% | 4.62 cm | 4.04 cm |

Execution conclusion:

```text
Goal+MPPI remains strongest on simple point reaching. Flow+MPPI can work, and
balanced data improves it, but direct Flow reference tracking is not robust
enough to claim strong zero-shot cross-embodiment transfer.
```

## Main Limitations

1. The Flow policy only sees 3D EE geometry and does not know robot scale,
   workspace, joint limits, or singularity/feasibility.
2. The output `future_ee - current_ee` is not robot-scale normalized.
3. Dataset imbalance can bias the shared policy toward one robot's motion style.
4. Flow is currently used as a direct MPPI tracking target, which is brittle
   when the reference is short or infeasible.
5. Simple point reaching is too favorable to MPPI-only, so Flow has little room
   to show a path-prior advantage.

Observed symptom:

```text
Flow-only references generally point toward the target, but they are often
short and clustered near the start. Flow+MPPI can then drift or fail when the
target is farther or near a difficult workspace region.
```

## Phase 1 Claim

Supported:

```text
Task-space sharing is more plausible than direct joint-action transfer.
A shared Flow model can learn cross-robot directional EE motion priors.
Balanced sampling and few-shot calibration improve transfer metrics.
```

Not yet supported:

```text
Robust zero-shot execution across embodiments.
Flow+MPPI outperforming Goal+MPPI on simple point reaching.
```

Final honest conclusion:

```text
Simple 3D relative task-space Flow is useful as a motion-prior prototype, but
it is insufficient for robust cross-embodiment control without embodiment
conditioning, scale normalization, or a softer integration with MPPI.
```

## Phase 2 Direction

Technical fixes:

1. Balanced robot sampling.
2. Robot scale normalization:

```text
y_norm = (future_ee - current_ee) / reach_scale(robot)
y = y_norm * reach_scale(target_robot)
```

3. Add simple embodiment descriptor:

```text
robot_id_onehot, reach_scale, normalized_goal_distance
```

4. Use Flow as a soft prior inside MPPI:

```text
MPPI cost =
  goal_distance_cost
  + smoothness_cost
  + lambda_flow * ||EE_candidate_traj - Flow_reference_traj||^2
```

Task fix:

```text
via-point reaching / path-preference reaching
```

Why:

```text
Simple point reaching makes MPPI-only too strong. A via-point task makes the
path matter, so Flow can show value as a learned cross-embodiment motion prior.
```

Detailed next-task plan:

```text
research/PHASE2_TASK_PLAN.md
```

