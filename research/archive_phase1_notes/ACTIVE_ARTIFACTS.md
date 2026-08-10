# ACTIVE_ARTIFACTS.md

## Keep

These files are active Phase 1 evidence and should be kept.

Teacher MPPI:

```text
recordings/teacher_mppi_eval_all.csv
recordings/teacher_mppi_summary_all.json
recordings/teacher_mppi_eval_lite6_relaxed.csv
recordings/teacher_mppi_summary_lite6_relaxed.json
recordings/teacher_mppi_eval_lite6_100try.csv
recordings/teacher_mppi_summary_lite6_100try.json
```

Datasets:

```text
recordings/task_space_mppi_dataset_all.npz
recordings/task_space_mppi_dataset_lite6_relaxed.npz
recordings/task_space_mppi_dataset_all_lite6_relaxed.npz
recordings/task_space_mppi_dataset_franka_ur5e_lite6_fewshot.npz
recordings/task_space_mppi_dataset_franka_ur5e_lite6_fewshot20.npz
recordings/task_space_mppi_dataset_ur5e_lite6_franka_zero.npz
recordings/task_space_mppi_dataset_ur5e_lite6_franka_fewshot20.npz
recordings/task_space_mppi_dataset_all_balanced160.npz
recordings/task_space_mppi_dataset_all_summary.json
recordings/task_space_mppi_dataset_lite6_relaxed_summary.json
```

Flow policies:

```text
recordings/task_space_flow_franka_ur5e.pkl
recordings/task_space_flow_all.pkl
recordings/task_space_flow_all_lite6_relaxed.pkl
recordings/task_space_flow_franka_ur5e_lite6_fewshot.pkl
recordings/task_space_flow_franka_ur5e_lite6_fewshot20.pkl
recordings/task_space_flow_ur5e_lite6_to_franka_zero.pkl
recordings/task_space_flow_ur5e_lite6_franka_fewshot20.pkl
recordings/task_space_flow_all_balanced160.pkl
```

Plots and summaries:

```text
recordings/task_space_dataset_sanity.png
recordings/task_space_dataset_sanity_all_lite6_relaxed.png
recordings/task_space_flow_franka_ur5e_outputs.png
recordings/task_space_flow_all_outputs.png
recordings/task_space_flow_all_lite6_relaxed_outputs.png
recordings/task_space_flow_franka_ur5e_lite6_fewshot_outputs.png
recordings/task_space_flow_franka_ur5e_lite6_fewshot20_outputs.png
recordings/task_space_flow_ur5e_lite6_to_franka_zero_outputs.png
recordings/task_space_flow_ur5e_lite6_franka_fewshot20_outputs.png
recordings/task_space_flow_all_balanced160_outputs.png
```

Balanced all-robot model:

```text
recordings/task_space_mppi_dataset_all_balanced160.npz
recordings/task_space_flow_all_balanced160.pkl
```

Counts:

| Robot | Samples |
|---|---:|
| Franka | 160 |
| Lite6 | 160 |
| UR5e | 160 |

Balanced generated sanity:

```text
target improve = 2.21 cm, target cosine = 0.891
model improve  = 2.07 cm, model cosine  = 0.766
```

## Few-Shot Calibration

Purpose:

```text
Check whether small Lite6 calibration data improves transfer from
Franka+UR5e to Lite6.
```

Current few-shot variants:

| Dataset | Franka | UR5e | Lite6 |
|---|---:|---:|---:|
| `task_space_mppi_dataset_franka_ur5e_lite6_fewshot.npz` | 160 | 288 | 32 |
| `task_space_mppi_dataset_franka_ur5e_lite6_fewshot20.npz` | 160 | 288 | 63 |
| `task_space_mppi_dataset_ur5e_lite6_franka_zero.npz` | 0 | 288 | 316 |
| `task_space_mppi_dataset_ur5e_lite6_franka_fewshot20.npz` | 32 | 288 | 316 |

Recommended viewer model:

```text
recordings/task_space_flow_franka_ur5e_lite6_fewshot20.pkl
recordings/task_space_flow_ur5e_lite6_franka_fewshot20.pkl
```

Execution baselines:

```text
recordings/task_space_flow_ik_eval_franka_ur5e_policy_summary.json
recordings/flow_mppi_tracking_franka_ur5e_policy_summary.json
recordings/goal_mppi_tracking_summary_all.json
```

## Archived

Scratch or superseded quick-check files are moved here:

```text
recordings/archive_phase1_scratch/
```

Current archived files:

```text
recordings/archive_phase1_scratch/task_space_ik_eval.csv
recordings/archive_phase1_scratch/task_space_ik_eval_summary.json
recordings/archive_phase1_scratch/teacher_mppi_eval_lite6.csv
recordings/archive_phase1_scratch/teacher_mppi_summary_lite6.json
```

## Rule

Do not delete experiment artifacts unless they are clearly temporary.

Use this instead:

```text
move questionable files into recordings/archive_phase1_scratch/
```
