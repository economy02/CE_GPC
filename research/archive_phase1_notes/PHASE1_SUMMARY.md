# PHASE1_SUMMARY.md

## Phase 1 Goal

Phase 1 tested whether cross-embodiment control should be built around shared
joint actions or shared task-space motion.

Final Phase 1 direction:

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

Key design decision:

```text
Flow does not directly output joint actions. Flow outputs a common end-effector
reference trajectory. Robot-specific MPPI/IK then executes it.
```

## Implemented Harnesses

| File | Purpose |
|---|---|
| `examples/evaluate_teacher_mppi.py` | MPPI-only teacher evaluation |
| `examples/collect_task_space_dataset.py` | MPPI rollout to task-space dataset |
| `examples/merge_task_space_datasets.py` | Replace/merge robot datasets |
| `examples/plot_task_space_dataset.py` | Dataset sanity plots |
| `examples/train_task_space_flow.py` | Shared task-space Flow training |
| `examples/plot_task_space_flow_outputs.py` | Teacher-vs-Flow output plots |
| `examples/evaluate_task_space_ik.py` | Flow/Goal + IK evaluation |
| `examples/view_task_space_ik.py` | Flow/Goal + IK viewer |
| `examples/evaluate_flow_mppi_tracking.py` | Flow/Goal + MPPI evaluation |
| `examples/view_flow_mppi_tracking.py` | Flow/Goal + MPPI viewer |
| `examples/view_flow_reference.py` | Flow-only reference viewer |

## Main Artifacts

Teacher and datasets:

```text
recordings/teacher_mppi_summary_all.json
recordings/teacher_mppi_summary_lite6_100try.json
recordings/task_space_mppi_dataset_all.npz
recordings/task_space_mppi_dataset_lite6_relaxed.npz
recordings/task_space_mppi_dataset_all_lite6_relaxed.npz
```

Flow policies:

```text
recordings/task_space_flow_franka_ur5e.pkl
recordings/task_space_flow_all.pkl
recordings/task_space_flow_all_lite6_relaxed.pkl
```

Plots:

```text
recordings/task_space_dataset_sanity.png
recordings/task_space_flow_franka_ur5e_outputs.png
recordings/task_space_flow_all_outputs.png
recordings/task_space_flow_all_lite6_relaxed_outputs.png
```

Execution summaries:

```text
recordings/task_space_flow_ik_eval_franka_ur5e_policy_summary.json
recordings/flow_mppi_tracking_franka_ur5e_policy_summary.json
recordings/goal_mppi_tracking_summary_all.json
```

Full detailed result table:

```text
research/RESULTS_SUMMARY.md
```

Artifact keep/archive list:

```text
research/ACTIVE_ARTIFACTS.md
```

## Results

### 1. Teacher MPPI

| Robot | Success | Mean Final Error | Interpretation |
|---|---:|---:|---|
| Franka | 100% | 2.02 cm | strong strict teacher |
| UR5e | 100% | 2.44 cm | strong strict teacher |
| Lite6, 3 cm strict | 50% | 3.29 cm | precision-sensitive |
| Lite6, 5 cm relaxed | 100% | 4.60 cm | reliable practical teacher |

Lite6 radius sensitivity:

| Radius | Success |
|---|---:|
| 3 cm | 5% |
| 4 cm | 5% |
| 5 cm | 100% |
| 6 cm | 100% |

Conclusion:

```text
Lite6 is not a failure case. It is a smaller, tolerance-sensitive embodiment
that reliably reaches around the 4.5-5.0 cm band.
```

### 2. Task-Space Dataset

Original all-robot dataset:

```text
N = 876
y shape = [876, 15, 3]
```

Dataset sanity:

| Robot | Samples | Positive Improvement | Goal Cosine | Mean Improvement |
|---|---:|---:|---:|---:|
| Franka | 160 | 100.0% | 0.937 | 3.81 cm |
| Lite6 | 428 | 99.8% | 0.811 | 0.97 cm |
| UR5e | 288 | 100.0% | 0.887 | 1.73 cm |

Conclusion:

```text
The shared representation is valid: most teacher trajectories point toward the
goal. The references are local receding-horizon trajectories, not one-shot
full demonstrations.
```

### 3. Shared Flow

Franka+UR5e model:

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.932 | 0.882 | 3.91 cm | 3.24 cm |
| UR5e | 0.885 | 0.755 | 1.70 cm | 1.42 cm |

All-robot model with relaxed Lite6 data:

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.933 | 0.886 | 3.84 cm | 2.77 cm |
| Lite6 | 0.839 | 0.505 | 1.02 cm | 0.83 cm |
| UR5e | 0.877 | 0.767 | 1.63 cm | 1.44 cm |

Conclusion:

```text
Shared Flow learns a plausible task-space motion prior, especially for Franka
and UR5e. Lite6 remains harder because its teacher trajectories are short and
local.
```

### 4. Execution

| Method | Franka | Lite6 | UR5e |
|---|---:|---:|---:|
| Goal + MPPI | 100% | 30% | 100% |
| Flow + MPPI | 60% | 10% | 50% |
| Flow + IK | 40% | 0% | 0% |

Interpretation:

```text
Flow+IK is too weak as the main executor. Flow+MPPI is better than Flow+IK,
which supports the hierarchy. However, simple point reaching is still easiest
for Goal+MPPI because the task cost is direct and simple.
```

## Phase 1 Conclusions

1. Joint-space policy transfer is not the right first path for this project.
2. A common task-space representation is feasible across embodiments.
3. Shared Flow can learn target-directed EE reference trajectories.
4. Robot-specific MPPI is still needed for stable execution.
5. Flow+MPPI is architecturally meaningful, but simple reaching does not expose
   its strongest advantage because MPPI-only already solves the task well.
6. Lite6 should be described as a tolerance-sensitive small embodiment, not as
   a failed robot.

Core claim supported by Phase 1:

```text
Cross-embodiment sharing is more plausible in task space than in joint action
space. A shared Flow policy can provide a motion prior, while robot-specific
MPPI handles embodiment-specific execution.
```

## Viewer Commands For Recording

MPPI-only:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_mppi_tracking.py --robot franka --reference-source goal --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --success-radius 0.04 --success-hold-steps 2 --num-samples 256 --planning-horizon 15 --replan-every 5 --reset-on-success --retarget-on-success
```

Flow+MPPI:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_mppi_tracking.py --robot franka --policy recordings/task_space_flow_franka_ur5e.pkl --reference-source flow --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --success-radius 0.04 --success-hold-steps 2 --num-samples 256 --planning-horizon 15 --replan-every 5 --ref-scale 2.0 --flow-lookahead -1 --reset-on-success --retarget-on-success
```

Flow-only reference:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_reference.py --robot franka --policy recordings/task_space_flow_franka_ur5e.pkl --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --planning-horizon 15 --ref-scale 2.0 --retarget-sec 2.0
```

Lite6 practical MPPI-only:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_mppi_tracking.py --robot lite6 --reference-source goal --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --success-radius 0.05 --success-hold-steps 2 --num-samples 256 --planning-horizon 15 --replan-every 5 --reset-on-success --retarget-on-success
```

## Phase 2 Recommendation

The next research step should not only tune point reaching. It should make the
task one where a learned motion prior matters.

Recommended Phase 2 task:

```text
via-point reaching / path-preference reaching
```

Example:

```text
current EE -> required intermediate waypoint -> final goal
```

Why:

```text
Point reaching makes Goal+MPPI too strong. A via-point or path-preference task
creates a situation where Flow can encode the desired path prior, and MPPI can
handle robot-specific tracking and stabilization.
```

Phase 2 deliverables:

1. Waypoint task definition.
2. MPPI teacher dataset with waypoint/path preference.
3. Shared Flow trained on waypoint trajectories.
4. Flow+MPPI vs Goal+MPPI comparison.
5. Viewer recordings showing path-level behavior, not just final reaching.

Detailed Phase 2 plan:

```text
research/PHASE2_TASK_PLAN.md
```
