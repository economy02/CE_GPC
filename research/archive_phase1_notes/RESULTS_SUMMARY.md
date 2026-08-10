# RESULTS_SUMMARY.md

## Current Research State

Current first-pass structure:

```text
robot-specific MPPI teacher
-> common task-space dataset
-> shared task-space Flow policy
-> robot-specific executor
```

The shared representation is:

```text
obs = [current_ee, goal, goal - current_ee]
y = future_ee - current_ee
```

Flow does not output joint actions. It outputs a task-space motion prior, and
the robot-specific executor turns that reference into joint motion.

## 1. Teacher MPPI Quality

Source:

```text
recordings/teacher_mppi_summary_all.json
recordings/teacher_mppi_summary_lite6_relaxed.json
recordings/teacher_mppi_summary_lite6_100try.json
```

| Robot | Success | Mean Final Error | Mean Reached Step | Note |
|---|---:|---:|---:|---|
| Franka | 100% | 2.02 cm | 38.6 | strong teacher |
| Lite6, strict 3 cm | 50% | 3.29 cm | 66.4 | tolerance-sensitive |
| Lite6, practical 4 cm | 80% | 3.87 cm | 80.8 | visually reliable |
| Lite6, relaxed 5 cm | 100% | 4.60 cm | 72.1 | reliable under practical tolerance |
| UR5e | 100% | 2.44 cm | 64.6 | strong teacher |

Conclusion:

```text
Franka and UR5e provide reliable teacher data under the strict 3 cm criterion.
Lite6 is not a failure case; it is tolerance-sensitive. It reaches targets
reliably at 5 cm tolerance, but has lower precision under the strict 3 cm
criterion.
```

Lite6 radius sensitivity from `teacher_mppi_eval_lite6_100try.csv`:

| Success Radius | Success |
|---|---:|
| 3 cm | 5% |
| 4 cm | 5% |
| 5 cm | 100% |
| 6 cm | 100% |

Interpretation:

```text
Lite6 usually converges to the 4.5-5.0 cm band. For presentation/demo purposes
it appears successful, while strict numerical success depends strongly on the
tolerance threshold.
```

## 2. Task-Space Dataset

Source:

```text
recordings/task_space_mppi_dataset_all.npz
recordings/task_space_dataset_sanity_summary.json
recordings/task_space_dataset_sanity.png
```

Dataset size:

```text
N = 876
y shape = [876, 15, 3]
```

| Robot | Samples | Positive Improvement | Goal Cosine | Mean Improvement |
|---|---:|---:|---:|---:|
| Franka | 160 | 100.0% | 0.937 | 3.81 cm |
| Lite6 | 428 | 99.8% | 0.811 | 0.97 cm |
| UR5e | 288 | 100.0% | 0.887 | 1.73 cm |

Conclusion:

```text
The dataset is directionally valid. Most samples move toward the goal. The
targets are local receding-horizon references, not full one-shot demonstrations.
```

## 3. Shared Task-Space Flow

### Franka + UR5e Model

Sources:

```text
recordings/task_space_flow_franka_ur5e.pkl
recordings/task_space_flow_franka_ur5e_outputs_summary.json
recordings/task_space_flow_franka_ur5e_outputs.png
```

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.932 | 0.882 | 3.91 cm | 3.24 cm |
| UR5e | 0.885 | 0.755 | 1.70 cm | 1.42 cm |

Conclusion:

```text
The shared Flow model learns a plausible task-space motion prior for Franka and
UR5e. Franka is cleaner; UR5e is weaker but still positive.
```

### All-Robot Model

Sources:

```text
recordings/task_space_flow_all.pkl
recordings/task_space_flow_all_outputs_summary.json
recordings/task_space_flow_all_outputs.png
```

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.924 | 0.845 | 3.79 cm | 2.49 cm |
| Lite6 | 0.814 | 0.576 | 0.96 cm | 1.04 cm |
| UR5e | 0.919 | 0.737 | 1.89 cm | 1.44 cm |

Conclusion:

```text
Adding Lite6 makes the shared policy less clean under the current dataset. This
is likely due to lower Lite6 precision and the original strict target
definition, not complete task failure. Lite6 should be reported as a
tolerance-sensitive small embodiment.
```

### All-Robot Model With Relaxed Lite6 Data

Sources:

```text
recordings/task_space_mppi_dataset_lite6_relaxed.npz
recordings/task_space_mppi_dataset_all_lite6_relaxed.npz
recordings/task_space_flow_all_lite6_relaxed.pkl
recordings/task_space_flow_all_lite6_relaxed_outputs_summary.json
recordings/task_space_flow_all_lite6_relaxed_outputs.png
```

Dataset merge:

| Robot | Samples |
|---|---:|
| Franka | 160 |
| Lite6 relaxed | 316 |
| UR5e | 288 |

Training summary:

```text
target improve = 2.04 cm, target cosine = 0.887
model improve  = 1.62 cm, model cosine  = 0.711
```

Robot-wise output:

| Robot | Teacher Cosine | Flow Cosine | Teacher Improve | Flow Improve |
|---|---:|---:|---:|---:|
| Franka | 0.933 | 0.886 | 3.84 cm | 2.77 cm |
| Lite6 | 0.839 | 0.505 | 1.02 cm | 0.83 cm |
| UR5e | 0.877 | 0.767 | 1.63 cm | 1.44 cm |

Conclusion:

```text
Replacing Lite6 with relaxed teacher data slightly improves the overall Flow
model compared with the previous all-robot model, but Lite6 remains the weakest
robot in generated trajectory direction. This suggests the main issue is not
only success/failure labeling; Lite6 teacher trajectories are short/local and
harder for the shared Flow model to represent cleanly.
```

## 4. Execution Baselines

Sources:

```text
recordings/task_space_flow_ik_eval_franka_ur5e_policy_summary.json
recordings/flow_mppi_tracking_franka_ur5e_policy_summary.json
recordings/goal_mppi_tracking_summary_all.json
```

| Method | Franka | Lite6 | UR5e |
|---|---:|---:|---:|
| Goal + MPPI | 100% | 30% | 100% |
| Flow + MPPI | 60% | 10% | 50% |
| Flow + IK | 40% | 0% | 0% |

Note:

```text
Execution baseline values above use the existing strict/random setting. Lite6
performance improves substantially when evaluated with a practical 5 cm
tolerance and reachable left/right/height targets.
```

Conclusion:

```text
Flow+IK is too weak as an executor. Flow+MPPI improves over Flow+IK, which
supports the proposed hierarchy. Goal+MPPI remains the strongest baseline on
this simple reaching task.
```

Main interpretation:

```text
Flow is a cross-embodiment motion prior, not a replacement for MPPI. For simple
reaching, MPPI-only is stronger because the cost is already easy and direct. The
value of Flow+MPPI is architectural: shared task-space prior plus robot-specific
correction.
```

## 5. Video Capture Checklist

Use the viewer harnesses below for manual screen recording.

### A. MPPI Only / Goal+MPPI

Purpose:

```text
Show the strongest robot-specific baseline.
```

Command:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_mppi_tracking.py --robot franka --reference-source goal --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --success-radius 0.04 --success-hold-steps 2 --num-samples 256 --planning-horizon 15 --replan-every 5 --reset-on-success --retarget-on-success
```

### B. Flow + MPPI

Purpose:

```text
Show the proposed hierarchy: Flow reference plus MPPI correction.
```

Command:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_mppi_tracking.py --robot franka --policy recordings/task_space_flow_franka_ur5e.pkl --reference-source flow --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --success-radius 0.04 --success-hold-steps 2 --num-samples 256 --planning-horizon 15 --replan-every 5 --ref-scale 2.0 --flow-lookahead -1 --reset-on-success --retarget-on-success
```

### C. Flow + IK

Purpose:

```text
Show that direct IK decoding is weaker and can produce awkward posture/drift.
```

Command:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_task_space_ik.py --robot franka --policy recordings/task_space_flow_franka_ur5e.pkl --reference-source flow --ref-scale 2.0 --max-dq 0.06 --ik-gain 1.5
```

Note: `view_task_space_ik.py` is a secondary viewer. The main recording target
should be `view_flow_mppi_tracking.py`.

### D. Flow-Only Reference Viewer

Purpose:

```text
Show the learned Flow prior directly: current EE, final goal, and generated
future task-space reference points.
```

Command:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/view_flow_reference.py --robot franka --policy recordings/task_space_flow_franka_ur5e.pkl --target-mode random --target-axis yz --target-radius-min 0.08 --target-radius-max 0.14 --planning-horizon 15 --ref-scale 2.0 --retarget-sec 2.0
```

Legend:

```text
blue  = current EE
red   = final goal
green = Flow-generated future reference trajectory
```

### E. Flow Output Plot

Purpose:

```text
Show that the shared Flow model generates target-directed task-space references.
```

Artifacts:

```text
recordings/task_space_flow_franka_ur5e_outputs.png
recordings/task_space_flow_all_outputs.png
recordings/task_space_flow_all_lite6_relaxed_outputs.png
```

## 6. Recommended Next Steps

1. Use `Franka + UR5e` as the main strict-tolerance shared Flow result.
2. Report Lite6 separately as a tolerance-sensitive small embodiment:
   - strict 3 cm: weak
   - relaxed/practical 5 cm: reliable
3. Tune Flow+MPPI reference:
   - `--ref-scale`
   - `--flow-lookahead`
   - target sampling range
4. Add a cleaner video script only if manual viewer recording is too annoying.
5. For a stronger research result, move beyond simple reaching:
   - waypoint reaching
   - obstacle/approach-direction constraint
   - via-point path preference

Why:

```text
Simple point reaching is too favorable to MPPI-only. Flow+MPPI becomes more
meaningful when the learned motion prior encodes a path preference that is not
captured by the terminal target alone.
```
