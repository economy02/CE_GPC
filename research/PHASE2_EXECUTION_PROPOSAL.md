# PHASE2_EXECUTION_PROPOSAL.md

## Why Phase 2 Is Needed

Phase 1 showed:

```text
Goal+MPPI is still strongest on simple point reaching.
Shared Flow learns a useful direction prior.
Zero-shot cross-embodiment transfer is weak.
Few-shot and balanced sampling help, but do not solve execution stability.
```

The most important Phase 1 numbers:

| Target Robot | Method | Success | Note |
|---|---|---:|---|
| Lite6 | Goal+MPPI | 100% | direct reaching baseline |
| Lite6 | Franka+UR5e zero-shot Flow+MPPI | 40% | weak zero-shot |
| Lite6 | Franka+UR5e + Lite6 few-shot20 Flow+MPPI | 50% | small improvement |
| Lite6 | Balanced160 Flow+MPPI | 60% | best Flow result, still below MPPI |
| Franka | Goal+MPPI | 100% | direct reaching baseline |
| Franka | UR5e+Lite6 zero-shot Flow+MPPI | 85% | partial transfer |
| Franka | Balanced160 Flow+MPPI | 90% | best Flow result, still below MPPI |

Main conclusion:

```text
Simple point reaching is not the right task to prove Flow's value.
The task must require a path prior, not only final target reaching.
```

## Recommended Phase 2 Task

Use:

```text
via-point reaching / path-preference reaching
```

Task:

```text
current EE -> visible waypoint -> final goal
```

Why this is the best next task:

```text
1. It is still simple and controllable.
2. It does not require contact or object dynamics.
3. It visually shows whether the policy learned a path.
4. Goal+MPPI with only final target will tend to go directly.
5. Flow can show value by generating a waypoint-following reference.
```

Avoid obstacle avoidance for now:

```text
obstacles add collision costs, geometry tuning, and failure ambiguity.
via-point reaching isolates the path-prior question first.
```

## Phase 2 Success Definition

An episode succeeds only if:

```text
1. EE reaches the waypoint radius.
2. After that, EE reaches the final goal radius.
```

Suggested radii:

```text
Franka: 0.04 m
UR5e:   0.04 m
Lite6:  0.05 m
```

Recommended target sampling:

```text
axis: yz
target radius: 0.06-0.10 m first
then 0.08-0.14 m after stable
```

Recommended waypoint sampling:

```text
waypoint = midpoint(current_ee, goal) + offset
```

Offset:

```text
y: random left/right, 0.06-0.12 m
z: random up/down or upward-biased, 0.04-0.08 m
```

The waypoint should be visibly separated from the final target.

## What To Compare

Minimum comparison:

| Method | Meaning |
|---|---|
| Goal+MPPI | only final target, no waypoint information |
| Waypoint+MPPI teacher | oracle controller, active target switches waypoint -> goal |
| Flow-only | generated reference path visualization |
| Flow+MPPI | Flow reference tracked by robot-specific MPPI |

Important:

```text
Do not claim Flow beats MPPI only by comparing against a waypoint-aware MPPI
oracle. The important contrast is Goal+MPPI final-only vs Flow+MPPI path-prior.
```

## Phase 2 Architecture

### Dataset Representation

Use a richer observation than Phase 1:

```text
obs = [
  current_ee,
  waypoint,
  goal,
  waypoint - current_ee,
  goal - current_ee,
  phase,
  robot_descriptor
]
```

Initial `robot_descriptor`:

```text
robot_id_onehot
reach_scale
normalized_goal_distance
normalized_waypoint_distance
```

Output:

```text
y = future_ee - current_ee
```

Recommended improvement:

```text
y_norm = y / reach_scale(robot)
```

At inference:

```text
y = y_norm * reach_scale(target_robot)
```

## Why Scale Normalization Matters

Phase 1 symptom:

```text
Flow-only references pointed roughly toward the target, but were often too
short and clustered near the start.
```

Likely reason:

```text
The same metric EE movement means different things for different robot sizes.
```

Example:

```text
Franka 4 cm movement / 80 cm reach = 5%
Lite6 1 cm movement / 20 cm reach = 5%
```

Without normalization:

```text
the model averages metric motions and can produce references with poor scale.
```

With normalization:

```text
the model learns movement relative to each robot's scale.
```

## Implementation Order

## Step 1 - Waypoint MPPI Teacher

Create:

```text
examples/evaluate_waypoint_mppi.py
```

Status:

```text
implemented
```

Behavior:

```text
1. sample goal and waypoint
2. active target = waypoint
3. switch active target to final goal after waypoint success
4. log waypoint success, final success, final distance, pass/fail phase
```

First run:

```text
Franka only, 10 episodes
```

Completion:

```text
Franka success >= 80%
```

Then:

```text
UR5e 10 episodes
Lite6 10 episodes with 5 cm tolerance
```

## Step 2 - Waypoint Dataset Collector

Create:

```text
examples/collect_waypoint_task_space_dataset.py
```

Fields:

```text
obs
y
current_ee
waypoint
goal
phase
robot_id
robot_name
reach_scale
success
teacher_cost
```

Start small:

```text
Franka 20 episodes
UR5e 20 episodes
Lite6 20 episodes
```

Balance:

```text
same samples per robot
```

## Step 3 - Train Waypoint Flow

Extend:

```text
examples/train_task_space_flow.py
```

or create:

```text
examples/train_waypoint_task_space_flow.py
```

Use:

```text
MLP 256,256
horizon 15
balanced robot sampling
scale-normalized y
embodiment descriptor
```

Training order:

```text
1. Franka-only overfit
2. Franka+UR5e
3. all robots balanced
4. leave-one-out transfer
5. few-shot target calibration
```

## Step 4 - Flow-Only Viewer

Create:

```text
examples/view_waypoint_flow_reference.py
```

Markers:

```text
blue   = current EE
yellow = waypoint
red    = final goal
green  = Flow reference trajectory
```

Pass criteria:

```text
green trajectory visibly bends toward waypoint, then toward goal
```

## Step 5 - Flow + MPPI Execution

Create:

```text
examples/evaluate_waypoint_flow_mppi.py
examples/view_waypoint_flow_mppi.py
```

Initial execution mode:

```text
Flow reference is used as a direct target, same as Phase 1.
```

If unstable, switch to:

```text
Flow-as-soft-prior MPPI
```

Cost:

```text
J =
  J_goal
  + J_control
  + lambda_flow * sum_k ||EE_candidate[k] - Flow_ref[k]||^2
```

Recommended:

```text
lambda_flow small, so MPPI can ignore infeasible Flow references.
```

## Phase 2 Result Table

Produce:

```text
recordings/phase2_waypoint_compare_lite6.md
recordings/phase2_waypoint_compare_franka.md
recordings/phase2_waypoint_compare_ur5e.md
```

Metrics:

```text
waypoint_success_rate
final_success_rate
both_success_rate
mean_final_error
mean_waypoint_min_error
mean_path_deviation
divergence_rate
mean_solve_time
```

## Recommended First Concrete Task

Start with:

```text
Franka waypoint teacher harness
```

Reason:

```text
Franka has the cleanest Phase 1 teacher and largest margin from singularity.
If the waypoint task fails on Franka, the task/cost is wrong.
If it works on Franka, add UR5e and Lite6.
```

Then immediately build:

```text
Franka+UR5e waypoint dataset
```

This lets us test:

```text
Franka+UR5e -> Lite6 zero-shot waypoint transfer
```

which is the clearest continuation from Phase 1.

## Current Phase 2 Status

Implemented hidden-waypoint prior setup:

```text
teacher input: current EE, waypoint, goal
student Flow input: current EE, goal, goal-current_ee
student target: teacher future EE trajectory
```

Current teacher rule:

```text
waypoint = goal + [0, 0, 0.08]
```

Current main training subset:

```text
phase0 only
```

Meaning:

```text
The Flow policy learns the approach-from-above stage only. Final goal
stabilization is handled by Goal+MPPI in a second stage.
```

Current datasets:

```text
recordings/phase2_waypoint_hidden_dataset_franka_above_phase0.npz
recordings/phase2_waypoint_hidden_dataset_ur5e_above_phase0.npz
recordings/phase2_waypoint_hidden_dataset_franka_ur5e_above_phase0.npz
recordings/phase2_waypoint_hidden_dataset_franka_ur5e_above_phase0_balanced188.npz
```

Current models:

```text
recordings/phase2_waypoint_hidden_flow_franka_above_phase0.pkl
recordings/phase2_waypoint_hidden_flow_ur5e_above_phase0.pkl
recordings/phase2_waypoint_hidden_flow_franka_ur5e_above_phase0.pkl
recordings/phase2_waypoint_hidden_flow_franka_ur5e_above_phase0_balanced188.pkl
```

Current execution viewer:

```text
examples/view_hidden_flow_then_goal_mppi.py
```

What to test next:

```text
1. Franka-only model -> UR5e test
2. UR5e-only model -> Franka test
3. balanced Franka+UR5e model -> Franka and UR5e test
```

Evaluation question:

```text
Does the target robot first move toward the implicit goal-above point even
though the waypoint is not provided to the policy?
```

## Mixed-Prior Transfer Experiment

Motivation:

```text
If both robots are trained with the same above-goal behavior, transfer is less
surprising. A sharper test is to give one robot direct reaching data and the
other robot above-goal data, then test whether the above-goal prior appears on
the direct-reaching robot.
```

Current mixed dataset:

```text
recordings/phase2_mixed_franka_direct_ur5e_above_phase0.npz
```

Composition:

| Source | Robot | Behavior | Samples |
|---|---|---|---:|
| Phase 1 direct reaching | Franka | direct goal reaching | 160 |
| Phase 2 waypoint-hidden phase0 | UR5e | approach from above | 160 |

Student observation:

```text
obs = [current_ee, goal, goal-current_ee]
```

Important:

```text
No waypoint is given to the policy.
```

Current mixed-prior model:

```text
recordings/phase2_mixed_flow_franka_direct_ur5e_above_phase0.pkl
```

Main test:

```text
Run the mixed model on Franka.
If Franka shows an above-goal tendency despite only having direct Franka data,
then the above-goal behavior likely transferred from UR5e through the shared
task-space Flow model.
```

## Decision

Phase 2 should not begin with more tuning of simple reaching.

It should begin with:

```text
via-point reaching teacher + dataset harness
```

Then add:

```text
scale normalization
embodiment descriptor
Flow-as-soft-prior MPPI
```
