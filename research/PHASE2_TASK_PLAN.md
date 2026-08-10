# PHASE2_TASK_PLAN.md

## Decision

Phase 2 should move from simple point reaching to:

```text
via-point reaching / path-preference reaching
```

The task:

```text
current end-effector -> visible intermediate waypoint -> final target
```

Recommended first version:

```text
two-stage lateral/high waypoint reaching
```

Example:

```text
start EE
-> waypoint sampled left/right/up/down inside reachable workspace
-> final goal sampled at similar distance from the robot
```

## Why This Task

Simple point reaching is too favorable to MPPI-only:

```text
If the only objective is final distance, Goal+MPPI can solve it directly.
The learned Flow prior has little room to show an advantage.
```

Via-point reaching makes the path matter:

```text
Flow can learn the task-space motion pattern.
MPPI can execute and stabilize that reference for each robot.
```

This matches the current Phase 1 conclusion:

```text
Shared policy = task-space motion prior
Robot-specific controller = embodiment-specific executor
```

## Task Definition

State:

```text
current_ee: [3]
waypoint: [3]
goal: [3]
phase: scalar
```

Observation candidate:

```text
obs = [
  current_ee,
  waypoint,
  goal,
  waypoint - current_ee,
  goal - current_ee,
  phase
]
```

Target output remains task-space future motion:

```text
y = future_ee - current_ee
```

Phase:

```text
phase = 0 before waypoint is reached
phase = 1 after waypoint is reached
```

Success:

```text
episode is successful only if:
1. EE reaches waypoint radius first
2. then EE reaches final goal radius
```

Suggested practical radius:

```text
Franka / UR5e: 0.04 m
Lite6: 0.05 m
```

## Target Sampling

Avoid sampling only farther from the robot. The target should move laterally and
vertically inside the reachable workspace.

Recommended first sampling:

```text
axis: yz
radius_min: 0.08
radius_max: 0.14
```

Waypoint sampling:

```text
waypoint = midpoint(current_ee, goal) + lateral/height offset
```

Offset examples:

```text
y offset: random sign, 0.08-0.14 m
z offset: random sign or upward bias, 0.04-0.10 m
```

The waypoint should be visually separated from the final goal so the movement
is obvious in screen recordings.

## Baselines

Use three methods:

| Method | Meaning |
|---|---|
| Goal+MPPI | final target only, no waypoint prior |
| Waypoint+MPPI teacher | oracle controller with waypoint in task definition |
| Flow+MPPI | Flow predicts task-space reference, MPPI tracks it |

Important:

```text
Do not compare Flow+MPPI only against a waypoint-aware MPPI oracle.
Also compare against Goal+MPPI with final target only.
```

That comparison shows whether the learned path prior adds value beyond direct
terminal reaching.

## Implementation Plan

### Step 1 - Waypoint Teacher Harness

Create:

```text
examples/evaluate_waypoint_mppi.py
```

Behavior:

```text
1. sample initial goal and waypoint
2. set active target = waypoint
3. when waypoint is reached, switch active target = final goal
4. log waypoint success, final success, final distance, reached step
```

Start with Franka only, then UR5e, then Lite6.

### Step 2 - Waypoint Dataset Collector

Create:

```text
examples/collect_waypoint_task_space_dataset.py
```

Dataset fields:

```text
obs
y
current_ee
waypoint
goal
phase
robot_id
teacher_cost
success
```

### Step 3 - Waypoint Flow Training

Create or extend:

```text
examples/train_task_space_flow.py
```

Add option:

```text
--dataset-type waypoint
```

First training order:

```text
1. Franka-only overfit
2. Franka + UR5e
3. All robots with Lite6 practical radius
4. Leave-one-robot-out test
```

### Step 4 - Viewer

Create:

```text
examples/view_waypoint_flow_mppi.py
```

Viewer markers:

```text
blue  = current EE
yellow = waypoint
red   = final goal
green = Flow reference trajectory
```

Recording scenes:

```text
1. Goal+MPPI goes mostly straight to final target.
2. Waypoint teacher bends through the waypoint.
3. Flow+MPPI follows a similar path using the learned prior.
```

## Expected Result

The ideal Phase 2 result is not that Flow beats MPPI on raw reaching.

The claim should be:

```text
When the task requires a path preference, a shared task-space Flow prior can
encode the desired cross-embodiment motion pattern, while robot-specific MPPI
handles execution.
```

Expected qualitative result:

```text
Goal+MPPI: shortest/direct path, may miss required path structure
Waypoint teacher: clean waypoint-following path
Flow+MPPI: similar waypoint-following tendency across embodiments
```

## Why Not Obstacle Yet

Obstacle reaching is useful later, but it adds extra issues:

```text
collision geometry
contact/collision cost tuning
failure ambiguity
more viewer/debug burden
```

Via-point reaching is cleaner for the current time constraint:

```text
no contact
visually clear
simple cost
easy dataset
directly tests whether Flow learned a path prior
```

## Phase 2 Completion Criteria

Minimum:

```text
Franka + UR5e waypoint teacher success >= 80%
Flow generated trajectories visibly bend toward waypoint
Flow+MPPI reaches final goal after passing near waypoint in viewer
```

Strong:

```text
Leave-one-out Flow+MPPI shows waypoint-following behavior on an unseen robot.
```

## Current Execution Proposal

The concrete Phase 2 implementation proposal is maintained here:

```text
research/PHASE2_EXECUTION_PROPOSAL.md
```

Recommended first step:

```text
implement examples/evaluate_waypoint_mppi.py for Franka first
```

Current status:

```text
examples/evaluate_waypoint_mppi.py implemented.
Next: run Franka waypoint teacher evaluation in the local gpc terminal.
```
