# CROSS_EMBODIMENT_LIMITATIONS_AND_FIXES.md

## Current Problem

The current Phase 1 structure is:

```text
robot-specific MPPI teacher
-> shared task-space Flow policy
-> robot-specific MPPI tracking
```

Flow input/output:

```text
obs = [current_ee, goal, goal - current_ee]
y = future_ee - current_ee
```

Observed behavior:

```text
Flow-only:
  green reference points generally point toward the goal,
  but they are short and often clustered near the start.

Flow+MPPI:
  can sometimes improve or reach close targets,
  but becomes unstable for farther targets or near workspace/singularity regions.

Zero-shot transfer:
  Franka+UR5e -> Lite6 is weak.
  UR5e+Lite6 -> Franka is also weak.

Few-shot calibration:
  improves generated direction metrics,
  but does not fully solve execution stability.
```

## Main Diagnosis

### 1. The Policy Does Not Know The Embodiment

The current observation contains only 3D task-space geometry:

```text
current_ee
goal
goal - current_ee
```

It does not contain:

```text
robot reach scale
workspace boundary
joint configuration
joint limits
distance to singularity
available velocity/action scale
robot morphology
```

Therefore the same 3D target vector can mean very different things:

```text
easy for Franka
near-limit for Lite6
awkward for UR5e
```

This causes weak zero-shot transfer.

### 2. Relative 3D EE Motion Is Not Scale-Normalized

The model learns:

```text
y = future_ee - current_ee
```

in metric units. Larger robots and smaller robots can produce different
natural movement magnitudes. If the dataset is imbalanced, the model can learn
the dominant robot's motion scale.

Observed symptom:

```text
Flow output direction is reasonable,
but reference magnitude is too small or not feasible for the target robot.
```

### 3. Dataset Imbalance Can Bias The Shared Policy

Current all-robot dataset has different sample counts and different trajectory
quality per robot.

Example:

```text
Franka: cleaner long movement
UR5e: medium movement
Lite6: shorter, tolerance-sensitive movement
```

If one robot contributes more data or cleaner gradients, the shared policy can
prefer that robot's style.

### 4. Flow Is Used Too Directly As A Tracking Target

Current Flow+MPPI execution approximately does:

```text
Flow predicts future EE reference
MPPI tracks one reference point from that trajectory
```

Problem:

```text
If the Flow reference is too short, too far, or infeasible,
MPPI is pulled toward a poor intermediate target.
```

Near workspace boundaries or singularities, this can create drift or
divergence.

### 5. Simple Point Reaching Is Too Favorable To MPPI-Only

For the current task:

```text
goal = one final 3D point
cost = distance to final point
```

MPPI-only already has the right objective. A learned Flow prior does not add
much unless the task requires a path preference.

## Key Interpretation

Current results should be described as:

```text
The shared task-space Flow policy learns directional motion priors, but direct
reference tracking is not sufficient for robust cross-embodiment execution.
```

More direct:

```text
3D relative task-space motion alone is not enough for strong zero-shot transfer.
Embodiment feasibility must be included either in the policy input,
normalization, or MPPI cost.
```

## Fix Ideas

## Fix 1 - Robot Scale Normalization

Normalize task-space trajectory magnitude by each robot's reachable scale.

Training:

```text
y_norm = (future_ee - current_ee) / reach_scale(robot)
```

Inference:

```text
y = y_norm * reach_scale(target_robot)
```

Possible scale values:

```text
mean reachable target radius
max EE displacement from home
arm link-length sum
workspace radius measured from random samples
```

Expected benefit:

```text
reduces big-robot/small-robot magnitude mismatch
```

Limit:

```text
scale alone does not encode joint limits or singularity.
```

## Fix 2 - Balanced Robot Sampling

Use equal sample counts per robot during training.

Example:

```text
Franka 160
UR5e 160
Lite6 160
```

or use weighted loss:

```text
loss = mean_robot( mean_samples_for_robot(loss_i) )
```

Expected benefit:

```text
prevents the dominant robot from controlling the shared policy.
```

Limit:

```text
does not solve embodiment awareness by itself.
```

## Fix 3 - Add A Simple Embodiment Descriptor

Extend observation:

```text
obs = [
  current_ee,
  goal,
  goal - current_ee,
  robot_descriptor
]
```

Simple descriptor candidates:

```text
robot_id one-hot
reach_scale
home_ee position
dof
action_scale
distance_to_workspace_center
normalized target radius
```

First recommended descriptor:

```text
[robot_id_onehot, reach_scale, normalized_goal_distance]
```

Expected benefit:

```text
the same 3D target can produce different references for different robots.
```

Limit:

```text
robot_id helps seen robots, but not true unseen robot generalization.
reach_scale is more meaningful for new robots.
```

## Fix 4 - Use Flow As A Soft Prior Inside MPPI

Instead of treating Flow output as the MPPI target, keep the true goal as the
main target and add Flow as an auxiliary prior.

Current:

```text
MPPI target = Flow reference point
```

Proposed:

```text
MPPI cost =
  goal_distance_cost
  + control_smoothness_cost
  + lambda_flow * trajectory_prior_cost
```

where:

```text
trajectory_prior_cost =
  sum_k || EE_candidate[k] - Flow_reference[k] ||^2
```

Important:

```text
lambda_flow should be small.
The true final goal should always remain the dominant objective.
```

Expected benefit:

```text
Flow guides the style/path, but MPPI can ignore it when it is infeasible.
```

This is likely the most important structural fix.

## Fix 5 - Clamp Flow References To Feasible Progress

Before passing a Flow reference to MPPI, project it into a safe region.

Rules:

```text
do not allow reference to move away from the goal
do not allow reference past the final goal
limit max reference step length
limit min useful progress
clip target into robot workspace bounds
```

Example:

```text
ref_delta = Flow output endpoint
goal_delta = goal - current_ee
ref_delta = project ref_delta onto goal direction if cosine is too low
ref_delta = clamp norm(ref_delta), min_step, max_step
ref_pos = current_ee + ref_delta
```

Expected benefit:

```text
prevents short/noisy Flow outputs from creating useless or dangerous targets.
```

Limit:

```text
too much clamping turns Flow into ordinary goal-direction reaching.
```

## Fix 6 - Move To A Path-Preference Task

Instead of simple point reaching, use:

```text
via-point reaching
```

Task:

```text
current EE -> waypoint -> final goal
```

Why:

```text
MPPI-only is already strong for simple final-point reaching.
Flow becomes meaningful when it learns a reusable path prior.
```

Expected comparison:

```text
Goal+MPPI:
  reaches final target directly

Waypoint teacher:
  reaches through waypoint

Flow+MPPI:
  follows learned waypoint/path tendency while MPPI handles embodiment execution
```

This is the best next task-level fix.

## Recommended Order

### Short-Term

1. Balanced dataset training.
2. Scale-normalized task-space output.
3. Simple embodiment descriptor.

These directly address the current zero-shot/few-shot weakness.

### Structural

4. Flow-as-soft-prior MPPI.

This addresses the current execution instability.

### Research Task

5. Via-point reaching.

This makes the role of Flow more visible than simple reaching.

## Best Next Experiment

Recommended next implementation:

```text
Balanced + scale-normalized task-space Flow
```

Then evaluate:

```text
Franka+UR5e -> Lite6 zero-shot
Franka+UR5e + Lite6 few-shot -> Lite6
UR5e+Lite6 -> Franka zero-shot
UR5e+Lite6 + Franka few-shot -> Franka
```

If Flow-only references become longer and better aligned, then proceed to:

```text
Flow-as-soft-prior MPPI
```

If Flow-only still looks weak, then the issue is mostly representation/training,
not controller tracking.

