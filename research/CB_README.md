# CB README - Cross-Embodiment Baseline Idea

## Purpose

This note records a lightweight cross-embodiment baseline for the manipulator
experiments. The goal is to test whether a policy trained on one robot can be
used on another robot through a common task-space action representation.

The current per-robot CNN-GPC policies output robot-specific joint actions, so
their action sequences cannot be transferred directly across robots. For
example, a Lite6 action has six joint commands, while Franka has seven arm
joints plus gripper control. The joint indices, axes, limits, link lengths, and
dynamics are not equivalent.

## Core Idea

Use a source robot policy to infer a common end-effector displacement, then use
known target-robot kinematics to decode that displacement into target-robot
joint controls.

```text
source policy
  -> source joint action
  -> source FK-derived end-effector delta
  -> common task-space action
  -> target robot IK decoder
  -> target joint action
```

In this baseline:

```text
common action space = end-effector displacement, delta x in R3
target decoder = damped least-squares Jacobian IK
```

This is not a full shared GNN policy yet. It is a simple cross-embodiment
bridge that uses known kinematics to make policy behavior transferable.

## Compared Methods

### 1. Naive Direct Transfer

Directly place the Lite6 policy output into Franka's first six arm joints.

```text
Lite6 policy -> Lite6 joint control u6 -> Franka first 6 joints
```

This is expected to be weak because joint-space commands do not have shared
physical meaning across embodiments.

### 2. Structured Task-Space Transfer

Convert the Lite6 policy action into the end-effector motion it implies, then
ask Franka to realize the same end-effector motion through its own kinematics.

```text
Lite6 policy -> Lite6 joint control u6
Lite6 FK: current EE -> desired EE
delta x = desired EE - current EE
Franka DLS IK: delta x -> delta q
Franka control = current q + delta q
```

The damped least-squares decoder is:

```text
dq = J^T (J J^T + lambda^2 I)^-1 delta x
```

where `J` is the target robot end-effector translational Jacobian.

## Why This Is Useful

This experiment separates two questions:

1. Does direct joint-action transfer fail across embodiments?
2. Does a task-space bridge make the source policy behavior more reusable?

If structured transfer works better than direct transfer, it supports the claim
that cross-embodiment policies should share a task-space or latent action
representation rather than raw joint commands.

## Current Experiment Script

The implemented prototype is:

```text
examples/cross_transfer_lite6_to_franka.py
```

It transfers a Lite6 policy to Franka in two modes:

```text
--mode direct
--mode structured
```

## Commands

Naive direct transfer:

```bash
python examples/cross_transfer_lite6_to_franka.py \
  --mode direct \
  --save-file /tmp/lite6_fixed_reach_cnn_gpc.pkl \
  --target-offset 0.12 0.10 0.04
```

Structured task-space transfer:

```bash
python examples/cross_transfer_lite6_to_franka.py \
  --mode structured \
  --save-file /tmp/lite6_fixed_reach_cnn_gpc.pkl \
  --target-offset 0.12 0.10 0.04 \
  --damping 0.08 \
  --max-dq 0.025 \
  --delta-scale 1.0
```

## What To Look For

For direct transfer:

```text
- Does Franka move in an incoherent or robot-specific wrong direction?
- Does it fail to approach the target?
```

For structured transfer:

```text
- Does Franka move toward the target more consistently?
- Is the trajectory more reasonable than direct transfer?
- Does the end-effector displacement look like the Lite6 policy intent?
```

## Interpretation

Strong positive result:

```text
Direct transfer fails, but structured task-space transfer moves Franka toward
the target.
```

This supports:

```text
Known kinematics can provide a simple robot-specific decoder from a shared
task-space action to embodiment-specific joint controls.
```

Weak or negative result:

```text
Structured transfer also fails or is unstable.
```

This suggests:

```text
The source policy's implied end-effector deltas are not yet reliable enough, or
the simple one-step IK decoder needs smoothing, clipping, or a target-space MPC
decoder.
```

## Relationship To Larger Cross-Embodiment Plans

This baseline is not a replacement for the planned GNN policy.

The planned GNN approach:

```text
robot graph observation -> shared graph policy -> node-wise joint actions
```

The CB baseline:

```text
source policy -> task-space delta -> target kinematic decoder
```

The CB baseline is useful because it is simpler and can quickly test whether a
shared task-space action representation is a reasonable bridge between robot
embodiments.

## Safe Claim

Use this phrasing:

```text
We compare naive joint-space transfer with a structured task-space transfer
baseline. The structured baseline maps source-policy behavior into an
end-effector displacement and decodes it through target-robot kinematics.
```

Avoid this stronger claim unless a shared GNN or shared policy is implemented:

```text
One universal policy transfers across all robot embodiments.
```
