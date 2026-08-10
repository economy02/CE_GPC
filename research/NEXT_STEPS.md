# NEXT_STEPS.md - Current Execution Plan

Update:

```text
Phase 1 is summarized in research/PHASE1_SUMMARY.md.
The recommended next task is defined in research/PHASE2_TASK_PLAN.md.
```

## Current State

The workspace has been reorganized around the first-pass research direction:

```text
robot-specific MPPI/SPC teacher
-> common task-space trajectory dataset
-> shared Flow Matching policy
-> robot-specific MPPI/SPC executor
```

The previous direct joint-space GPC experiments are kept as pivot evidence. They
showed that robot-specific CNN/MLP policies can reduce rollout cost, but
policy-only or policy-bootstrapped joint-space execution is not reliable enough
near the target.

GPU status has also been fixed:

```text
JAX CUDA13 backend caused CPU fallback.
The environment now uses jax[cuda12]==0.11.0.
Direct terminal runs should report backend=gpu and CudaDevice(id=0).
```

Use this prefix for training/evaluation:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## File Structure To Use

Active research docs:

```text
research/Paper_idea_summary.md
research/ROADMAP.md
research/HARNESS_PLAN.md
research/EXPERIMENT_LOG.md
research/CB_README.md
research/DESIGN.md
```

Active manipulator scripts:

```text
examples/lite6.py
examples/ur5e.py
examples/franka.py
examples/evaluate_teacher_mppi.py
examples/evaluate_spc.py
examples/cross_transfer_lite6_to_franka.py
examples/record_manipulator.py
examples/plot_manipulator_training.py
```

Core manipulator implementation:

```text
gpc/envs/lite6.py
gpc/envs/ur5e.py
gpc/envs/franka.py
gpc/training.py
gpc/testing.py
gpc/sampling.py
gpc/policy.py
gpc/architectures.py
```

## Immediate Priority

Do not start with GNN yet. The next useful step is to produce reliable teacher
data in the common task-space representation.

The next two concrete milestones are:

```text
1. Quantify MPPI teacher quality.
2. Collect task-space trajectory datasets from MPPI teacher rollouts.
```

## Step 1 - Teacher MPPI Evaluation

Purpose:

```text
Numerically fix how good the robot-specific MPPI teacher is on Lite6, UR5e,
and Franka before training the shared task-space Flow policy.
```

Smoke test:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false \
python examples/evaluate_teacher_mppi.py \
  --robot lite6 \
  --episodes 1 \
  --max-steps 40 \
  --num-samples 64 \
  --planning-horizon 8 \
  --success-hold-steps 1 \
  --progress-every 5 \
  --replan-every 10 \
  --csv /tmp/teacher_smoke.csv \
  --json /tmp/teacher_smoke.json
```

First useful run:

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false \
python examples/evaluate_teacher_mppi.py \
  --robot all \
  --episodes 10 \
  --max-steps 150 \
  --num-samples 256 \
  --planning-horizon 15 \
  --success-hold-steps 3 \
  --progress-every 0 \
  --replan-every 5 \
  --csv recordings/teacher_mppi_eval.csv \
  --json recordings/teacher_mppi_summary.json
```

Metrics to inspect:

```text
success_rate
mean_final_distance
mean_min_distance
mean_reached_at
mean_path_length
mean_control_delta_sum
mean_solve_time
```

Decision rule:

```text
If MPPI teacher is unstable, fix teacher/cost before collecting datasets.
If MPPI teacher is stable enough, freeze these settings and collect dataset.
```

## Step 2 - Task-Space Dataset Collector

Implement:

```text
examples/collect_task_space_dataset.py
```

Dataset target representation:

```text
Y_k = p_EE,t+k - p_EE,t
```

Minimum schema:

```text
obs: [N, obs_dim]
y: [N, H, 3]
ee_pos: [N, H, 3]
goal: [N, 3]
robot_id: [N]
cost: [N]
success: [N]
```

Recommended first collector behavior:

```text
- Use MPPI teacher.
- At each replan step, take the best rollout.
- Convert the best rollout states into future EE positions.
- Save current-relative future EE trajectory as y.
- Save per-sample robot id, goal, cost, and success flag.
```

Start with small dataset:

```text
robots: lite6, franka
episodes per robot: 20
planning horizon: 15
num samples: 256
replan every: 5
```

Then add UR5e if teacher evaluation is acceptable.

## Step 3 - Dataset Sanity Plot

Implement:

```text
examples/plot_task_space_dataset.py
```

Plots:

```text
1. EE trajectory overlays per robot
2. target error over horizon
3. final Y endpoint distribution
4. cost distribution
5. success/failure split
```

Completion condition:

```text
The future EE references should visibly move toward the target for all included
robots.
```

## Step 4 - Shared Task-Space Flow Policy

Only after dataset sanity passes:

```text
train_task_space_flow.py
```

First training sequence:

```text
1. Lite6-only overfit
2. Franka-only overfit
3. Lite6 + Franka mixed training
4. Add UR5e
5. Leave-one-robot-out validation
```

Important: this policy outputs task-space reference trajectories, not joint
actions.

```text
policy output: [H, 3]
runtime target: p_ref,k = p_EE,t + Y_k
```

## Step 5 - Execution Baselines

Compare these in order:

```text
1. pure MPPI teacher
2. direct joint-space GPC baseline from previous experiments
3. task-space Flow + damped IK decoder
4. task-space Flow + robot-specific MPPI/SPC tracking
```

The expected final main method is:

```text
shared task-space Flow reference
-> robot-specific MPPI/SPC reference tracking
```

## What Not To Do Next

Avoid jumping directly into:

```text
GNN universal joint-action policy
DOB
residual RL
sim-to-real
obstacle/contact tasks
```

These are valid later extensions, but the current bottleneck is getting a clean
common task-space dataset and a shared Flow policy.
