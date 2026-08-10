# Manipulator Cross-Embodiment GPC Workspace

This workspace is focused on the current manipulator cross-embodiment research
direction:

```text
robot-specific MPPI/SPC teacher
-> common task-space trajectory dataset
-> shared Flow Matching policy
-> robot-specific MPPI/SPC executor
```

The primary shared trajectory representation is:

```text
Y_k = p_EE,t+k - p_EE,t
```

where `p_EE` is computed from the MuJoCo/MJX model loaded from MJCF.

## Active Files

Research notes:

```text
research/Paper_idea_summary.md
research/ROADMAP.md
research/HARNESS_PLAN.md
research/EXPERIMENT_LOG.md
research/CB_README.md
research/DESIGN.md
```

Manipulator examples and harnesses:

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

Core implementation:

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

Robot models:

```text
gpc/models/ufactory_lite6/
gpc/models/universal_robots_ur5e/
gpc/models/franka_emika_panda/
```

## Archived Reference Material

Original GPC examples, images, and old experiment outputs were moved to:

```text
archive/upstream_gpc/
archive/reference_outputs/
```

These files are kept for reference, but they are not part of the current
first-pass manipulator cross-embodiment workflow.

## First Harness

Teacher MPPI evaluation:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
MUJOCO_GL=egl \
MPLCONFIGDIR=/tmp/mpl \
python examples/evaluate_teacher_mppi.py \
  --robot lite6 \
  --episodes 1 \
  --max-steps 40 \
  --num-samples 64 \
  --planning-horizon 8 \
  --success-hold-steps 1 \
  --progress-every 5 \
  --replan-every 10
```

