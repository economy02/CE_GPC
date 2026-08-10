# Experiment Log - Manipulator SPC/GPC Stabilization

This document records the debugging path for the manipulator reaching setup.
It focuses on what failed, what was changed, and what the current conclusion is.

## Goal

The project goal is cross-embodiment GPC for manipulators. Before moving to GNN
policies, the immediate requirement was to make the teacher controller stable on
Franka, Lite6, and UR5e reaching tasks.

## Initial Symptoms

Two main SPC problems were observed:

- The end effector orbited or zig-zagged around the target.
- Targets outside a small workspace could make the arm diverge.

After stabilizing pure SPC/MPPI, a separate GPC problem appeared:

- Pure SPC/MPPI reached and stopped at the target.
- Policy-only `test` reached briefly but later became unstable.
- GPC+sampling `sample` could be worse than policy-only because policy samples
  polluted the sampling distribution near the target.

## SPC Cost Stabilization

The first stabilization pass changed the manipulator task costs.

Files:

- `gpc/envs/franka.py`
- `gpc/envs/lite6.py`
- `gpc/envs/ur5e.py`

Changes:

- Added a linear distance term to the position cost.
- Strengthened terminal target cost.
- Strengthened velocity penalty near the target.
- Strengthened control effort penalty near the target.
- Strengthened joint-limit penalties.
- Added Franka arm joint-limit penalties.
- Set reset control to `home_ctrl` so the robot does not start with stale or
  zero controls.

Reason:

Position-only cost let the controller approach the target but did not strongly
prefer stopping there. The near-target velocity/control penalties were added to
discourage orbiting and overshoot.

## Controller Warm Start Fix

Files:

- `gpc/testing.py`
- `gpc/training.py`

Changes:

- Added `_warm_start_controller_params`.
- Interactive sampling now seeds controller mean from the current MuJoCo
  control state.
- Training rollout SPC is initialized around `home_ctrl`.

Reason:

Franka was especially sensitive because some control ranges do not contain zero
and its home posture is far from zero. Starting sampling around zero could
produce a large initial target jump.

## CLI Additions For Manipulator Experiments

Files:

- `examples/franka.py`
- `examples/lite6.py`
- `examples/ur5e.py`

Changes:

- Added `spc` command for policy-free sampling controller tests.
- Added `--planning-horizon`.
- Added `--qpos-noise-scale` and `--qvel-noise-scale`.
- Added `--exploration-noise-level`.
- Added `--max-action-delta` for policy-only testing.

Reason:

The experiments needed to separate pure teacher behavior from learned policy
behavior, and also needed control over initial-state and target difficulty.

## SPC Result

Pure SPC became usable. Lite6 and UR5e reached the target; Franka became less
unstable after the warm-start and cost changes.

However, PredictiveSampling still tended to be less smooth near the target than
desired.

## MLP-GPC Training Observations

Lite6 logs showed that the policy was learning according to the training
metrics. Example latest successful-looking run:

```text
iter 0:  policy_cost 3.94 / spc_cost 3.87 / best_frac 0.183 / loss 0.1377
iter 4:  policy_cost 1.91 / spc_cost 1.92 / best_frac 0.390 / loss 0.0301
iter 8:  policy_cost 1.74 / spc_cost 1.75 / best_frac 0.520 / loss 0.0147
iter 14: policy_cost 1.78 / spc_cost 1.79 / best_frac 0.525 / loss 0.0143
```

Interpretation:

- Open-loop candidate quality improved.
- Loss decreased.
- Policy samples became competitive with SPC samples in the logged rollout
  metric.

But the viewer result was still poor:

- Policy-only `test` could reach and remain near the target briefly, then drift.
- `sample` was often worse than `test`.

Conclusion:

The policy learned useful open-loop action sequences but did not become a stable
closed-loop controller near the goal.

## Near-Goal Failure Diagnosis

The key failure mode appears to be near-goal stabilization:

- Far from the target, the policy can move toward the goal.
- Near the target, small action errors cause overshoot.
- Repeated replanning accumulates the error into zig-zagging or orbiting.
- The logged cost can look good because the target error is small, while the
  viewer still shows poor settling behavior.

This means training can appear successful while closed-loop execution remains
unsatisfactory.

## MPPI Experiment

Pure MPPI was tested because the humanoid example in the repo uses MPPI.

Observation:

- Pure MPPI moved more slowly than PredictiveSampling.
- Pure MPPI was much smoother and more stable near the target.

Decision:

MPPI is a better teacher/controller for the current reaching setup, even if it
increases rollout time.

Files changed:

- `examples/franka.py`
- `examples/lite6.py`
- `examples/ur5e.py`

Changes:

- Added `--controller {mppi,predictive}`.
- Default controller changed to `mppi`.
- Added `--temperature`.
- `train` and `spc` now use the selected controller.

Expected time impact:

- MPPI likely increases rollout time.
- The trade-off is acceptable because stability is currently more important
  than speed.

## Bootstrapped MPPI Attempt

File:

- `gpc/sampling.py`

Change:

- Added `BootstrappedMPPI`, modeled after the existing
  `BootstrappedPredictiveSampling`.
- The idea was to mix MPPI samples with policy-generated samples and then let
  MPPI's cost-weighted update choose the improved distribution.

Important note:

- This class is an experimental extension written in this project.
- The general idea follows GPC, but the repo did not originally include a
  `BootstrappedMPPI` implementation.

Result:

- Bootstrapped MPPI did not converge well.
- Pure MPPI remained stable.
- Adding policy samples still degraded convergence.

Conclusion:

The current learned policy is not reliable enough to be injected into the
sampling controller. It should not yet be used as a bootstrap source.

## Current Conclusion

The main problem is no longer the physics task or pure teacher controller.

Current diagnosis:

```text
Pure MPPI: stable
Pure PredictiveSampling: usable but less smooth
Policy-only test: unstable near the target
GPC+sampling with policy samples: worse than pure teacher
```

Therefore:

- Use MPPI as the stable teacher for now.
- Do not rely on policy bootstrapping yet.
- Treat the current MLP policy as insufficient for near-goal closed-loop
  stabilization.

## Recommended Next Direction

Before moving to cross-embodiment GNN:

1. Keep MPPI as the teacher.
2. Improve the observation for policy learning:
   - Add end-effector velocity.
   - Add target distance norm.
   - Optionally add a near-target indicator.
3. Consider adding action smoothing or delta-action prediction.
4. Train again on MPPI-generated data.
5. Re-test policy-only and bootstrapped behavior only after near-goal stability
   improves.

## Known Cleanup Notes

Untracked or cleanup candidates seen during this work:

- `DESIGN.md`
- `ROADMAP.md`
- `DESIGN.md:Zone.Identifier`
- `ROADMAP.md:Zone.Identifier`
- `examples/evaluate_spc.py`
- Python caches and local egg-info/cache directories

Do not delete model assets casually; MuJoCo XML files can reference mesh assets.


python examples/lite6.py sample \
  --controller mppi \
  --target 0.34 0.12 0.46 \
  --planning-horizon 15 \
  --num-samples 1024 \
  --num-policy-samples 2 \
  --noise-level 0.08 \
  --temperature 0.08 \
  --warm-start-level 0.95 \
  --save-file /tmp/lite6_policy.pkl