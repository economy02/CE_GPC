# Phase 2 Result Comparison

## Experiment Goal

Phase 2 tests whether a task-space Flow policy can transfer a path prior across
robot embodiments.

The prior is:

```text
Move toward a point above the final goal before settling to the goal.
```

The key hidden-waypoint setting is:

```text
Teacher uses waypoint = goal + [0, 0, 0.08]
Student policy input does not include waypoint
Student input = [current_ee, goal, goal-current_ee]
```

So if the student produces an upward trajectory without seeing the waypoint,
that is evidence that it learned an implicit approach-from-above prior.

## Teacher Data Quality

| Robot | Episodes | Waypoint Success | Goal Success | Final Goal Error | Samples | Phase0 Samples | Phase1 Samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| Franka | 20 | 100% | 100% | 3.49 cm | 378 | 188 | 190 |
| UR5e | 20 | 100% | 70% | 4.05 cm | 947 | 533 | 414 |

Interpretation:

```text
Franka teacher data is clean.
UR5e reliably reaches the above-goal waypoint, but final settling is weaker.
For Phase 2 prior transfer, phase0 is the most important part.
```

## Flow Training Quality

| Model | Train Data | Train Size | Val Size | Final Loss | Target Improve | Model Improve | Model Direction Cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| Balanced above-prior | Franka above + UR5e above | 319 | 57 | 0.0981 | 1.21 cm | 1.09 cm | 0.482 |
| Mixed prior | Franka direct + UR5e above | 272 | 48 | 0.1004 | 2.43 cm | 2.35 cm | 0.706 |

Interpretation:

```text
The mixed-prior model predicts goal-directed motion more cleanly.
The balanced above-prior model has stronger vertical/path-prior behavior but
less direct alignment toward the final goal.
```

## Phase 1 Zero-Shot Baseline

This is the reaching-task zero-shot result before Phase 2 path-prior training.

| Target Robot | Training Robots | Method | Success | Reached-at Rate | Mean Final Error | Mean Solve Time |
|---|---|---|---:|---:|---:|---:|
| Lite6 | Franka + UR5e | zero-shot Flow+MPPI | 40% | 0% | 11.17 cm | 6.01 cm |
| Franka | UR5e + Lite6 | zero-shot Flow+MPPI | 85% | 0% | 6.42 cm | 3.96 cm |

Related comparison:

| Target Robot | Method | Success | Mean Final Error |
|---|---|---:|---:|
| Lite6 | Goal+MPPI baseline | 100% | 4.60 cm |
| Lite6 | zero-shot Flow+MPPI | 40% | 11.17 cm |
| Lite6 | few-shot20 Flow+MPPI | 50% | 9.51 cm |
| Lite6 | balanced160 Flow+MPPI | 60% | 7.78 cm |
| Franka | Goal+MPPI baseline | 100% | 2.02 cm |
| Franka | zero-shot Flow+MPPI | 85% | 6.42 cm |
| Franka | few-shot20 Flow+MPPI | 75% | 11.90 cm |
| Franka | balanced160 Flow+MPPI | 90% | 4.62 cm |

Interpretation:

```text
Simple reaching zero-shot transfer was partial, not strong.
Franka transferred better than Lite6, but both were below robot-specific
Goal+MPPI.
This motivated Phase 2: evaluate transfer as a path-prior problem instead of
only final-point reaching.
```

## Hidden Waypoint Prior Metric

Evaluation:

```text
Robot tested: Franka
Samples: 50
Goal sampling: yz, radius 0.08-0.12 m
Implicit waypoint: goal + 0.08 m in z
Flow ref scale: 5.0
```

Metric definitions:

| Metric | Meaning |
|---|---|
| Flow min waypoint distance | closest distance between Flow path and implicit waypoint |
| Straight-line min waypoint distance | closest distance from direct current->goal line to implicit waypoint |
| Waypoint advantage | straight-line distance - Flow distance |
| Positive advantage rate | percent of trials where Flow is closer to waypoint than straight-line |
| Flow max z above goal | how high Flow path rises above final goal |

## True Zero-Shot A/B Prior Transfer

These experiments train on one robot only and test on the other robot only.
No target-robot samples are included in training.

| ID | Train | Test | Ref Scale | Waypoint Advantage | Positive Rate | Flow Max Z Above Goal | Flow Final Goal Dist |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | UR5e above-prior | Franka zero-shot | 1.0 | -6.75 cm | 4% | -1.80 cm | 16.17 cm |
| A2 | UR5e above-prior | Franka zero-shot | 2.5 | -10.07 cm | 4% | -3.23 cm | 26.65 cm |
| A3 | UR5e above-prior | Franka zero-shot | 5.0 | -19.63 cm | 0% | -5.60 cm | 48.20 cm |
| B1 | Franka above-prior | UR5e zero-shot | 1.0 | 0.65 cm | 54% | 11.35 cm | 16.74 cm |
| B2 | Franka above-prior | UR5e zero-shot | 2.5 | -7.37 cm | 2% | 30.02 cm | 44.28 cm |
| B3 | Franka above-prior | UR5e zero-shot | 5.0 | -12.67 cm | 2% | 61.16 cm | 93.82 cm |

Interpretation:

```text
A: UR5e -> Franka zero-shot does not transfer under the current representation.
The predicted references move away from the implicit waypoint and even below
the goal on average.

B: Franka -> UR5e shows a weak zero-shot prior only at ref_scale=1.0.
The model rises above the goal and is slightly closer to the implicit waypoint
than a straight line in 54% of samples.

Larger ref_scale values amplify embodiment-scale mismatch and destabilize the
reference. This strongly suggests that scale normalization or a robot descriptor
is needed before claiming robust zero-shot transfer.
```

Best A/B conclusion:

```text
True one-robot-to-one-robot zero-shot transfer is asymmetric and weak.
The current task-space Flow representation can show a prior trend, but it is
not robust to embodiment scale differences.
```

Result:

| Method | Training Setup | Flow Min WP Dist | Straight Min WP Dist | Waypoint Advantage | Positive Rate | Flow Max Z Above Goal | Flow Final Goal Dist |
|---|---|---:|---:|---:|---:|---:|---:|
| Direct baseline | no waypoint, straight line | 6.81 cm | 6.81 cm | 0.00 cm | - | 2.33 cm | 0.00 cm |
| Mixed prior | Franka direct + UR5e above | 6.56 cm | 6.81 cm | 0.25 cm | 48% | 6.04 cm | 15.60 cm |
| Balanced above-prior | Franka above + UR5e above | 5.56 cm | 6.81 cm | 1.25 cm | 64% | 12.65 cm | 16.16 cm |

## Core Interpretation

The balanced above-prior model clearly shows the learned above-goal tendency:

```text
It passes 1.25 cm closer to the implicit waypoint than a direct straight line,
and 64% of sampled trials bend closer to the hidden waypoint.
```

The mixed-prior model is weaker:

```text
It rises above the goal more than direct reaching, but its waypoint advantage is
only 0.25 cm and positive in 48% of trials.
```

So the current result is:

```text
Cross-embodiment path-prior transfer appears possible, but the mixed-prior
transfer signal is still weak.
```

## What This Means For Phase 2

Best claim:

```text
Task-space Flow can encode a robot-agnostic path prior, and the prior can be
observed on another robot when combined with robot-specific MPPI execution.
```

Careful limitation:

```text
The learned Flow prior is not yet a complete controller. It should be used as
an approach reference, then Goal+MPPI should handle final stabilization.
```

Recommended Phase 2 final demonstration:

| Demo | Purpose |
|---|---|
| Direct Goal+MPPI | shows no-waypoint baseline |
| Hidden Flow-only | shows generated above-goal reference |
| Hidden Flow then Goal+MPPI | shows robot executing the learned prior then stabilizing |

Recommended final numeric table:

```text
Teacher success + hidden waypoint prior metrics.
```

That is enough to close Phase 2 if the videos visually match the numbers.
