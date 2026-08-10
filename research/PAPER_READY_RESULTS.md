# Paper-Ready Result Tables and Figures

## Recommended Figure Set

| Figure | File | Main Message |
|---|---|---|
| Fig. 1 | `research/figures/phase1_reaching_transfer.png` | Naive task-space Flow is weaker than robot-specific Goal+MPPI on simple reaching. |
| Fig. 2 | `research/figures/phase2_true_zero_shot_ab.png` | True A/B zero-shot path-prior transfer is asymmetric and scale-sensitive. |
| Fig. 3 | `research/figures/phase2_prior_comparison.png` | Multi-robot above-prior training gives the clearest hidden-waypoint behavior. |

## Table 1. Phase 1 Reaching Transfer

| Target Robot | Method | Success | Mean Final Error |
|---|---|---:|---:|
| Lite6 | Goal+MPPI | 100% | 4.60 cm |
| Lite6 | Zero-shot Flow+MPPI | 40% | 11.17 cm |
| Lite6 | Few-shot20 Flow+MPPI | 50% | 9.51 cm |
| Lite6 | Balanced160 Flow+MPPI | 60% | 7.78 cm |
| Franka | Goal+MPPI | 100% | 2.02 cm |
| Franka | Zero-shot Flow+MPPI | 85% | 6.42 cm |
| Franka | Few-shot20 Flow+MPPI | 75% | 11.90 cm |
| Franka | Balanced160 Flow+MPPI | 90% | 4.62 cm |

Interpretation:

```text
Simple reaching is not a strong demonstration task for Flow-based transfer.
The robot-specific Goal+MPPI baseline remains stronger and more stable.
```

## Table 2. True Zero-Shot Above-Prior Transfer

| ID | Train | Test | Ref Scale | Waypoint Advantage | Positive Rate | Max Z Above Goal | Final Goal Dist |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | UR5e above | Franka | 1.0 | -6.75 cm | 4% | -1.80 cm | 16.17 cm |
| A2 | UR5e above | Franka | 2.5 | -10.07 cm | 4% | -3.23 cm | 26.65 cm |
| A3 | UR5e above | Franka | 5.0 | -19.63 cm | 0% | -5.60 cm | 48.20 cm |
| B1 | Franka above | UR5e | 1.0 | 0.65 cm | 54% | 11.35 cm | 16.74 cm |
| B2 | Franka above | UR5e | 2.5 | -7.37 cm | 2% | 30.02 cm | 44.28 cm |
| B3 | Franka above | UR5e | 5.0 | -12.67 cm | 2% | 61.16 cm | 93.82 cm |

Interpretation:

```text
True zero-shot transfer is weak and asymmetric. Franka-to-UR5e shows a small
positive prior at ref_scale=1.0, while UR5e-to-Franka fails under the current
EE-only representation.
```

## Table 3. Hidden-Waypoint Prior Comparison

| Method | Training Setup | Waypoint Advantage | Positive Rate | Max Z Above Goal | Final Goal Dist |
|---|---|---:|---:|---:|---:|
| Direct baseline | no waypoint | 0.00 cm | - | 2.33 cm | 0.00 cm |
| Mixed prior | Franka direct + UR5e above | 0.25 cm | 48% | 6.04 cm | 15.60 cm |
| Balanced above-prior | Franka above + UR5e above | 1.25 cm | 64% | 12.65 cm | 16.16 cm |

Interpretation:

```text
The hidden waypoint prior is most visible when both robots provide above-prior
data. Mixed-prior transfer is present visually but weak numerically.
```

## Paper-Style Takeaway

```text
An EE-only task-space Flow model can encode an approach-from-above path prior,
but it does not provide robust zero-shot cross-embodiment transfer. The failure
mode is consistent with embodiment-scale mismatch and missing robot-state
conditioning, motivating scale-normalized or robot-conditioned Flow models.
```
