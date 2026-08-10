# Archive

This directory keeps files that are not part of the current first-pass research
implementation, but are useful as reference material or pivot evidence.

Current first-pass direction:

```text
Shared Task-Space Flow Matching + Robot-Specific MPPI/SPC
```

## Contents

- `upstream_gpc/`
  - Original GPC README, non-manipulator examples, and original images.
  - Kept as upstream reference material, not as the active research workspace.

- `reference_outputs/joint_space_gpc/`
  - Previous manipulator joint-space CNN/GPC metrics and summaries.
  - Kept as evidence for the pivot away from direct joint-space policy execution.

- `reference_outputs/double_cart_pole/`
  - Earlier original-GPC training plots and metrics.
  - Kept as reference for baseline training behavior, not for the manipulator
    cross-embodiment experiments.

## Kept In Place

Original non-manipulator examples and environments remain in `examples/` and
`gpc/envs/` because `gpc.envs.__init__` imports them directly and they are useful
for checking upstream GPC behavior.
