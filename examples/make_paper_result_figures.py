from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "research" / "figures"
OUT_MD = ROOT / "research" / "PAPER_READY_RESULTS.md"
OUT_TEX = ROOT / "research" / "paper_result_tables.tex"


def cm(value: float) -> float:
    return 100.0 * value


def load_json(path: str) -> dict:
    with (ROOT / path).open() as f:
        return json.load(f)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_phase1_reaching() -> None:
    labels = ["Lite6", "Franka"]
    methods = ["Goal+MPPI", "Zero-shot", "Few-shot20", "Balanced"]
    success = np.array(
        [
            [100, 40, 50, 60],
            [100, 85, 75, 90],
        ],
        dtype=float,
    )
    error = np.array(
        [
            [4.60, 11.17, 9.51, 7.78],
            [2.02, 6.42, 11.90, 4.62],
        ],
        dtype=float,
    )

    colors = ["#2f6f9f", "#c44e52", "#dd8a2b", "#55a868"]
    x = np.arange(len(labels))
    width = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))

    for i, method in enumerate(methods):
        axes[0].bar(x + (i - 1.5) * width, success[:, i], width, label=method, color=colors[i])
        axes[1].bar(x + (i - 1.5) * width, error[:, i], width, label=method, color=colors[i])

    axes[0].set_title("(a) Reaching success")
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 110)
    style_axes(axes[0])

    axes[1].set_title("(b) Final error")
    axes[1].set_ylabel("Mean final error (cm)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 13)
    style_axes(axes[1])

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False)
    fig.subplots_adjust(top=0.78)
    save(fig, "phase1_reaching_transfer")


def figure_phase2_zero_shot_ab() -> None:
    entries = [
        ("A\nUR5e->Franka", "scale 1.0", "recordings/phase2_ab_zero_ur5e_to_franka_scale1_summary.json"),
        ("A\nUR5e->Franka", "scale 2.5", "recordings/phase2_ab_zero_ur5e_to_franka_scale25_summary.json"),
        ("A\nUR5e->Franka", "scale 5.0", "recordings/phase2_ab_zero_ur5e_to_franka_summary.json"),
        ("B\nFranka->UR5e", "scale 1.0", "recordings/phase2_ab_zero_franka_to_ur5e_scale1_summary.json"),
        ("B\nFranka->UR5e", "scale 2.5", "recordings/phase2_ab_zero_franka_to_ur5e_scale25_summary.json"),
        ("B\nFranka->UR5e", "scale 5.0", "recordings/phase2_ab_zero_franka_to_ur5e_summary.json"),
    ]
    adv = [cm(load_json(path)["mean_waypoint_advantage"]) for _, _, path in entries]
    pos = [100 * load_json(path)["positive_waypoint_advantage_rate"] for _, _, path in entries]
    zmax = [cm(load_json(path)["mean_flow_max_z_above_goal"]) for _, _, path in entries]
    xlabels = [f"{a}\n{s}" for a, s, _ in entries]
    colors = ["#c44e52", "#c44e52", "#c44e52", "#55a868", "#55a868", "#55a868"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    x = np.arange(len(entries))

    axes[0].bar(x, adv, color=colors)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_title("(a) Hidden-waypoint advantage")
    axes[0].set_ylabel("Advantage over straight line (cm)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=8)
    style_axes(axes[0])

    axes[1].bar(x, pos, color=colors)
    axes[1].axhline(50, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    axes[1].set_title("(b) Positive advantage rate")
    axes[1].set_ylabel("Trials closer to hidden waypoint (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=8)
    style_axes(axes[1])

    axes[2].bar(x, zmax, color=colors)
    axes[2].axhline(0, color="black", linewidth=0.9)
    axes[2].set_title("(c) Vertical prior magnitude")
    axes[2].set_ylabel("Max z above goal (cm)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(xlabels, fontsize=8)
    style_axes(axes[2])

    save(fig, "phase2_true_zero_shot_ab")


def figure_phase2_prior_comparison() -> None:
    data = [
        ("Direct\nbaseline", 0.00, 0.0, 2.33),
        ("Mixed\nprior", 0.25, 48.0, 6.04),
        ("Balanced\nabove-prior", 1.25, 64.0, 12.65),
    ]
    labels = [row[0] for row in data]
    adv = [row[1] for row in data]
    pos = [row[2] for row in data]
    zmax = [row[3] for row in data]
    colors = ["#777777", "#dd8a2b", "#55a868"]
    x = np.arange(len(data))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    metrics = [
        (adv, "Waypoint advantage (cm)", "Higher is better"),
        (pos, "Positive advantage rate (%)", "Higher is better"),
        (zmax, "Max z above goal (cm)", "Path-prior magnitude"),
    ]
    for ax, (values, ylabel, title) in zip(axes, metrics):
        ax.bar(x, values, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        if "advantage" in ylabel.lower():
            ax.axhline(0, color="black", linewidth=0.9)
        style_axes(ax)

    save(fig, "phase2_prior_comparison")


def write_tables() -> None:
    md = """# Paper-Ready Result Tables and Figures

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
"""
    OUT_MD.write_text(md)

    tex = r"""\begin{table}[t]
\centering
\caption{Phase 1 reaching transfer. Goal+MPPI remains the strongest baseline on simple reaching.}
\label{tab:phase1_reaching}
\begin{tabular}{llcc}
\toprule
Target & Method & Success (\%) & Final Error (cm) \\
\midrule
Lite6 & Goal+MPPI & 100 & 4.60 \\
Lite6 & Zero-shot Flow+MPPI & 40 & 11.17 \\
Lite6 & Few-shot20 Flow+MPPI & 50 & 9.51 \\
Lite6 & Balanced160 Flow+MPPI & 60 & 7.78 \\
Franka & Goal+MPPI & 100 & 2.02 \\
Franka & Zero-shot Flow+MPPI & 85 & 6.42 \\
Franka & Few-shot20 Flow+MPPI & 75 & 11.90 \\
Franka & Balanced160 Flow+MPPI & 90 & 4.62 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{True zero-shot above-prior transfer. Positive waypoint advantage means the Flow reference passes closer to the hidden above-goal waypoint than a straight line.}
\label{tab:phase2_ab_zero_shot}
\begin{tabular}{lllcccc}
\toprule
ID & Train & Test & Scale & WP Adv. (cm) & Positive (\%) & Max z (cm) \\
\midrule
A1 & UR5e above & Franka & 1.0 & -6.75 & 4 & -1.80 \\
A2 & UR5e above & Franka & 2.5 & -10.07 & 4 & -3.23 \\
A3 & UR5e above & Franka & 5.0 & -19.63 & 0 & -5.60 \\
B1 & Franka above & UR5e & 1.0 & 0.65 & 54 & 11.35 \\
B2 & Franka above & UR5e & 2.5 & -7.37 & 2 & 30.02 \\
B3 & Franka above & UR5e & 5.0 & -12.67 & 2 & 61.16 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Hidden-waypoint prior comparison on Franka. Balanced above-prior training gives the clearest implicit path prior.}
\label{tab:phase2_prior_comparison}
\begin{tabular}{lcccc}
\toprule
Method & WP Adv. (cm) & Positive (\%) & Max z (cm) & Final Dist. (cm) \\
\midrule
Direct baseline & 0.00 & -- & 2.33 & 0.00 \\
Mixed prior & 0.25 & 48 & 6.04 & 15.60 \\
Balanced above-prior & 1.25 & 64 & 12.65 & 16.16 \\
\bottomrule
\end{tabular}
\end{table}
"""
    OUT_TEX.write_text(tex)


def main() -> None:
    figure_phase1_reaching()
    figure_phase2_zero_shot_ab()
    figure_phase2_prior_comparison()
    write_tables()
    print(f"Wrote {OUT_MD.relative_to(ROOT)}")
    print(f"Wrote {OUT_TEX.relative_to(ROOT)}")
    for path in sorted(FIG_DIR.glob("phase*.png")):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
