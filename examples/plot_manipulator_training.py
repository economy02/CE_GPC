import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


SCALARS = [
    "sim/policy_cost",
    "sim/spc_cost",
    "sim/policy_best_frac",
    "fit/loss",
    "sim/time",
    "fit/time",
]


def latest_log_dir(root: Path) -> Path:
    """Return the most recent TensorBoard run under a root directory."""
    runs = sorted(path for path in root.iterdir() if path.is_dir())
    if not runs:
        raise FileNotFoundError(f"No TensorBoard runs found in {root}")
    return runs[-1]


def read_run(log_dir: Path) -> list[dict[str, float]]:
    """Read scalar metrics from a TensorBoard run."""
    events = event_accumulator.EventAccumulator(str(log_dir))
    events.Reload()

    rows: dict[int, dict[str, float]] = {}
    for tag in SCALARS:
        if tag not in events.Tags()["scalars"]:
            continue
        for event in events.Scalars(tag):
            rows.setdefault(event.step, {"step": event.step})
            rows[event.step][tag] = event.value

    if not rows:
        raise RuntimeError(f"No scalar metrics found in {log_dir}")
    return [rows[step] for step in sorted(rows)]


def write_csv(path: Path, robot: str, rows: list[dict[str, float]]) -> None:
    """Write per-iteration metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["robot", "step", *SCALARS]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({"robot": robot, **row})


def append_summary(
    summary_rows: list[dict[str, float | str]], robot: str, rows: list[dict[str, float]]
) -> None:
    """Append a compact final-iteration summary."""
    first = rows[0]
    final = rows[-1]
    summary_rows.append(
        {
            "robot": robot,
            "iters": len(rows),
            "policy_cost_0": first["sim/policy_cost"],
            "policy_cost_final": final["sim/policy_cost"],
            "spc_cost_0": first["sim/spc_cost"],
            "spc_cost_final": final["sim/spc_cost"],
            "policy_best_final": final["sim/policy_best_frac"],
            "loss_0": first["fit/loss"],
            "loss_final": final["fit/loss"],
            "sim_time_final": final.get("sim/time", 0.0),
            "fit_time_final": final.get("fit/time", 0.0),
        }
    )


def plot_runs(
    all_rows: dict[str, list[dict[str, float]]], output: Path, title: str
) -> None:
    """Plot Fig. 5-style cost, best-fraction, and loss curves."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    for robot, rows in all_rows.items():
        steps = [row["step"] for row in rows]
        axes[0].plot(
            steps, [row["sim/policy_cost"] for row in rows], label=f"{robot} policy"
        )
        axes[0].plot(
            steps,
            [row["sim/spc_cost"] for row in rows],
            linestyle="--",
            label=f"{robot} SPC",
        )
        axes[1].plot(
            steps,
            [100.0 * row["sim/policy_best_frac"] for row in rows],
            label=robot,
        )
        axes[2].plot(steps, [row["fit/loss"] for row in rows], label=robot)

    axes[0].set_title("Cost")
    axes[0].set_xlabel("Training iteration")
    axes[0].set_ylabel("Rollout cost")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Policy Best Fraction")
    axes[1].set_xlabel("Training iteration")
    axes[1].set_ylabel("Policy best (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Flow-Matching Loss")
    axes[2].set_xlabel("Training iteration")
    axes[2].set_ylabel("Loss")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.savefig(output, dpi=160)


def write_summary(path: Path, summary_rows: list[dict[str, float | str]]) -> None:
    """Write a compact Markdown summary table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Manipulator CNN-GPC Training Summary",
        "",
        "| Robot | Iters | Policy Cost 0 -> Final | SPC Cost 0 -> Final | Policy Best Final | Loss 0 -> Final |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {robot} | {iters} | {policy_cost_0:.4f} -> {policy_cost_final:.4f} "
            "| {spc_cost_0:.4f} -> {spc_cost_final:.4f} | {policy_best_final:.2%} "
            "| {loss_0:.4f} -> {loss_final:.4f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and plot manipulator GPC training metrics"
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("ROBOT", "LOG_DIR"),
        required=True,
        help="Robot name and TensorBoard run directory. Use /path/latest for newest.",
    )
    parser.add_argument(
        "--output",
        default="recordings/manipulator_cnn_gpc_metrics.png",
        help="Output PNG path",
    )
    parser.add_argument(
        "--csv-dir",
        default="recordings",
        help="Directory for per-robot CSV exports",
    )
    parser.add_argument(
        "--summary",
        default="recordings/manipulator_cnn_gpc_summary.md",
        help="Output Markdown summary path",
    )
    args = parser.parse_args()

    all_rows = {}
    summary_rows = []
    for robot, raw_log_dir in args.run:
        log_dir = Path(raw_log_dir)
        if log_dir.name == "latest":
            log_dir = latest_log_dir(log_dir.parent)
        rows = read_run(log_dir)
        all_rows[robot] = rows
        write_csv(Path(args.csv_dir) / f"{robot}_cnn_gpc_metrics.csv", robot, rows)
        append_summary(summary_rows, robot, rows)
        print(f"Read {robot}: {log_dir}")

    plot_runs(
        all_rows,
        Path(args.output),
        "Fixed-Offset Manipulator CNN-GPC Training Metrics",
    )
    write_summary(Path(args.summary), summary_rows)
    print(f"Saved plot to {args.output}")
    print(f"Saved summary to {args.summary}")


if __name__ == "__main__":
    main()
