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
    runs = sorted(path for path in root.iterdir() if path.is_dir())
    if not runs:
        raise FileNotFoundError(f"No TensorBoard runs found in {root}")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot double cart-pole GPC training metrics"
    )
    parser.add_argument(
        "--log-dir",
        default="/tmp/gpc_double_cart_pole/latest",
        help="TensorBoard run directory, or 'latest' under the log root",
    )
    parser.add_argument(
        "--output",
        default="recordings/double_cart_pole_training_metrics.png",
        help="Output PNG path",
    )
    parser.add_argument(
        "--csv",
        default="recordings/double_cart_pole_training_metrics.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    if log_dir.name == "latest":
        log_dir = latest_log_dir(log_dir.parent)

    events = event_accumulator.EventAccumulator(str(log_dir))
    events.Reload()

    rows = {}
    for tag in SCALARS:
        if tag not in events.Tags()["scalars"]:
            continue
        for event in events.Scalars(tag):
            rows.setdefault(event.step, {"step": event.step})
            rows[event.step][tag] = event.value

    if not rows:
        raise RuntimeError(f"No scalar metrics found in {log_dir}")

    data = [rows[step] for step in sorted(rows)]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["step", *SCALARS]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)

    steps = [row["step"] for row in data]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    axes[0, 0].plot(
        steps, [row["sim/policy_cost"] for row in data], label="GPC policy"
    )
    axes[0, 0].plot(steps, [row["sim/spc_cost"] for row in data], label="SPC")
    axes[0, 0].set_title("Policy vs. Sampling-Based Predictive Control")
    axes[0, 0].set_xlabel("Training iteration")
    axes[0, 0].set_ylabel("Cost")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(
        steps,
        [100.0 * row["sim/policy_best_frac"] for row in data],
        color="tab:green",
    )
    axes[0, 1].set_title("Rollouts Where Policy Beats SPC")
    axes[0, 1].set_xlabel("Training iteration")
    axes[0, 1].set_ylabel("Policy best (%)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(steps, [row["fit/loss"] for row in data], color="tab:red")
    axes[1, 0].set_title("Flow-Matching Fit Loss")
    axes[1, 0].set_xlabel("Training iteration")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(steps, [row["sim/time"] for row in data], label="simulation")
    axes[1, 1].plot(steps, [row["fit/time"] for row in data], label="fit")
    axes[1, 1].set_title("Per-Iteration Runtime")
    axes[1, 1].set_xlabel("Training iteration")
    axes[1, 1].set_ylabel("Seconds")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Double Cart-Pole GPC Training Metrics\n{log_dir}",
        fontsize=13,
    )
    fig.savefig(output, dpi=160)
    print(f"Read TensorBoard run: {log_dir}")
    print(f"Saved graph to {output}")
    print(f"Saved data to {csv_path}")


if __name__ == "__main__":
    main()
