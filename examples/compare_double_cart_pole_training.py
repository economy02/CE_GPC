import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


def read_scalar(log_dir: Path, tag: str) -> tuple[list[int], list[float]]:
    events = event_accumulator.EventAccumulator(str(log_dir))
    events.Reload()
    scalars = events.Scalars(tag)
    return [event.step for event in scalars], [event.value for event in scalars]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 10-iteration and 50-iteration double cart-pole runs"
    )
    parser.add_argument(
        "--run10", default="/tmp/gpc_double_cart_pole_10iter/20260720_101110"
    )
    parser.add_argument(
        "--run50", default="/tmp/gpc_double_cart_pole/20260720_090148"
    )
    parser.add_argument(
        "--output",
        default="recordings/double_cart_pole_10_vs_50_metrics.png",
    )
    args = parser.parse_args()

    runs = {
        "10 iterations": Path(args.run10),
        "50 iterations": Path(args.run50),
    }
    colors = {"10 iterations": "tab:orange", "50 iterations": "tab:blue"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    plots = [
        ("sim/policy_cost", "GPC Policy Cost", "Cost", axes[0, 0]),
        ("sim/spc_cost", "SPC Cost", "Cost", axes[0, 1]),
        ("sim/policy_best_frac", "Policy Beats SPC", "Fraction", axes[1, 0]),
        ("fit/loss", "Flow-Matching Loss", "Loss", axes[1, 1]),
    ]

    for tag, title, ylabel, axis in plots:
        for label, log_dir in runs.items():
            steps, values = read_scalar(log_dir, tag)
            if tag == "sim/policy_best_frac":
                values = [100.0 * value for value in values]
                ylabel = "Policy best (%)"
            axis.plot(steps, values, label=label, color=colors[label])
        axis.set_title(title)
        axis.set_xlabel("Training iteration")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.suptitle("Double Cart-Pole GPC: 10 vs 50 Training Iterations")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(f"Saved comparison graph to {output}")


if __name__ == "__main__":
    main()
