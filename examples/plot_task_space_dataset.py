import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    """Load a compressed task-space dataset."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def robot_masks(robot_name: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Return stable robot masks for plotting."""
    return [(name, robot_name == name) for name in sorted(set(robot_name.tolist()))]


def compute_metrics(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute basic sanity metrics for current-relative EE trajectories."""
    current_ee = data["obs"][:, :3]
    goal = data["goal"]
    y = data["y"]
    future_ee = current_ee[:, None, :] + y

    goal_vec = goal - current_ee
    start_distance = np.linalg.norm(goal_vec, axis=1)
    distance_over_horizon = np.linalg.norm(goal[:, None, :] - future_ee, axis=2)
    final_distance = distance_over_horizon[:, -1]
    improvement = start_distance - final_distance

    endpoint = y[:, -1]
    denom = (
        np.linalg.norm(endpoint, axis=1)
        * np.linalg.norm(goal_vec, axis=1)
        + 1e-8
    )
    cosine = np.sum(endpoint * goal_vec, axis=1) / denom

    return {
        "start_distance": start_distance,
        "distance_over_horizon": distance_over_horizon,
        "final_distance": final_distance,
        "improvement": improvement,
        "cosine": cosine,
    }


def summarize(
    data: dict[str, np.ndarray], metrics: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Summarize dataset quality by robot."""
    summary = {}
    for robot, mask in robot_masks(data["robot_name"]):
        summary[robot] = {
            "samples": int(np.sum(mask)),
            "success_fraction": float(np.mean(data["success"][mask])),
            "mean_start_distance": float(np.mean(metrics["start_distance"][mask])),
            "mean_final_distance": float(np.mean(metrics["final_distance"][mask])),
            "mean_improvement": float(np.mean(metrics["improvement"][mask])),
            "positive_improvement_fraction": float(
                np.mean(metrics["improvement"][mask] > 0.0)
            ),
            "mean_goal_cosine": float(np.mean(metrics["cosine"][mask])),
        }
    return summary


def plot_dataset(
    data: dict[str, np.ndarray],
    metrics: dict[str, np.ndarray],
    output: Path,
    max_traces_per_robot: int,
) -> None:
    """Create a compact sanity plot for the task-space dataset."""
    output.parent.mkdir(parents=True, exist_ok=True)
    robots = robot_masks(data["robot_name"])
    colors = {
        "franka": "#2f80ed",
        "lite6": "#d1495b",
        "ur5e": "#2a9d8f",
    }

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax_traj_xy = fig.add_subplot(gs[0, 0])
    ax_traj_xz = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[0, 2])
    ax_improve = fig.add_subplot(gs[1, 0])
    ax_cosine = fig.add_subplot(gs[1, 1])
    ax_box = fig.add_subplot(gs[1, 2])

    rng = np.random.default_rng(0)
    for robot, mask in robots:
        idx = np.flatnonzero(mask)
        if len(idx) > max_traces_per_robot:
            idx = rng.choice(idx, size=max_traces_per_robot, replace=False)
        color = colors.get(robot, None)
        y = data["y"][idx]
        goal_vec = data["goal"][idx] - data["obs"][idx, :3]

        for traj, target in zip(y, goal_vec, strict=False):
            path = np.vstack([np.zeros(3), traj])
            ax_traj_xy.plot(path[:, 0], path[:, 1], color=color, alpha=0.22, lw=1)
            ax_traj_xy.scatter(target[0], target[1], color=color, alpha=0.16, s=14)
            ax_traj_xz.plot(path[:, 0], path[:, 2], color=color, alpha=0.22, lw=1)
            ax_traj_xz.scatter(target[0], target[2], color=color, alpha=0.16, s=14)

        horizon_mean = np.mean(metrics["distance_over_horizon"][mask], axis=0)
        steps = np.arange(1, horizon_mean.shape[0] + 1)
        ax_error.plot(steps, horizon_mean, label=robot, color=color, lw=2)
        ax_improve.hist(
            metrics["improvement"][mask],
            bins=24,
            alpha=0.45,
            label=robot,
            color=color,
        )
        ax_cosine.hist(
            metrics["cosine"][mask],
            bins=24,
            alpha=0.45,
            label=robot,
            color=color,
        )

    ax_traj_xy.axhline(0, color="#888888", lw=0.8)
    ax_traj_xy.axvline(0, color="#888888", lw=0.8)
    ax_traj_xy.set_title("Relative EE Trajectories XY")
    ax_traj_xy.set_xlabel("delta x [m]")
    ax_traj_xy.set_ylabel("delta y [m]")
    ax_traj_xy.set_aspect("equal", adjustable="box")

    ax_traj_xz.axhline(0, color="#888888", lw=0.8)
    ax_traj_xz.axvline(0, color="#888888", lw=0.8)
    ax_traj_xz.set_title("Relative EE Trajectories XZ")
    ax_traj_xz.set_xlabel("delta x [m]")
    ax_traj_xz.set_ylabel("delta z [m]")
    ax_traj_xz.set_aspect("equal", adjustable="box")

    ax_error.set_title("Mean Target Error Over Horizon")
    ax_error.set_xlabel("future step")
    ax_error.set_ylabel("distance to goal [m]")
    ax_error.legend(frameon=False)

    ax_improve.axvline(0, color="#111111", lw=1)
    ax_improve.set_title("Start Error - Final Error")
    ax_improve.set_xlabel("positive means moving toward goal [m]")
    ax_improve.set_ylabel("sample count")
    ax_improve.legend(frameon=False)

    ax_cosine.axvline(0, color="#111111", lw=1)
    ax_cosine.set_title("Endpoint / Goal Direction Cosine")
    ax_cosine.set_xlabel("1.0 means aligned")
    ax_cosine.set_ylabel("sample count")
    ax_cosine.legend(frameon=False)

    box_data = [metrics["final_distance"][mask] for _, mask in robots]
    ax_box.boxplot(box_data, labels=[robot for robot, _ in robots], showfliers=False)
    ax_box.axhline(0.03, color="#d1495b", lw=1.2, linestyle="--", label="3cm")
    ax_box.set_title("Best-Rollout Final Error")
    ax_box.set_ylabel("distance to goal [m]")
    ax_box.legend(frameon=False)

    fig.suptitle("Task-Space MPPI Dataset Sanity Check", fontsize=16)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot sanity checks for a task-space MPPI dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/task_space_dataset_sanity.png"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("recordings/task_space_dataset_sanity_summary.json"),
    )
    parser.add_argument("--max-traces-per-robot", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    """Generate task-space dataset sanity artifacts."""
    args = parse_args()
    data = load_dataset(args.dataset)
    metrics = compute_metrics(data)
    summary = summarize(data, metrics)
    plot_dataset(data, metrics, args.output, args.max_traces_per_robot)

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print("Dataset sanity summary")
    for robot, values in summary.items():
        print(
            f"{robot}: n={values['samples']} "
            f"improve={values['mean_improvement']:.4f} "
            f"positive={100 * values['positive_improvement_fraction']:.1f}% "
            f"cos={values['mean_goal_cosine']:.3f} "
            f"final={values['mean_final_distance']:.4f}"
        )
    print(f"\nWrote {args.output}")
    print(f"Wrote {args.summary_json}")


if __name__ == "__main__":
    main()
