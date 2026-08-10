import argparse
import json
from pathlib import Path
from typing import Any

import cloudpickle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np


def load_policy(path: Path) -> dict[str, Any]:
    """Load a task-space flow checkpoint."""
    with path.open("rb") as f:
        return cloudpickle.load(f)


def load_dataset(path: Path, robots: list[str]) -> dict[str, np.ndarray]:
    """Load and optionally filter task-space dataset samples."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}

    if robots:
        mask = np.zeros(arrays["robot_name"].shape, dtype=bool)
        for robot in robots:
            mask |= arrays["robot_name"] == robot
        arrays = {key: value[mask] for key, value in arrays.items()}
    return arrays


def normalize_obs(obs: np.ndarray, stats: dict[str, Any]) -> jax.Array:
    """Normalize observations with training-set statistics."""
    obs_mean = np.asarray(stats["obs_mean"], dtype=np.float32)
    obs_std = np.asarray(stats["obs_std"], dtype=np.float32)
    return jnp.asarray((obs - obs_mean) / obs_std)


def generate(
    model: Any,
    obs: jax.Array,
    rng: jax.Array,
    horizon: int,
    dt: float,
) -> jax.Array:
    """Generate normalized task-space trajectories from a flow model."""
    y = jax.random.normal(rng, (obs.shape[0], horizon, 3))

    def _step(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y, t = carry
        batch_t = jnp.full((obs.shape[0], 1), t)
        y = y + dt * model(y, obs, batch_t)
        return jnp.clip(y, -1.5, 1.5), t + dt

    y, _ = jax.lax.while_loop(
        lambda carry: carry[1] < 1.0,
        _step,
        (y, jnp.array(0.0)),
    )
    return y


def metrics(obs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute trajectory quality metrics."""
    current_ee = obs[:, :3]
    goal = obs[:, 3:6]
    goal_vec = goal - current_ee
    endpoint = y[:, -1]
    start_distance = np.linalg.norm(goal_vec, axis=1)
    final_distance = np.linalg.norm(goal_vec - endpoint, axis=1)
    improvement = start_distance - final_distance
    cosine = np.sum(endpoint * goal_vec, axis=1) / (
        np.linalg.norm(endpoint, axis=1) * np.linalg.norm(goal_vec, axis=1)
        + 1e-8
    )
    return {
        "mean_start_distance": float(np.mean(start_distance)),
        "mean_final_distance": float(np.mean(final_distance)),
        "mean_improvement": float(np.mean(improvement)),
        "positive_improvement_fraction": float(np.mean(improvement > 0.0)),
        "mean_goal_cosine": float(np.mean(cosine)),
    }


def robot_summary(
    obs: np.ndarray,
    teacher_y: np.ndarray,
    model_y: np.ndarray,
    robot_name: np.ndarray,
) -> dict[str, dict[str, dict[str, float]]]:
    """Summarize teacher/model metrics per robot."""
    summary = {}
    for robot in sorted(set(robot_name.tolist())):
        mask = robot_name == robot
        summary[robot] = {
            "teacher": metrics(obs[mask], teacher_y[mask]),
            "model": metrics(obs[mask], model_y[mask]),
            "samples": int(np.sum(mask)),
        }
    return summary


def plot_outputs(
    obs: np.ndarray,
    teacher_y: np.ndarray,
    model_y: np.ndarray,
    robot_name: np.ndarray,
    output: Path,
    max_traces_per_robot: int,
) -> None:
    """Plot teacher trajectories against Flow model generated trajectories."""
    output.parent.mkdir(parents=True, exist_ok=True)
    robots = sorted(set(robot_name.tolist()))
    colors = {
        "franka": "#2f80ed",
        "lite6": "#d1495b",
        "ur5e": "#2a9d8f",
    }
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax_teacher_xy = fig.add_subplot(gs[0, 0])
    ax_model_xy = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[0, 2])
    ax_teacher_xz = fig.add_subplot(gs[1, 0])
    ax_model_xz = fig.add_subplot(gs[1, 1])
    ax_bar = fig.add_subplot(gs[1, 2])

    bar_labels = []
    bar_values = []
    bar_colors = []

    for robot in robots:
        mask = robot_name == robot
        idx = np.flatnonzero(mask)
        if len(idx) > max_traces_per_robot:
            idx = rng.choice(idx, size=max_traces_per_robot, replace=False)
        color = colors.get(robot)
        goal_vec = obs[idx, 3:6] - obs[idx, :3]

        for teacher, model, target in zip(
            teacher_y[idx], model_y[idx], goal_vec, strict=False
        ):
            teacher_path = np.vstack([np.zeros(3), teacher])
            model_path = np.vstack([np.zeros(3), model])
            ax_teacher_xy.plot(
                teacher_path[:, 0], teacher_path[:, 1], color=color, alpha=0.22
            )
            ax_model_xy.plot(
                model_path[:, 0], model_path[:, 1], color=color, alpha=0.22
            )
            ax_teacher_xy.scatter(target[0], target[1], color=color, alpha=0.12, s=12)
            ax_model_xy.scatter(target[0], target[1], color=color, alpha=0.12, s=12)
            ax_teacher_xz.plot(
                teacher_path[:, 0], teacher_path[:, 2], color=color, alpha=0.22
            )
            ax_model_xz.plot(
                model_path[:, 0], model_path[:, 2], color=color, alpha=0.22
            )
            ax_teacher_xz.scatter(target[0], target[2], color=color, alpha=0.12, s=12)
            ax_model_xz.scatter(target[0], target[2], color=color, alpha=0.12, s=12)

        current = obs[mask, :3]
        goal = obs[mask, 3:6]
        teacher_dist = np.linalg.norm(
            goal[:, None, :] - (current[:, None, :] + teacher_y[mask]), axis=2
        )
        model_dist = np.linalg.norm(
            goal[:, None, :] - (current[:, None, :] + model_y[mask]), axis=2
        )
        steps = np.arange(1, teacher_dist.shape[1] + 1)
        ax_error.plot(
            steps,
            teacher_dist.mean(axis=0),
            color=color,
            lw=2.0,
            linestyle="-",
            label=f"{robot} teacher",
        )
        ax_error.plot(
            steps,
            model_dist.mean(axis=0),
            color=color,
            lw=2.0,
            linestyle="--",
            label=f"{robot} model",
        )

        teacher_metrics = metrics(obs[mask], teacher_y[mask])
        model_metrics = metrics(obs[mask], model_y[mask])
        bar_labels.extend([f"{robot}\nteacher", f"{robot}\nmodel"])
        bar_values.extend(
            [
                teacher_metrics["mean_goal_cosine"],
                model_metrics["mean_goal_cosine"],
            ]
        )
        bar_colors.extend([color, color])

    for ax, title in (
        (ax_teacher_xy, "Teacher Relative Trajectories XY"),
        (ax_model_xy, "Flow Model Relative Trajectories XY"),
        (ax_teacher_xz, "Teacher Relative Trajectories XZ"),
        (ax_model_xz, "Flow Model Relative Trajectories XZ"),
    ):
        ax.axhline(0, color="#888888", lw=0.8)
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("delta x [m]")
        ax.set_ylabel("delta y/z [m]")
        ax.set_aspect("equal", adjustable="box")

    ax_error.set_title("Distance To Goal Over Horizon")
    ax_error.set_xlabel("future step")
    ax_error.set_ylabel("distance [m]")
    ax_error.legend(frameon=False, fontsize=9)

    ax_bar.bar(np.arange(len(bar_values)), bar_values, color=bar_colors, alpha=0.75)
    ax_bar.set_xticks(np.arange(len(bar_values)), bar_labels, rotation=0)
    ax_bar.axhline(0.8, color="#111111", lw=1, linestyle="--")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_title("Goal Direction Cosine")
    ax_bar.set_ylabel("cosine")

    fig.suptitle("Task-Space Flow Output Check", fontsize=16)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot outputs from a trained task-space Flow policy."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all.npz"),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/task_space_flow_franka_ur5e.pkl"),
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        default=["franka", "ur5e"],
    )
    parser.add_argument("--sample-count", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-traces-per-robot", type=int, default=80)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/task_space_flow_outputs.png"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("recordings/task_space_flow_outputs_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Plot teacher and model task-space trajectories."""
    args = parse_args()
    checkpoint = load_policy(args.policy)
    model = checkpoint["model"]
    stats = checkpoint["stats"]
    data = load_dataset(args.dataset, args.robots)

    rng = np.random.default_rng(args.seed)
    n = min(args.sample_count, data["obs"].shape[0])
    idx = rng.choice(data["obs"].shape[0], size=n, replace=False)

    obs = data["obs"][idx]
    teacher_y = data["y"][idx]
    robot_name = data["robot_name"][idx]

    norm_obs = normalize_obs(obs, stats)
    jax_rng = jax.random.key(args.seed)
    y_scale = float(stats["y_scale"])
    model_y = generate(
        model,
        norm_obs,
        jax_rng,
        teacher_y.shape[1],
        float(stats["inference_dt"]),
    )
    model_y = np.asarray(model_y) * y_scale

    summary = robot_summary(obs, teacher_y, model_y, robot_name)
    plot_outputs(
        obs,
        teacher_y,
        model_y,
        robot_name,
        args.output,
        args.max_traces_per_robot,
    )

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print("Flow output summary")
    for robot, values in summary.items():
        teacher = values["teacher"]
        model_metrics = values["model"]
        print(
            f"{robot}: n={values['samples']} "
            f"teacher cos={teacher['mean_goal_cosine']:.3f} "
            f"model cos={model_metrics['mean_goal_cosine']:.3f} "
            f"teacher improve={teacher['mean_improvement']:.4f} "
            f"model improve={model_metrics['mean_improvement']:.4f}"
        )
    print(f"\nWrote {args.output}")
    print(f"Wrote {args.summary_json}")


if __name__ == "__main__":
    main()
