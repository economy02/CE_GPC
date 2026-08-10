import argparse
import csv
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evaluate_flow_mppi_tracking import sample_axis_target
from evaluate_task_space_ik import ROBOTS, load_policy, make_env, make_flow_fn, reset_data


def sample_goal(env: Any, rng: np.random.Generator, args: argparse.Namespace) -> np.ndarray:
    """Sample a final goal."""
    if args.target_mode == "random" and args.target_axis != "all":
        return sample_axis_target(env, rng, args.target_axis)
    if args.target_mode == "random":
        return np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    return np.asarray(env.target_pos)


def straight_line(current_ee: np.ndarray, goal: np.ndarray, horizon: int) -> np.ndarray:
    """Return a straight current->goal reference path."""
    alpha = np.linspace(1.0 / horizon, 1.0, horizon)[:, None]
    return current_ee[None, :] + alpha * (goal - current_ee)[None, :]


def evaluate_sample(
    env: Any,
    infer_flow: Any,
    rng: np.random.Generator,
    jax_rng: jax.Array,
    args: argparse.Namespace,
) -> tuple[dict[str, float], jax.Array]:
    """Evaluate one hidden-waypoint Flow reference against a straight line."""
    data = reset_data(env, rng, args.target_mode == "random")
    goal = sample_goal(env, rng, args)
    current_ee = data.site_xpos[env.task.eef_site_id].copy()
    implicit_waypoint = np.clip(
        goal + np.array([0.0, 0.0, args.above_height]),
        np.asarray(env.target_low),
        np.asarray(env.target_high),
    )

    obs = jnp.asarray(np.concatenate([current_ee, goal, goal - current_ee]))
    jax_rng, flow_rng = jax.random.split(jax_rng)
    y_ref = np.asarray(infer_flow(obs, flow_rng))
    flow_path = current_ee[None, :] + args.ref_scale * y_ref
    line_path = straight_line(current_ee, goal, args.planning_horizon)

    flow_wp_dist = np.linalg.norm(flow_path - implicit_waypoint[None, :], axis=1)
    line_wp_dist = np.linalg.norm(line_path - implicit_waypoint[None, :], axis=1)
    flow_goal_dist = np.linalg.norm(flow_path - goal[None, :], axis=1)
    line_goal_dist = np.linalg.norm(line_path - goal[None, :], axis=1)

    flow_endpoint = flow_path[-1]
    line_endpoint = line_path[-1]
    row = {
        "flow_min_waypoint_distance": float(np.min(flow_wp_dist)),
        "line_min_waypoint_distance": float(np.min(line_wp_dist)),
        "waypoint_advantage": float(np.min(line_wp_dist) - np.min(flow_wp_dist)),
        "flow_final_goal_distance": float(np.linalg.norm(flow_endpoint - goal)),
        "line_final_goal_distance": float(np.linalg.norm(line_endpoint - goal)),
        "flow_min_goal_distance": float(np.min(flow_goal_dist)),
        "line_min_goal_distance": float(np.min(line_goal_dist)),
        "flow_max_z_above_goal": float(np.max(flow_path[:, 2] - goal[2])),
        "line_max_z_above_goal": float(np.max(line_path[:, 2] - goal[2])),
        "flow_endpoint_z_above_goal": float(flow_endpoint[2] - goal[2]),
        "current_x": float(current_ee[0]),
        "current_y": float(current_ee[1]),
        "current_z": float(current_ee[2]),
        "goal_x": float(goal[0]),
        "goal_y": float(goal[1]),
        "goal_z": float(goal[2]),
        "implicit_waypoint_x": float(implicit_waypoint[0]),
        "implicit_waypoint_y": float(implicit_waypoint[1]),
        "implicit_waypoint_z": float(implicit_waypoint[2]),
    }
    return row, jax_rng


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    """Summarize hidden-waypoint prior metrics."""
    return {
        "samples": float(len(rows)),
        "mean_flow_min_waypoint_distance": float(
            np.mean([row["flow_min_waypoint_distance"] for row in rows])
        ),
        "mean_line_min_waypoint_distance": float(
            np.mean([row["line_min_waypoint_distance"] for row in rows])
        ),
        "mean_waypoint_advantage": float(
            np.mean([row["waypoint_advantage"] for row in rows])
        ),
        "positive_waypoint_advantage_rate": float(
            np.mean([row["waypoint_advantage"] > 0.0 for row in rows])
        ),
        "mean_flow_max_z_above_goal": float(
            np.mean([row["flow_max_z_above_goal"] for row in rows])
        ),
        "mean_line_max_z_above_goal": float(
            np.mean([row["line_max_z_above_goal"] for row in rows])
        ),
        "mean_flow_final_goal_distance": float(
            np.mean([row["flow_final_goal_distance"] for row in rows])
        ),
    }


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    """Write per-sample rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, robot: str, summary: dict[str, float]) -> None:
    """Write a compact markdown summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Hidden-Waypoint Flow Prior Evaluation",
        "",
        f"Robot: `{robot}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Samples | {int(summary['samples'])} |",
        f"| Flow min distance to implicit waypoint | {100 * summary['mean_flow_min_waypoint_distance']:.2f} cm |",
        f"| Straight-line min distance to implicit waypoint | {100 * summary['mean_line_min_waypoint_distance']:.2f} cm |",
        f"| Waypoint advantage | {100 * summary['mean_waypoint_advantage']:.2f} cm |",
        f"| Positive waypoint advantage rate | {100 * summary['positive_waypoint_advantage_rate']:.1f}% |",
        f"| Flow max z above goal | {100 * summary['mean_flow_max_z_above_goal']:.2f} cm |",
        f"| Straight-line max z above goal | {100 * summary['mean_line_max_z_above_goal']:.2f} cm |",
        f"| Flow final goal distance | {100 * summary['mean_flow_final_goal_distance']:.2f} cm |",
    ]
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Quantify whether hidden-waypoint Flow bends toward goal-above."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="lite6")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/phase2_waypoint_hidden_flow_franka_ur5e_above_phase0.pkl"),
    )
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-axis", choices=["all", "x", "y", "z", "yz"], default="yz")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.10)
    parser.add_argument("--above-height", type=float, default=0.08)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.0)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.0)
    parser.add_argument("--success-radius", type=float, default=0.05)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--ref-scale", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/phase2_hidden_flow_prior_eval_lite6.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/phase2_hidden_flow_prior_summary_lite6.json"),
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=Path("recordings/phase2_hidden_flow_prior_summary_lite6.md"),
    )
    return parser.parse_args()


def main() -> None:
    """Run hidden-waypoint prior evaluation."""
    args = parse_args()
    env = make_env(args.robot, args)
    checkpoint = load_policy(args.policy)
    infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)

    rows = []
    for idx in range(args.samples):
        sample_rng = np.random.default_rng(rng.integers(2**31))
        row, jax_rng = evaluate_sample(env, infer_flow, sample_rng, jax_rng, args)
        rows.append(row)
        print(
            f"{idx + 1:03d}/{args.samples:03d} "
            f"wp_adv={100 * row['waypoint_advantage']:.2f}cm "
            f"flow_wp={100 * row['flow_min_waypoint_distance']:.2f}cm",
            flush=True,
        )

    summary = summarize(rows)
    write_csv(args.csv, rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with args.json.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    write_md(args.md, args.robot, summary)

    print("\nSummary")
    print(
        f"waypoint_advantage={100 * summary['mean_waypoint_advantage']:.2f}cm "
        f"positive={100 * summary['positive_waypoint_advantage_rate']:.1f}% "
        f"flow_z_above_goal={100 * summary['mean_flow_max_z_above_goal']:.2f}cm"
    )
    print(f"\nWrote {args.csv}")
    print(f"Wrote {args.json}")
    print(f"Wrote {args.md}")


if __name__ == "__main__":
    main()
