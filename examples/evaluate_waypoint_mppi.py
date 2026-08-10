import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from hydrax.algs import MPPI
from mujoco import mjx

from evaluate_flow_mppi_tracking import (
    make_controller,
    put_mjx_data,
    sample_axis_target,
    set_reference_target,
)
from evaluate_task_space_ik import ROBOTS, make_env, reset_data
from gpc.testing import _warm_start_controller_params


def sample_waypoint(
    current_ee: np.ndarray,
    goal: np.ndarray,
    env: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Sample a visible intermediate waypoint."""
    if args.waypoint_mode == "above-goal":
        waypoint = goal + np.array([0.0, 0.0, args.above_height])
        return np.clip(waypoint, np.asarray(env.target_low), np.asarray(env.target_high))

    midpoint = 0.5 * (current_ee + goal)
    offset = np.array(
        [
            rng.uniform(-args.waypoint_x_jitter, args.waypoint_x_jitter),
            rng.choice([-1.0, 1.0])
            * rng.uniform(args.waypoint_y_min, args.waypoint_y_max),
            rng.uniform(args.waypoint_z_min, args.waypoint_z_max),
        ]
    )
    waypoint = midpoint + offset
    return np.clip(waypoint, np.asarray(env.target_low), np.asarray(env.target_high))


def make_targets(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample final goal and waypoint for a waypoint-reaching episode."""
    if args.target_mode == "random" and args.target_axis != "all":
        goal = sample_axis_target(env, rng, args.target_axis)
    elif args.target_mode == "random":
        goal = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        goal = np.asarray(env.target_pos)
    current_ee = data.site_xpos[env.task.eef_site_id].copy()
    waypoint = sample_waypoint(current_ee, goal, env, rng, args)
    return waypoint, goal


def evaluate_episode(
    env: Any,
    ctrl: MPPI,
    jit_optimize: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> dict[str, float | int | bool]:
    """Evaluate one waypoint->goal MPPI teacher episode."""
    data = reset_data(env, rng, args.target_mode == "random")
    waypoint, goal = make_targets(env, data, rng, args)
    active_target = waypoint.copy()
    set_reference_target(data, active_target)
    mujoco.mj_forward(env.task.mj_model, data)

    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )

    phase = 0
    waypoint_hold = 0
    goal_hold = 0
    waypoint_reached_at = -1
    goal_reached_at = -1
    diverged = False
    min_waypoint_distance = float("inf")
    min_goal_distance = float("inf")
    path_length = 0.0
    control_delta_sum = 0.0
    previous_ee = data.site_xpos[env.task.eef_site_id].copy()
    previous_ctrl = data.ctrl.copy()
    solve_times = []
    replans = 0

    for step in range(args.max_steps):
        mujoco.mj_forward(env.task.mj_model, data)
        current_ee = data.site_xpos[env.task.eef_site_id].copy()
        waypoint_distance = float(np.linalg.norm(current_ee - waypoint))
        goal_distance = float(np.linalg.norm(current_ee - goal))
        min_waypoint_distance = min(min_waypoint_distance, waypoint_distance)
        min_goal_distance = min(min_goal_distance, goal_distance)

        finite = np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
        if (not finite) or goal_distance > args.divergence_distance:
            diverged = True
            break

        if phase == 0:
            if waypoint_distance < args.waypoint_radius:
                waypoint_hold += 1
            else:
                waypoint_hold = 0
            if waypoint_hold >= args.success_hold_steps:
                phase = 1
                waypoint_reached_at = step
                active_target = goal.copy()
                set_reference_target(data, active_target)
        else:
            if goal_distance < args.success_radius:
                goal_hold += 1
            else:
                goal_hold = 0
            if goal_hold >= args.success_hold_steps:
                goal_reached_at = step
                break

        if step % args.replan_every == 0:
            mjx_data = put_mjx_data(env, data, active_target)
            start = time.perf_counter()
            params, _ = jit_optimize(mjx_data, params)
            jax.block_until_ready(params)
            solve_times.append(time.perf_counter() - start)
            replans += 1

        action_time = (step % args.replan_every) * env.task.model.opt.timestep
        action = np.asarray(ctrl.get_action(params, action_time))
        data.ctrl[:] = action
        mujoco.mj_step(env.task.mj_model, data)
        mujoco.mj_forward(env.task.mj_model, data)

        new_ee = data.site_xpos[env.task.eef_site_id].copy()
        path_length += float(np.linalg.norm(new_ee - previous_ee))
        control_delta_sum += float(np.linalg.norm(data.ctrl - previous_ctrl))
        previous_ee = new_ee
        previous_ctrl = data.ctrl.copy()

    final_ee = data.site_xpos[env.task.eef_site_id].copy()
    final_goal_distance = float(np.linalg.norm(final_ee - goal))
    final_waypoint_distance = float(np.linalg.norm(final_ee - waypoint))
    return {
        "waypoint_success": waypoint_reached_at >= 0,
        "goal_success": goal_reached_at >= 0,
        "success": goal_reached_at >= 0,
        "waypoint_reached_at": waypoint_reached_at,
        "goal_reached_at": goal_reached_at,
        "min_waypoint_distance": min_waypoint_distance,
        "min_goal_distance": min_goal_distance,
        "final_waypoint_distance": final_waypoint_distance,
        "final_goal_distance": final_goal_distance,
        "path_length": path_length,
        "control_delta_sum": control_delta_sum,
        "mean_solve_time": float(np.mean(solve_times)) if solve_times else 0.0,
        "max_solve_time": float(np.max(solve_times)) if solve_times else 0.0,
        "num_replans": replans,
        "diverged": diverged,
        "waypoint_x": float(waypoint[0]),
        "waypoint_y": float(waypoint[1]),
        "waypoint_z": float(waypoint[2]),
        "goal_x": float(goal[0]),
        "goal_y": float(goal[1]),
        "goal_z": float(goal[2]),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize waypoint evaluation rows."""
    waypoint_success = np.asarray([row["waypoint_success"] for row in rows])
    goal_success = np.asarray([row["goal_success"] for row in rows])
    diverged = np.asarray([row["diverged"] for row in rows])
    reached = np.asarray(
        [row["goal_reached_at"] for row in rows if row["goal_success"]]
    )
    return {
        "episodes": float(len(rows)),
        "waypoint_success_rate": float(np.mean(waypoint_success)),
        "goal_success_rate": float(np.mean(goal_success)),
        "both_success_rate": float(np.mean(goal_success)),
        "divergence_rate": float(np.mean(diverged)),
        "mean_goal_reached_at": float(np.mean(reached)) if len(reached) else float("nan"),
        "mean_min_waypoint_distance": float(
            np.mean([row["min_waypoint_distance"] for row in rows])
        ),
        "mean_min_goal_distance": float(
            np.mean([row["min_goal_distance"] for row in rows])
        ),
        "mean_final_goal_distance": float(
            np.mean([row["final_goal_distance"] for row in rows])
        ),
        "mean_path_length": float(np.mean([row["path_length"] for row in rows])),
        "mean_control_delta_sum": float(
            np.mean([row["control_delta_sum"] for row in rows])
        ),
        "mean_solve_time": float(np.mean([row["mean_solve_time"] for row in rows])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-episode rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a waypoint->goal MPPI teacher."
    )
    parser.add_argument("--robot", choices=["all", *sorted(ROBOTS)], default="franka")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--noise-level", type=float, default=0.06)
    parser.add_argument("--temperature", type=float, default=0.06)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--waypoint-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-axis", choices=["all", "x", "y", "z", "yz"], default="yz")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.10)
    parser.add_argument("--waypoint-x-jitter", type=float, default=0.015)
    parser.add_argument("--waypoint-y-min", type=float, default=0.06)
    parser.add_argument("--waypoint-y-max", type=float, default=0.10)
    parser.add_argument("--waypoint-z-min", type=float, default=0.04)
    parser.add_argument("--waypoint-z-max", type=float, default=0.08)
    parser.add_argument(
        "--waypoint-mode",
        choices=["random", "above-goal"],
        default="random",
        help="Use random midpoint-offset waypoint or a fixed point above goal.",
    )
    parser.add_argument(
        "--above-height",
        type=float,
        default=0.08,
        help="Height above final goal for --waypoint-mode above-goal.",
    )
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/phase2_waypoint_teacher_eval.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/phase2_waypoint_teacher_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Run waypoint teacher evaluation."""
    args = parse_args()
    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]
    all_rows = []
    summaries = []

    for robot in robots:
        env = make_env(robot, args)
        ctrl = make_controller(env, args)
        jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
        print(f"\nEvaluating {robot} waypoint MPPI", flush=True)
        rows = []
        start = time.perf_counter()
        for episode in range(args.episodes):
            rng = np.random.default_rng(args.seed + 1009 * episode)
            row = evaluate_episode(env, ctrl, jit_optimize, rng, args)
            row = {"robot": robot, "episode": episode, **row}
            rows.append(row)
            all_rows.append(row)
            status = "success" if row["success"] else "fail"
            if row["diverged"]:
                status = "diverged"
            print(
                f"{robot} {episode + 1:03d}/{args.episodes:03d} {status} "
                f"wp={row['min_waypoint_distance']:.4f} "
                f"goal={row['final_goal_distance']:.4f}",
                flush=True,
            )

        summary = {
            "robot": robot,
            **summarize(rows),
            "elapsed_sec": time.perf_counter() - start,
        }
        summaries.append(summary)

    write_csv(args.csv, all_rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with args.json.open("w") as f:
        json.dump({"summaries": summaries}, f, indent=2, sort_keys=True)

    print("\nSummary")
    for summary in summaries:
        print(
            f"{summary['robot']}: waypoint={summary['waypoint_success_rate']:.3f} "
            f"goal={summary['goal_success_rate']:.3f} "
            f"final={summary['mean_final_goal_distance']:.4f}"
        )
    print(f"\nWrote {args.csv}")
    print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
