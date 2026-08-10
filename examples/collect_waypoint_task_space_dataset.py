import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from hydrax.algs import MPPI

from evaluate_flow_mppi_tracking import (
    make_controller,
    put_mjx_data,
    sample_axis_target,
    set_reference_target,
)
from evaluate_task_space_ik import ROBOTS, make_env, reset_data
from evaluate_waypoint_mppi import sample_waypoint
from gpc.testing import _warm_start_controller_params


ROBOT_IDS = {
    "franka": 0,
    "lite6": 1,
    "ur5e": 2,
}


def make_targets(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample final goal and waypoint."""
    if args.target_mode == "random" and args.target_axis != "all":
        goal = sample_axis_target(env, rng, args.target_axis)
    elif args.target_mode == "random":
        goal = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        goal = np.asarray(env.target_pos)
    current_ee = data.site_xpos[env.task.eef_site_id].copy()
    waypoint = sample_waypoint(current_ee, goal, env, rng, args)
    return waypoint, goal


def sample_obs(
    current_ee: np.ndarray,
    waypoint: np.ndarray,
    goal: np.ndarray,
    phase: int,
) -> np.ndarray:
    """Build waypoint task-space observation."""
    return np.concatenate(
        [
            current_ee,
            waypoint,
            goal,
            waypoint - current_ee,
            goal - current_ee,
            np.array([float(phase)], dtype=float),
        ]
    )


def collect_episode(
    env: Any,
    ctrl: MPPI,
    jit_optimize: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect waypoint task-space samples from one MPPI teacher episode."""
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
    samples = []

    for step in range(args.max_steps):
        mujoco.mj_forward(env.task.mj_model, data)
        current_ee = data.site_xpos[env.task.eef_site_id].copy()
        waypoint_distance = float(np.linalg.norm(current_ee - waypoint))
        goal_distance = float(np.linalg.norm(current_ee - goal))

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
                params = ctrl.init_params()
                params = _warm_start_controller_params(
                    params,
                    jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
                )
        else:
            if goal_distance < args.success_radius:
                goal_hold += 1
            else:
                goal_hold = 0
            if goal_hold >= args.success_hold_steps:
                goal_reached_at = step
                break

        if step % args.replan_every == 0:
            active_target = waypoint if phase == 0 else goal
            set_reference_target(data, active_target)
            mjx_data = put_mjx_data(env, data, active_target)
            params, rollouts = jit_optimize(mjx_data, params)
            jax.block_until_ready(params)
            costs = np.asarray(jnp.sum(rollouts.costs, axis=1))
            best_idx = int(np.argmin(costs))
            best_ee_pos = np.asarray(rollouts.trace_sites[best_idx, 1:, 0, :])
            best_cost = float(costs[best_idx])
            active_final_distance = float(
                np.linalg.norm(best_ee_pos[-1] - active_target)
            )
            samples.append(
                {
                    "obs": sample_obs(current_ee, waypoint, goal, phase),
                    "y": best_ee_pos - current_ee[None, :],
                    "ee_pos": best_ee_pos,
                    "current_ee": current_ee.copy(),
                    "waypoint": waypoint.copy(),
                    "goal": goal.copy(),
                    "active_target": active_target.copy(),
                    "phase": phase,
                    "cost": best_cost,
                    "start_active_distance": float(
                        np.linalg.norm(current_ee - active_target)
                    ),
                    "best_active_final_distance": active_final_distance,
                    "step": step,
                }
            )

        action_time = (step % args.replan_every) * env.task.model.opt.timestep
        data.ctrl[:] = np.asarray(ctrl.get_action(params, action_time))
        mujoco.mj_step(env.task.mj_model, data)

    mujoco.mj_forward(env.task.mj_model, data)
    final_ee = data.site_xpos[env.task.eef_site_id].copy()
    episode = {
        "waypoint_success": waypoint_reached_at >= 0,
        "goal_success": goal_reached_at >= 0,
        "waypoint_reached_at": waypoint_reached_at,
        "goal_reached_at": goal_reached_at,
        "final_waypoint_distance": float(np.linalg.norm(final_ee - waypoint)),
        "final_goal_distance": float(np.linalg.norm(final_ee - goal)),
        "diverged": diverged,
        "sample_count": len(samples),
    }
    return samples, episode


def collect_robot(robot: str, args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collect waypoint task-space samples for one robot."""
    env = make_env(robot, args)
    ctrl = make_controller(env, args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
    rng = np.random.default_rng(args.seed)

    rows = {
        "obs": [],
        "y": [],
        "ee_pos": [],
        "current_ee": [],
        "waypoint": [],
        "goal": [],
        "active_target": [],
        "phase": [],
        "cost": [],
        "start_active_distance": [],
        "best_active_final_distance": [],
        "step": [],
    }
    episode_rows = []
    start = time.perf_counter()

    print(f"\nCollecting {robot} waypoint task-space dataset", flush=True)
    for episode_idx in range(args.episodes):
        episode_rng = np.random.default_rng(rng.integers(2**31))
        samples, episode = collect_episode(env, ctrl, jit_optimize, episode_rng, args)
        episode_rows.append(episode)
        for sample in samples:
            for key in rows:
                rows[key].append(sample[key])
        status = "success" if episode["goal_success"] else "fail"
        if episode["diverged"]:
            status = "diverged"
        print(
            f"{robot} {episode_idx + 1:03d}/{args.episodes:03d} {status} "
            f"samples={episode['sample_count']} "
            f"final={episode['final_goal_distance']:.4f}",
            flush=True,
        )

    n = len(rows["obs"])
    robot_id = ROBOT_IDS[robot]
    arrays = {
        "obs": np.asarray(rows["obs"], dtype=np.float32),
        "y": np.asarray(rows["y"], dtype=np.float32),
        "ee_pos": np.asarray(rows["ee_pos"], dtype=np.float32),
        "current_ee": np.asarray(rows["current_ee"], dtype=np.float32),
        "waypoint": np.asarray(rows["waypoint"], dtype=np.float32),
        "goal": np.asarray(rows["goal"], dtype=np.float32),
        "active_target": np.asarray(rows["active_target"], dtype=np.float32),
        "phase": np.asarray(rows["phase"], dtype=np.int32),
        "cost": np.asarray(rows["cost"], dtype=np.float32),
        "start_active_distance": np.asarray(
            rows["start_active_distance"], dtype=np.float32
        ),
        "best_active_final_distance": np.asarray(
            rows["best_active_final_distance"], dtype=np.float32
        ),
        "step": np.asarray(rows["step"], dtype=np.int32),
        "robot_id": np.full((n,), robot_id, dtype=np.int32),
        "robot_name": np.full((n,), robot),
    }
    summary = {
        "robot": robot,
        "episodes": args.episodes,
        "samples": n,
        "waypoint_success_rate": float(
            np.mean([row["waypoint_success"] for row in episode_rows])
        ),
        "goal_success_rate": float(
            np.mean([row["goal_success"] for row in episode_rows])
        ),
        "divergence_rate": float(np.mean([row["diverged"] for row in episode_rows])),
        "mean_final_goal_distance": float(
            np.mean([row["final_goal_distance"] for row in episode_rows])
        ),
        "phase0_samples": int(np.sum(arrays["phase"] == 0)),
        "phase1_samples": int(np.sum(arrays["phase"] == 1)),
        "elapsed_sec": time.perf_counter() - start,
    }
    return arrays, summary


def concat_robot_arrays(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate per-robot arrays."""
    keys = chunks[0].keys()
    return {key: np.concatenate([chunk[key] for chunk in chunks], axis=0) for key in keys}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect waypoint task-space dataset from MPPI teacher."
    )
    parser.add_argument("--robot", choices=["all", *sorted(ROBOTS)], default="franka")
    parser.add_argument("--episodes", type=int, default=20)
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
    parser.add_argument("--target-radius-min", type=float, default=0.08)
    parser.add_argument("--target-radius-max", type=float, default=0.12)
    parser.add_argument("--waypoint-mode", choices=["random", "above-goal"], default="above-goal")
    parser.add_argument("--above-height", type=float, default=0.08)
    parser.add_argument("--waypoint-x-jitter", type=float, default=0.015)
    parser.add_argument("--waypoint-y-min", type=float, default=0.08)
    parser.add_argument("--waypoint-y-max", type=float, default=0.12)
    parser.add_argument("--waypoint-z-min", type=float, default=0.05)
    parser.add_argument("--waypoint-z-max", type=float, default=0.08)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/phase2_waypoint_dataset_franka.npz"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("recordings/phase2_waypoint_dataset_franka_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Collect and save waypoint task-space dataset."""
    args = parse_args()
    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]
    chunks = []
    summaries = []
    for robot in robots:
        arrays, summary = collect_robot(robot, args)
        chunks.append(arrays)
        summaries.append(summary)

    dataset = concat_robot_arrays(chunks)
    metadata = {
        "task": "waypoint_reaching",
        "waypoint_mode": args.waypoint_mode,
        "above_height": args.above_height,
        "planning_horizon": args.planning_horizon,
        "obs_schema": [
            "current_ee",
            "waypoint",
            "goal",
            "waypoint-current_ee",
            "goal-current_ee",
            "phase",
        ],
        "summaries": summaries,
    }
    dataset["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)
    with args.summary_json.open("w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    print("\nDataset summary")
    for summary in summaries:
        print(
            f"{summary['robot']}: samples={summary['samples']} "
            f"wp={summary['waypoint_success_rate']:.2f} "
            f"goal={summary['goal_success_rate']:.2f} "
            f"phase0={summary['phase0_samples']} "
            f"phase1={summary['phase1_samples']}"
        )
    print(f"\nWrote {args.output}")
    print(f"Wrote {args.summary_json}")


if __name__ == "__main__":
    main()
