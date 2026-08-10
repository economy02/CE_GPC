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

from evaluate_task_space_ik import (
    ROBOTS,
    load_policy,
    make_env,
    make_flow_fn,
    reset_data,
)
from gpc.testing import _warm_start_controller_params


def make_controller(env: Any, args: argparse.Namespace) -> MPPI:
    """Create an MPPI controller for tracking a Cartesian reference target."""
    return MPPI(
        env.task,
        num_samples=args.num_samples,
        noise_level=args.noise_level,
        temperature=args.temperature,
        num_randomizations=1,
    )


def put_mjx_data(env: Any, data: mujoco.MjData, ref_pos: np.ndarray) -> mjx.Data:
    """Copy MuJoCo state into MJX and set the active MPPI target."""
    mjx_data = mjx.put_data(env.task.mj_model, data)
    return mjx_data.replace(
        mocap_pos=jnp.asarray(data.mocap_pos).at[0].set(ref_pos),
        mocap_quat=jnp.asarray(data.mocap_quat),
    )


def set_reference_target(data: mujoco.MjData, ref_pos: np.ndarray) -> None:
    """Set the visible/controller mocap target to a reference point."""
    data.mocap_pos[0] = ref_pos
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]


def sample_axis_target(env: Any, rng: np.random.Generator, axis: str) -> np.ndarray:
    """Sample a target along a selected Cartesian axis around target center."""
    if axis == "all":
        raise ValueError("axis target sampling expects x, y, z, or yz")
    jitter = rng.uniform(-env.target_jitter, env.target_jitter, 3)
    if axis == "yz":
        offset = np.array(
            [
                rng.uniform(-0.025, 0.025),
                rng.choice([-1.0, 1.0])
                * rng.uniform(env.target_radius_min, env.target_radius_max),
                rng.uniform(-env.target_radius_max, env.target_radius_max),
            ]
        )
    else:
        axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
        offset = np.zeros(3)
        offset[axis_idx] = (
            rng.choice([-1.0, 1.0])
            * rng.uniform(env.target_radius_min, env.target_radius_max)
        )
    target = np.asarray(env.target_center) + offset + jitter
    return np.clip(target, np.asarray(env.target_low), np.asarray(env.target_high))


def maybe_override_target(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Optionally replace the environment-sampled target with axis sampling."""
    target_axis = getattr(args, "target_axis", "all")
    if args.target_mode == "random" and target_axis != "all":
        target = sample_axis_target(env, rng, target_axis)
        set_reference_target(data, target)
        mujoco.mj_forward(env.task.mj_model, data)
        return target
    return data.mocap_pos[0].copy()


def flow_ref_pos(
    base_ee: np.ndarray,
    y_ref: np.ndarray,
    ref_idx: int,
    args: argparse.Namespace,
) -> np.ndarray:
    """Return the absolute Flow reference used as the MPPI target."""
    if args.flow_lookahead < 0:
        idx = y_ref.shape[0] - 1
    else:
        idx = min(ref_idx + args.flow_lookahead, y_ref.shape[0] - 1)
    return base_ee + args.ref_scale * y_ref[idx]


def evaluate_episode(
    env: Any,
    ctrl: MPPI,
    jit_optimize: Any,
    infer_flow: Any,
    rng: np.random.Generator,
    jax_rng: jax.Array,
    args: argparse.Namespace,
) -> dict[str, float | int | bool]:
    """Evaluate one Flow/Goal reference plus MPPI tracking episode."""
    data = reset_data(env, rng, args.target_mode == "random")
    true_target = maybe_override_target(env, data, rng, args)
    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )

    y_ref = np.zeros((args.planning_horizon, 3))
    base_ee = data.site_xpos[env.task.eef_site_id].copy()
    ref_idx = 0
    hold_steps = 0
    reached_at = -1
    diverged = False
    min_distance = float("inf")
    path_length = 0.0
    control_delta_sum = 0.0
    previous_ee = data.site_xpos[env.task.eef_site_id].copy()
    initial_distance = float(np.linalg.norm(previous_ee - true_target))
    previous_ctrl = data.ctrl.copy()
    solve_times = []
    flow_calls = 0

    for step in range(args.max_steps):
        mujoco.mj_forward(env.task.mj_model, data)
        current_ee = data.site_xpos[env.task.eef_site_id].copy()
        distance = float(np.linalg.norm(current_ee - true_target))
        min_distance = min(min_distance, distance)

        finite = np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
        if (not finite) or distance > args.divergence_distance:
            diverged = True
            break

        if distance < args.success_radius:
            hold_steps += 1
            if hold_steps >= args.success_hold_steps:
                reached_at = step
                break
        else:
            hold_steps = 0

        if step % args.replan_every == 0:
            if args.reference_source == "goal":
                ref_pos = true_target
                ref_idx = 0
            else:
                obs = jnp.asarray(
                    np.concatenate([current_ee, true_target, true_target - current_ee])
                )
                jax_rng, flow_rng = jax.random.split(jax_rng)
                y_ref = np.asarray(infer_flow(obs, flow_rng))
                base_ee = current_ee.copy()
                ref_idx = 0
                flow_calls += 1
                ref_pos = flow_ref_pos(base_ee, y_ref, ref_idx, args)

            set_reference_target(data, ref_pos)
            mjx_data = put_mjx_data(env, data, ref_pos)
            start = time.perf_counter()
            params, _ = jit_optimize(mjx_data, params)
            jax.block_until_ready(params)
            solve_times.append(time.perf_counter() - start)
        elif args.reference_source == "flow":
            ref_pos = flow_ref_pos(base_ee, y_ref, ref_idx, args)
            set_reference_target(data, ref_pos)
        else:
            set_reference_target(data, true_target)

        action_time = ref_idx * env.task.model.opt.timestep
        action = np.asarray(ctrl.get_action(params, action_time))
        data.ctrl[:] = action
        mujoco.mj_step(env.task.mj_model, data)

        mujoco.mj_forward(env.task.mj_model, data)
        new_ee = data.site_xpos[env.task.eef_site_id].copy()
        path_length += float(np.linalg.norm(new_ee - previous_ee))
        control_delta_sum += float(np.linalg.norm(data.ctrl - previous_ctrl))
        previous_ee = new_ee
        previous_ctrl = data.ctrl.copy()
        ref_idx += 1

    final_distance = float(
        np.linalg.norm(data.site_xpos[env.task.eef_site_id] - true_target)
    )
    return {
        "success": reached_at >= 0,
        "reached_at": reached_at,
        "initial_distance": initial_distance,
        "min_distance": min_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "control_delta_sum": control_delta_sum,
        "mean_solve_time": float(np.mean(solve_times)) if solve_times else 0.0,
        "max_solve_time": float(np.max(solve_times)) if solve_times else 0.0,
        "flow_calls": flow_calls,
        "diverged": diverged,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize per-episode rows."""
    successes = np.asarray([row["success"] for row in rows], dtype=bool)
    diverged = np.asarray([row["diverged"] for row in rows], dtype=bool)
    reached = np.asarray([row["reached_at"] for row in rows if row["success"]])
    return {
        "episodes": float(len(rows)),
        "success_rate": float(np.mean(successes)),
        "divergence_rate": float(np.mean(diverged)),
        "mean_reached_at": float(np.mean(reached)) if len(reached) else float("nan"),
        "mean_min_distance": float(np.mean([row["min_distance"] for row in rows])),
        "mean_final_distance": float(np.mean([row["final_distance"] for row in rows])),
        "mean_path_length": float(np.mean([row["path_length"] for row in rows])),
        "mean_control_delta_sum": float(
            np.mean([row["control_delta_sum"] for row in rows])
        ),
        "mean_solve_time": float(np.mean([row["mean_solve_time"] for row in rows])),
        "max_solve_time": float(np.max([row["max_solve_time"] for row in rows])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Flow/Goal references tracked by robot-specific MPPI."
    )
    parser.add_argument("--robot", choices=["all", *sorted(ROBOTS)], default="all")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/task_space_flow_franka_ur5e.pkl"),
    )
    parser.add_argument(
        "--reference-source",
        choices=["flow", "goal"],
        default="flow",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=3)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument(
        "--target-axis",
        choices=["all", "x", "y", "z", "yz"],
        default="all",
        help="Restrict random targets. yz is useful for lateral/height reaching.",
    )
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--ref-scale", type=float, default=2.0)
    parser.add_argument(
        "--flow-lookahead",
        type=int,
        default=-1,
        help="Flow horizon index offset to track. -1 tracks the final endpoint.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/flow_mppi_tracking_eval.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/flow_mppi_tracking_eval_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Run Flow/Goal reference plus MPPI tracking evaluation."""
    args = parse_args()
    if args.reference_source == "flow":
        checkpoint = load_policy(args.policy)
        infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
    else:
        infer_flow = None

    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]
    all_rows = []
    summaries = []
    for robot in robots:
        env = make_env(robot, args)
        ctrl = make_controller(env, args)
        jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
        np_rng = np.random.default_rng(args.seed)
        jax_rng = jax.random.key(args.seed)
        label = "Flow+MPPI" if args.reference_source == "flow" else "Goal+MPPI"
        print(f"\nEvaluating {robot} {label}", flush=True)
        rows = []
        start = time.perf_counter()
        for episode in range(args.episodes):
            np_rng = np.random.default_rng(args.seed + 1009 * episode)
            jax_rng, episode_rng = jax.random.split(jax_rng)
            row = evaluate_episode(
                env, ctrl, jit_optimize, infer_flow, np_rng, episode_rng, args
            )
            row = {"robot": robot, "episode": episode, **row}
            rows.append(row)
            all_rows.append(row)
            status = "success" if row["success"] else "fail"
            if row["diverged"]:
                status = "diverged"
            print(
                f"{robot} {episode + 1:03d}/{args.episodes:03d} {status}"
                f" min={row['min_distance']:.4f}"
                f" final={row['final_distance']:.4f}"
                f" solve={row['mean_solve_time']:.4f}s",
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
            f"{summary['robot']}: success={summary['success_rate']:.3f}"
            f" final={summary['mean_final_distance']:.4f}"
            f" min={summary['mean_min_distance']:.4f}"
        )
    print(f"\nWrote {args.csv}")
    print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
