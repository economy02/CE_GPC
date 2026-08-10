import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydrax.algs import MPPI

from gpc.envs import FrankaEnv, Lite6Env, UR5eEnv
from gpc.testing import _warm_start_controller_params

ROBOTS = {
    "franka": FrankaEnv,
    "lite6": Lite6Env,
    "ur5e": UR5eEnv,
}


def make_env(robot: str, args: argparse.Namespace) -> Any:
    """Create a random-target reaching environment for one manipulator."""
    env_cls = ROBOTS[robot]
    return env_cls(
        episode_length=args.max_steps + 1,
        planning_horizon=args.planning_horizon,
        random_targets=args.target_mode == "random",
        target_radius_min=args.target_radius_min,
        target_radius_max=args.target_radius_max,
        qpos_noise_scale=args.qpos_noise_scale,
        qvel_noise_scale=args.qvel_noise_scale,
        success_radius=args.success_radius,
        success_hold_steps=args.max_steps + 1,
    )


def make_controller(env: Any, args: argparse.Namespace) -> MPPI:
    """Create the MPPI teacher used by the current research direction."""
    return MPPI(
        env.task,
        num_samples=args.num_samples,
        noise_level=args.noise_level,
        temperature=args.temperature,
        num_randomizations=1,
    )


def scalar(value: jax.Array | np.ndarray | float) -> float:
    """Convert a JAX/NumPy scalar to a Python float."""
    return float(np.asarray(value))


def ee_pos(env: Any, state: Any) -> np.ndarray:
    """Return the current end-effector position as a NumPy vector."""
    return np.asarray(state.data.site_xpos[env.task.eef_site_id], dtype=float)


def target_pos(state: Any) -> np.ndarray:
    """Return the current target position as a NumPy vector."""
    return np.asarray(state.data.mocap_pos[0], dtype=float)


def position_distance(env: Any, state: Any) -> float:
    """Return the end-effector target distance."""
    return scalar(jnp.linalg.norm(env.task._get_position_err(state.data)))


def rollout_best_cost(rollouts: Any) -> float:
    """Return the best trajectory cost from a Hydrax rollout object."""
    costs = jnp.sum(rollouts.costs, axis=1)
    return scalar(jnp.min(costs))


def evaluate_episode_jax(  # noqa: PLR0915 keep metric logic in one compiled body
    env: Any,
    ctrl: MPPI,
    rng: jax.Array,
    args: argparse.Namespace,
) -> dict[str, jax.Array]:
    """Run one MPPI-only reaching episode inside a JAX scan."""
    state = env.init_state(rng)
    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )

    initial_eef_pos = state.data.site_xpos[env.task.eef_site_id]
    initial_distance = jnp.linalg.norm(env.task._get_position_err(state.data))
    target = state.data.mocap_pos[0]
    previous_action = state.data.ctrl

    def _optimize(active_state_params: tuple[Any, Any]) -> tuple[Any, jax.Array]:
        active_state, active_params = active_state_params
        next_params, rollouts = ctrl.optimize(active_state.data, active_params)
        costs = jnp.sum(rollouts.costs, axis=1)
        return next_params, jnp.min(costs)

    def _skip_optimize(active_state_params: tuple[Any, Any]) -> tuple[Any, jax.Array]:
        _, active_params = active_state_params
        return active_params, jnp.nan

    def _step_state(active_state_action: tuple[Any, jax.Array]) -> Any:
        active_state, active_action = active_state_action
        return env.step(active_state, active_action)

    def _keep_state(active_state_action: tuple[Any, jax.Array]) -> Any:
        active_state, _ = active_state_action
        return active_state

    def _scan_fn(carry: tuple, step: jax.Array) -> tuple:
        (
            state,
            params,
            hold_steps,
            reached_at,
            min_distance,
            diverged,
            done,
            path_length,
            control_delta_sum,
            previous_eef_pos,
            previous_action,
            replan_idx,
            best_cost_sum,
            best_cost_count,
            steps_taken,
        ) = carry

        distance = jnp.linalg.norm(env.task._get_position_err(state.data))
        finite = (
            jnp.all(jnp.isfinite(state.data.qpos))
            & jnp.all(jnp.isfinite(state.data.qvel))
            & jnp.isfinite(distance)
        )
        now_diverged = (~finite) | (distance > args.divergence_distance)
        active = (~done) & (~diverged) & (~now_diverged)

        min_distance = jnp.minimum(min_distance, distance)
        hold_steps = jnp.where(
            active & (distance < args.success_radius),
            hold_steps + 1,
            jnp.where(active, 0, hold_steps),
        )
        now_reached = active & (hold_steps >= args.success_hold_steps)
        reached_at = jnp.where((reached_at < 0) & now_reached, step, reached_at)
        done = done | now_reached
        diverged = diverged | now_diverged

        should_replan = active & ((step % args.replan_every) == 0)
        params, best_cost = jax.lax.cond(
            should_replan,
            _optimize,
            _skip_optimize,
            (state, params),
        )
        best_cost_sum = jnp.where(
            should_replan, best_cost_sum + best_cost, best_cost_sum
        )
        best_cost_count = jnp.where(
            should_replan, best_cost_count + 1, best_cost_count
        )

        action_replan_idx = jnp.where(should_replan, 0, replan_idx)
        action_time = action_replan_idx * env.task.model.opt.timestep
        action = ctrl.get_action(params, action_time)

        next_state = jax.lax.cond(
            active,
            _step_state,
            _keep_state,
            (state, action),
        )
        current_eef_pos = next_state.data.site_xpos[env.task.eef_site_id]
        path_length = jnp.where(
            active,
            path_length + jnp.linalg.norm(current_eef_pos - previous_eef_pos),
            path_length,
        )
        control_delta_sum = jnp.where(
            active,
            control_delta_sum + jnp.linalg.norm(action - previous_action),
            control_delta_sum,
        )
        previous_eef_pos = jnp.where(active, current_eef_pos, previous_eef_pos)
        previous_action = jnp.where(active, action, previous_action)
        replan_idx = jnp.where(active, action_replan_idx + 1, replan_idx)
        steps_taken = jnp.where(active, step + 1, steps_taken)

        carry = (
            next_state,
            params,
            hold_steps,
            reached_at,
            min_distance,
            diverged,
            done,
            path_length,
            control_delta_sum,
            previous_eef_pos,
            previous_action,
            replan_idx,
            best_cost_sum,
            best_cost_count,
            steps_taken,
        )
        return carry, None

    init_carry = (
        state,
        params,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(-1, dtype=jnp.int32),
        jnp.array(jnp.inf),
        jnp.array(False),
        jnp.array(False),
        jnp.array(0.0),
        jnp.array(0.0),
        initial_eef_pos,
        previous_action,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(0.0),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(0, dtype=jnp.int32),
    )
    (
        final_state,
        _params,
        _hold_steps,
        reached_at,
        min_distance,
        diverged,
        _done,
        path_length,
        control_delta_sum,
        _previous_eef_pos,
        _previous_action,
        _replan_idx,
        best_cost_sum,
        best_cost_count,
        steps_taken,
    ), _ = jax.lax.scan(_scan_fn, init_carry, jnp.arange(args.max_steps))

    final_distance = jnp.linalg.norm(env.task._get_position_err(final_state.data))
    mean_best_cost = best_cost_sum / jnp.maximum(best_cost_count, 1)
    return {
        "success": reached_at >= 0,
        "reached_at": reached_at,
        "steps_taken": steps_taken,
        "initial_distance": initial_distance,
        "min_distance": min_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "control_delta_sum": control_delta_sum,
        "mean_best_cost": mean_best_cost,
        "num_replans": best_cost_count,
        "diverged": diverged,
        "target_x": target[0],
        "target_y": target[1],
        "target_z": target[2],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-episode metrics into a compact summary."""
    successes = np.asarray([row["success"] for row in rows], dtype=bool)
    diverged = np.asarray([row["diverged"] for row in rows], dtype=bool)
    reached = np.asarray(
        [row["reached_at"] for row in rows if row["success"]], dtype=float
    )
    return {
        "episodes": float(len(rows)),
        "success_rate": float(np.mean(successes)),
        "divergence_rate": float(np.mean(diverged)),
        "mean_reached_at": (
            float(np.mean(reached)) if len(reached) else float("nan")
        ),
        "mean_initial_distance": float(
            np.mean([row["initial_distance"] for row in rows])
        ),
        "mean_min_distance": float(
            np.mean([row["min_distance"] for row in rows])
        ),
        "mean_final_distance": float(
            np.mean([row["final_distance"] for row in rows])
        ),
        "mean_path_length": float(
            np.mean([row["path_length"] for row in rows])
        ),
        "mean_control_delta_sum": float(
            np.mean([row["control_delta_sum"] for row in rows])
        ),
        "mean_best_cost": float(
            np.mean([row["mean_best_cost"] for row in rows])
        ),
        "mean_solve_time": float(
            np.mean([row["mean_solve_time"] for row in rows])
        ),
        "max_solve_time": float(
            np.max([row["max_solve_time"] for row in rows])
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-episode metrics to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    """Convert NaN floats into JSON null values."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write summary metrics to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(json_safe(data), f, indent=2, sort_keys=True, allow_nan=False)


def evaluate_robot(
    robot: str, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one robot and return per-episode rows plus summary."""
    env = make_env(robot, args)
    ctrl = make_controller(env, args)

    def _evaluate_batch(rngs: jax.Array) -> dict[str, jax.Array]:
        return jax.vmap(evaluate_episode_jax, in_axes=(None, None, 0, None))(
            env, ctrl, rngs, args
        )

    jit_evaluate_batch = jax.jit(_evaluate_batch)

    rng = jax.random.key(args.seed)
    rows = []
    print(f"\nEvaluating {robot} with MPPI", flush=True)

    batch_size = min(args.batch_episodes, args.episodes)
    num_batches = int(np.ceil(args.episodes / batch_size))
    total_replans = 0
    max_batch_solve_time = 0.0

    for batch in range(num_batches):
        start_episode = batch * batch_size
        end_episode = min(start_episode + batch_size, args.episodes)
        active_batch_size = end_episode - start_episode
        rng, batch_rng = jax.random.split(rng)
        batch_rngs = jax.random.split(batch_rng, batch_size)

        print(
            f"{robot} episodes {start_episode + 1:03d}-{end_episode:03d}"
            f"/{args.episodes:03d} starting",
            flush=True,
        )

        batch_start = time.perf_counter()
        batch_metrics = jit_evaluate_batch(batch_rngs)
        jax.block_until_ready(batch_metrics["final_distance"])
        batch_time = time.perf_counter() - batch_start

        batch_metrics = jax.tree.map(lambda x: np.asarray(x), batch_metrics)
        batch_replans = int(
            np.sum(batch_metrics["num_replans"][:active_batch_size])
        )
        total_replans += batch_replans
        mean_solve_time = batch_time / max(batch_replans, 1)
        max_batch_solve_time = max(max_batch_solve_time, mean_solve_time)

        for local_idx in range(active_batch_size):
            episode = start_episode + local_idx
            row = {
                "robot": robot,
                "episode": episode,
                "success": bool(batch_metrics["success"][local_idx]),
                "reached_at": int(batch_metrics["reached_at"][local_idx]),
                "steps_taken": int(batch_metrics["steps_taken"][local_idx]),
                "initial_distance": float(
                    batch_metrics["initial_distance"][local_idx]
                ),
                "min_distance": float(batch_metrics["min_distance"][local_idx]),
                "final_distance": float(
                    batch_metrics["final_distance"][local_idx]
                ),
                "path_length": float(batch_metrics["path_length"][local_idx]),
                "control_delta_sum": float(
                    batch_metrics["control_delta_sum"][local_idx]
                ),
                "mean_best_cost": float(
                    batch_metrics["mean_best_cost"][local_idx]
                ),
                "mean_solve_time": mean_solve_time,
                "max_solve_time": mean_solve_time,
                "diverged": bool(batch_metrics["diverged"][local_idx]),
                "target_x": float(batch_metrics["target_x"][local_idx]),
                "target_y": float(batch_metrics["target_y"][local_idx]),
                "target_z": float(batch_metrics["target_z"][local_idx]),
            }
            rows.append(row)

        recent = rows[-active_batch_size:]
        success_rate = np.mean([row["success"] for row in recent])
        min_distance = np.mean([row["min_distance"] for row in recent])
        final_distance = np.mean([row["final_distance"] for row in recent])
        print(
            f"{robot} episodes {start_episode + 1:03d}-{end_episode:03d}"
            f" done in {batch_time:.2f}s"
            f" success={100 * success_rate:.1f}%"
            f" min={min_distance:.4f}"
            f" final={final_distance:.4f}"
            f" solve~={mean_solve_time:.4f}s/replan",
            flush=True,
        )

    summary = summarize(rows)
    summary = {
        "robot": robot,
        **summary,
        "total_replans": float(total_replans),
        "max_batch_solve_time": max_batch_solve_time,
    }
    return rows, summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate pure MPPI teacher quality for manipulator reaching."
        )
    )
    parser.add_argument(
        "--robot",
        choices=["all", *sorted(ROBOTS)],
        default="all",
        help="Robot to evaluate.",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=10)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--planning-horizon", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument(
        "--target-mode",
        choices=["fixed", "random"],
        default="random",
        help="Use fixed env target or per-episode random target.",
    )
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument(
        "--replan-every",
        type=int,
        default=5,
        help="Run MPPI optimization every N simulator steps.",
    )
    parser.add_argument(
        "--batch-episodes",
        type=int,
        default=8,
        help="Number of episodes to evaluate in one vmapped/JIT batch.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print per-step progress every N steps. Use 0 to disable.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/teacher_mppi_eval.csv"),
        help="Per-episode CSV output path.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/teacher_mppi_eval_summary.json"),
        help="Summary JSON output path.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the teacher evaluation harness."""
    args = parse_args()
    if args.replan_every < 1:
        raise ValueError("--replan-every must be at least 1")
    if args.batch_episodes < 1:
        raise ValueError("--batch-episodes must be at least 1")
    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]

    all_rows = []
    summaries = []
    for robot in robots:
        rows, summary = evaluate_robot(robot, args)
        all_rows.extend(rows)
        summaries.append(summary)

    print("\nSummary", flush=True)
    for summary in summaries:
        print(
            f"{summary['robot']}:"
            f" success_rate={summary['success_rate']:.3f}"
            f" mean_final_distance={summary['mean_final_distance']:.4f}"
            f" mean_reached_at={summary['mean_reached_at']:.2f}"
            f" mean_solve_time={summary['mean_solve_time']:.4f}s"
            ,
            flush=True,
        )

    if all_rows:
        write_csv(args.csv, all_rows)
        write_json(args.json, {"summaries": summaries})
        print(f"\nWrote {args.csv}", flush=True)
        print(f"Wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
