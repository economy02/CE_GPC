import argparse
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
    "franka": (0, FrankaEnv),
    "lite6": (1, Lite6Env),
    "ur5e": (2, UR5eEnv),
}


def make_env(robot: str, args: argparse.Namespace) -> Any:
    """Create one manipulator reaching environment."""
    _, env_cls = ROBOTS[robot]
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
    """Create the MPPI teacher used for dataset collection."""
    return MPPI(
        env.task,
        num_samples=args.num_samples,
        noise_level=args.noise_level,
        temperature=args.temperature,
        num_randomizations=1,
    )


def collect_episode_jax(
    env: Any,
    ctrl: MPPI,
    rng: jax.Array,
    args: argparse.Namespace,
) -> dict[str, jax.Array]:
    """Collect fixed-size candidate samples from one episode."""
    state = env.init_state(rng)
    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )

    max_replans = (args.max_steps + args.replan_every - 1) // args.replan_every

    obs = jnp.zeros((max_replans, 9))
    y = jnp.zeros((max_replans, args.planning_horizon, 3))
    ee_pos = jnp.zeros((max_replans, args.planning_horizon, 3))
    goal = jnp.zeros((max_replans, 3))
    cost = jnp.zeros((max_replans,))
    valid = jnp.zeros((max_replans,), dtype=bool)
    start_distance = jnp.zeros((max_replans,))
    best_final_distance = jnp.zeros((max_replans,))

    def _optimize(active_state_params: tuple[Any, Any]) -> tuple:
        active_state, active_params = active_state_params
        next_params, rollouts = ctrl.optimize(active_state.data, active_params)
        costs = jnp.sum(rollouts.costs, axis=1)
        best_idx = jnp.argmin(costs)
        return (
            next_params,
            rollouts.trace_sites[best_idx, 1:, 0, :],
            costs[best_idx],
        )

    def _skip_optimize(active_state_params: tuple[Any, Any]) -> tuple:
        _, active_params = active_state_params
        return (
            active_params,
            jnp.zeros((args.planning_horizon, 3)),
            jnp.array(0.0),
        )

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
            diverged,
            done,
            replan_idx,
            sample_idx,
            obs,
            y,
            ee_pos,
            goal,
            cost,
            valid,
            start_distance,
            best_final_distance,
        ) = carry

        current_ee = state.data.site_xpos[env.task.eef_site_id]
        current_goal = state.data.mocap_pos[0]
        distance = jnp.linalg.norm(current_ee - current_goal)
        finite = (
            jnp.all(jnp.isfinite(state.data.qpos))
            & jnp.all(jnp.isfinite(state.data.qvel))
            & jnp.isfinite(distance)
        )
        now_diverged = (~finite) | (distance > args.divergence_distance)
        active = (~done) & (~diverged) & (~now_diverged)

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
        params, best_ee_pos, best_cost = jax.lax.cond(
            should_replan,
            _optimize,
            _skip_optimize,
            (state, params),
        )

        sample_obs = jnp.concatenate(
            [current_ee, current_goal, current_goal - current_ee]
        )
        sample_y = best_ee_pos - current_ee[None, :]
        obs = obs.at[sample_idx].set(
            jnp.where(should_replan, sample_obs, obs[sample_idx])
        )
        y = y.at[sample_idx].set(
            jnp.where(should_replan, sample_y, y[sample_idx])
        )
        ee_pos = ee_pos.at[sample_idx].set(
            jnp.where(should_replan, best_ee_pos, ee_pos[sample_idx])
        )
        goal = goal.at[sample_idx].set(
            jnp.where(should_replan, current_goal, goal[sample_idx])
        )
        cost = cost.at[sample_idx].set(
            jnp.where(should_replan, best_cost, cost[sample_idx])
        )
        valid = valid.at[sample_idx].set(
            jnp.where(should_replan, True, valid[sample_idx])
        )
        start_distance = start_distance.at[sample_idx].set(
            jnp.where(should_replan, distance, start_distance[sample_idx])
        )
        best_final_distance = best_final_distance.at[sample_idx].set(
            jnp.where(
                should_replan,
                jnp.linalg.norm(best_ee_pos[-1] - current_goal),
                best_final_distance[sample_idx],
            )
        )
        sample_idx = jnp.where(should_replan, sample_idx + 1, sample_idx)

        action_replan_idx = jnp.where(should_replan, 0, replan_idx)
        action_time = action_replan_idx * env.task.model.opt.timestep
        action = ctrl.get_action(params, action_time)
        next_state = jax.lax.cond(
            active,
            _step_state,
            _keep_state,
            (state, action),
        )
        replan_idx = jnp.where(active, action_replan_idx + 1, replan_idx)

        carry = (
            next_state,
            params,
            hold_steps,
            reached_at,
            diverged,
            done,
            replan_idx,
            sample_idx,
            obs,
            y,
            ee_pos,
            goal,
            cost,
            valid,
            start_distance,
            best_final_distance,
        )
        return carry, None

    init_carry = (
        state,
        params,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(-1, dtype=jnp.int32),
        jnp.array(False),
        jnp.array(False),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(0, dtype=jnp.int32),
        obs,
        y,
        ee_pos,
        goal,
        cost,
        valid,
        start_distance,
        best_final_distance,
    )
    (
        final_state,
        _params,
        _hold_steps,
        reached_at,
        diverged,
        _done,
        _replan_idx,
        sample_count,
        obs,
        y,
        ee_pos,
        goal,
        cost,
        valid,
        start_distance,
        best_final_distance,
    ), _ = jax.lax.scan(_scan_fn, init_carry, jnp.arange(args.max_steps))

    final_distance = jnp.linalg.norm(env.task._get_position_err(final_state.data))
    return {
        "obs": obs,
        "y": y,
        "ee_pos": ee_pos,
        "goal": goal,
        "cost": cost,
        "valid": valid,
        "start_distance": start_distance,
        "best_final_distance": best_final_distance,
        "episode_success": reached_at >= 0,
        "episode_final_distance": final_distance,
        "episode_diverged": diverged,
        "sample_count": sample_count,
    }


def collect_robot(robot: str, args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collect a task-space dataset for one robot."""
    robot_id, _ = ROBOTS[robot]
    env = make_env(robot, args)
    ctrl = make_controller(env, args)

    def _collect_batch(rngs: jax.Array) -> dict[str, jax.Array]:
        return jax.vmap(collect_episode_jax, in_axes=(None, None, 0, None))(
            env, ctrl, rngs, args
        )

    jit_collect_batch = jax.jit(_collect_batch)
    rng = jax.random.key(args.seed)
    batch_size = min(args.batch_episodes, args.episodes)
    num_batches = int(np.ceil(args.episodes / batch_size))

    chunks: dict[str, list[np.ndarray]] = {
        "obs": [],
        "y": [],
        "ee_pos": [],
        "goal": [],
        "cost": [],
        "start_distance": [],
        "best_final_distance": [],
        "episode_success": [],
        "episode_final_distance": [],
        "episode_diverged": [],
    }

    print(f"\nCollecting {robot} task-space dataset", flush=True)
    total_time = 0.0
    for batch in range(num_batches):
        start_episode = batch * batch_size
        end_episode = min(start_episode + batch_size, args.episodes)
        active_batch_size = end_episode - start_episode
        rng, batch_rng = jax.random.split(rng)
        batch_rngs = jax.random.split(batch_rng, batch_size)

        print(
            f"{robot} episodes {start_episode + 1:03d}-{end_episode:03d}"
            f"/{args.episodes:03d} collecting",
            flush=True,
        )
        start = time.perf_counter()
        metrics = jit_collect_batch(batch_rngs)
        jax.block_until_ready(metrics["y"])
        elapsed = time.perf_counter() - start
        total_time += elapsed

        metrics = jax.tree.map(lambda x: np.asarray(x), metrics)
        valid = metrics["valid"][:active_batch_size]
        for key in (
            "obs",
            "y",
            "ee_pos",
            "goal",
            "cost",
            "start_distance",
            "best_final_distance",
        ):
            chunks[key].append(metrics[key][:active_batch_size][valid])

        sample_episode_success = np.repeat(
            metrics["episode_success"][:active_batch_size, None],
            valid.shape[1],
            axis=1,
        )
        sample_episode_final_distance = np.repeat(
            metrics["episode_final_distance"][:active_batch_size, None],
            valid.shape[1],
            axis=1,
        )
        sample_episode_diverged = np.repeat(
            metrics["episode_diverged"][:active_batch_size, None],
            valid.shape[1],
            axis=1,
        )
        chunks["episode_success"].append(sample_episode_success[valid])
        chunks["episode_final_distance"].append(sample_episode_final_distance[valid])
        chunks["episode_diverged"].append(sample_episode_diverged[valid])

        batch_samples = int(np.sum(valid))
        batch_success = float(
            np.mean(metrics["episode_success"][:active_batch_size])
        )
        print(
            f"{robot} episodes {start_episode + 1:03d}-{end_episode:03d}"
            f" done in {elapsed:.2f}s"
            f" samples={batch_samples}"
            f" episode_success={100 * batch_success:.1f}%",
            flush=True,
        )

    arrays = {key: np.concatenate(value, axis=0) for key, value in chunks.items()}
    n = arrays["obs"].shape[0]
    arrays["robot_id"] = np.full((n,), robot_id, dtype=np.int32)
    arrays["robot_name"] = np.full((n,), robot)
    arrays["success"] = arrays["episode_success"].astype(bool)

    summary = {
        "robot": robot,
        "episodes": args.episodes,
        "samples": int(n),
        "episode_success_rate": float(np.mean(arrays["episode_success"])),
        "mean_episode_final_distance": float(
            np.mean(arrays["episode_final_distance"])
        ),
        "mean_start_distance": float(np.mean(arrays["start_distance"])),
        "mean_best_final_distance": float(np.mean(arrays["best_final_distance"])),
        "mean_cost": float(np.mean(arrays["cost"])),
        "elapsed_sec": total_time,
    }
    return arrays, summary


def save_npz(path: Path, arrays: dict[str, np.ndarray], summaries: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Save the collected dataset plus lightweight metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arg_values = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    meta = {
        "schema": {
            "obs": "[N, 9] = current_ee, goal, goal-current_ee",
            "y": "[N, H, 3] = future_ee - current_ee",
            "ee_pos": "[N, H, 3] absolute best-rollout EE positions",
            "goal": "[N, 3] absolute target position",
            "robot_id": "franka=0, lite6=1, ur5e=2",
        },
        "args": arg_values,
        "summaries": summaries,
    }
    serializable_meta = json.dumps(meta, sort_keys=True)
    np.savez_compressed(path, **arrays, metadata=np.array(serializable_meta))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect common task-space trajectories from MPPI teachers."
    )
    parser.add_argument(
        "--robot",
        choices=["all", *sorted(ROBOTS)],
        default="all",
        help="Robot to collect from.",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--batch-episodes", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=3)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument(
        "--target-mode",
        choices=["fixed", "random"],
        default="random",
    )
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset.npz"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Collect and save a task-space MPPI teacher dataset."""
    args = parse_args()
    if args.replan_every < 1:
        raise ValueError("--replan-every must be at least 1")
    if args.batch_episodes < 1:
        raise ValueError("--batch-episodes must be at least 1")

    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]
    all_arrays: dict[str, list[np.ndarray]] = {}
    summaries = []
    for robot in robots:
        arrays, summary = collect_robot(robot, args)
        summaries.append(summary)
        for key, value in arrays.items():
            all_arrays.setdefault(key, []).append(value)

    merged = {
        key: np.concatenate(value, axis=0)
        for key, value in all_arrays.items()
    }
    save_npz(args.output, merged, summaries, args)

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w") as f:
        json.dump({"summaries": summaries}, f, indent=2, sort_keys=True)

    print("\nDataset summary")
    for summary in summaries:
        print(
            f"{summary['robot']}: samples={summary['samples']} "
            f"episode_success={summary['episode_success_rate']:.3f} "
            f"best_final={summary['mean_best_final_distance']:.4f} "
            f"episode_final={summary['mean_episode_final_distance']:.4f}"
        )
    print(f"\nWrote {args.output}")
    print(f"Wrote {args.summary_json}")


if __name__ == "__main__":
    main()
