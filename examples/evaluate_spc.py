import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydrax.algs import PredictiveSampling

from gpc.envs import FrankaEnv, Lite6Env, UR5eEnv
from gpc.testing import _warm_start_controller_params


ROBOTS = {
    "franka": FrankaEnv,
    "lite6": Lite6Env,
    "ur5e": UR5eEnv,
}


def make_env(args: argparse.Namespace):
    """Create a random-target reaching environment for one robot."""
    env_cls = ROBOTS[args.robot]
    return env_cls(
        episode_length=args.max_steps + 1,
        planning_horizon=args.planning_horizon,
        random_targets=True,
        target_radius_min=args.target_radius_min,
        target_radius_max=args.target_radius_max,
        qpos_noise_scale=args.qpos_noise_scale,
        qvel_noise_scale=args.qvel_noise_scale,
        success_radius=args.success_radius,
        success_hold_steps=args.max_steps + 1,
    )


def evaluate_episode(
    env,
    ctrl: PredictiveSampling,
    rng: jax.Array,
    max_steps: int,
    success_radius: float,
    success_hold_steps: int,
    divergence_distance: float,
) -> dict[str, float | int | bool]:
    """Run one SPC-only reaching episode and return scalar metrics."""
    state = env.init_state(rng)
    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )

    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
    params, _ = jit_optimize(state.data, params)
    params, _ = jit_optimize(state.data, params)

    hold_steps = 0
    reached_at = -1
    min_distance = float("inf")
    diverged = False
    path_length = 0.0
    previous_eef_pos = np.array(
        state.data.site_xpos[env.task.eef_site_id], dtype=float
    )

    for step in range(max_steps):
        position_err = env.task._get_position_err(state.data)
        distance = float(jnp.linalg.norm(position_err))
        min_distance = min(min_distance, distance)

        finite = bool(
            jnp.all(jnp.isfinite(state.data.qpos))
            & jnp.all(jnp.isfinite(state.data.qvel))
            & jnp.isfinite(distance)
        )
        if (not finite) or distance > divergence_distance:
            diverged = True
            break

        if distance < success_radius:
            hold_steps += 1
            if hold_steps >= success_hold_steps:
                reached_at = step
                break
        else:
            hold_steps = 0

        params, _ = jit_optimize(state.data, params)
        action = ctrl.get_action(params, 0.0)
        state = env.step(state, action)

        eef_pos = np.array(state.data.site_xpos[env.task.eef_site_id], dtype=float)
        path_length += float(np.linalg.norm(eef_pos - previous_eef_pos))
        previous_eef_pos = eef_pos

    final_distance = float(jnp.linalg.norm(env.task._get_position_err(state.data)))
    return {
        "success": reached_at >= 0,
        "reached_at": reached_at,
        "min_distance": min_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "diverged": diverged,
    }


def summarize(rows: list[dict[str, float | int | bool]]) -> dict[str, float]:
    """Aggregate episode metrics into a compact summary."""
    successes = np.array([row["success"] for row in rows], dtype=bool)
    diverged = np.array([row["diverged"] for row in rows], dtype=bool)
    reached = np.array(
        [row["reached_at"] for row in rows if row["success"]], dtype=float
    )
    return {
        "episodes": float(len(rows)),
        "success_rate": float(np.mean(successes)),
        "divergence_rate": float(np.mean(diverged)),
        "mean_reached_at": float(np.mean(reached)) if len(reached) else float("nan"),
        "mean_min_distance": float(np.mean([row["min_distance"] for row in rows])),
        "mean_final_distance": float(
            np.mean([row["final_distance"] for row in rows])
        ),
        "mean_path_length": float(np.mean([row["path_length"] for row in rows])),
    }


def write_csv(path: Path, rows: list[dict[str, float | int | bool]]) -> None:
    """Write per-episode metrics to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate plain sampling-based predictive control."
    )
    parser.add_argument("robot", choices=sorted(ROBOTS))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=10)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--planning-horizon", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--target-radius-min", type=float, default=0.12)
    parser.add_argument("--target-radius-max", type=float, default=0.22)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.12)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    env = make_env(args)
    ctrl = PredictiveSampling(
        env.task, num_samples=args.num_samples, noise_level=args.noise_level
    )

    rng = jax.random.key(args.seed)
    rows = []
    for episode in range(args.episodes):
        rng, episode_rng = jax.random.split(rng)
        row = evaluate_episode(
            env,
            ctrl,
            episode_rng,
            args.max_steps,
            args.success_radius,
            args.success_hold_steps,
            args.divergence_distance,
        )
        row = {"episode": episode, **row}
        rows.append(row)
        status = "success" if row["success"] else "fail"
        if row["diverged"]:
            status = "diverged"
        print(
            f"{episode + 1:03d}/{args.episodes:03d} {status}"
            f" min={row['min_distance']:.4f}"
            f" final={row['final_distance']:.4f}"
            f" reached_at={row['reached_at']}"
        )

    summary = summarize(rows)
    print("\nSummary")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")

    if args.csv is not None:
        write_csv(args.csv, rows)
        print(f"\nWrote {args.csv}")
