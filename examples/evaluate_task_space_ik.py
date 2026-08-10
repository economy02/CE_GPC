import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cloudpickle
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from gpc.envs import FrankaEnv, Lite6Env, UR5eEnv


ROBOTS = {
    "franka": FrankaEnv,
    "lite6": Lite6Env,
    "ur5e": UR5eEnv,
}


def load_policy(path: Path) -> dict[str, Any]:
    """Load a task-space Flow checkpoint."""
    with path.open("rb") as f:
        return cloudpickle.load(f)


def make_env(robot: str, args: argparse.Namespace) -> Any:
    """Create a deterministic/random reaching environment."""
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
        success_hold_steps=args.success_hold_steps,
    )


def sample_target_np(env: Any, rng: np.random.Generator) -> np.ndarray:
    """Sample a target using the same directional workspace idea as the env."""
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    direction = directions[rng.integers(0, len(directions))]
    radius = rng.uniform(env.target_radius_min, env.target_radius_max)
    jitter = rng.uniform(-env.target_jitter, env.target_jitter, 3)
    target = np.asarray(env.target_center) + radius * direction + jitter
    return np.clip(target, np.asarray(env.target_low), np.asarray(env.target_high))


def reset_data(env: Any, rng: np.random.Generator, random_target: bool) -> mujoco.MjData:
    """Reset MuJoCo data to a home-centered reaching state."""
    model = env.task.mj_model
    data = mujoco.MjData(model)
    qpos = np.asarray(env.task.home_qpos, dtype=float).copy()
    ctrl = np.asarray(env.task.home_ctrl, dtype=float).copy()
    if env.task.model.nu < qpos.shape[0]:
        qpos[: env.task.model.nu] += rng.uniform(
            -env.qpos_noise_scale, env.qpos_noise_scale, env.task.model.nu
        )
    else:
        qpos += rng.uniform(-env.qpos_noise_scale, env.qpos_noise_scale, qpos.shape)
    data.qpos[:] = qpos
    data.qvel[:] = rng.uniform(
        -env.qvel_noise_scale, env.qvel_noise_scale, model.nv
    )
    data.ctrl[:] = ctrl
    if random_target:
        target = sample_target_np(env, rng)
    else:
        target = np.asarray(env.target_pos)
    data.mocap_pos[0] = target
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    return data


def make_flow_fn(checkpoint: dict[str, Any], horizon: int) -> Any:
    """Create a JIT Flow inference function."""
    model = checkpoint["model"]
    stats = checkpoint["stats"]
    checkpoint_horizon = int(stats.get("horizon", horizon))
    if horizon != checkpoint_horizon:
        raise ValueError(
            "Flow checkpoint horizon mismatch: "
            f"checkpoint horizon={checkpoint_horizon}, requested horizon={horizon}. "
            "Use the same --planning-horizon as training, or retrain the Flow model."
        )
    obs_mean = jnp.asarray(stats["obs_mean"])
    obs_std = jnp.asarray(stats["obs_std"])
    y_scale = float(stats["y_scale"])
    inference_dt = float(stats["inference_dt"])

    @jax.jit
    def infer(obs: jax.Array, rng: jax.Array) -> jax.Array:
        norm_obs = (obs - obs_mean) / obs_std
        y = jax.random.normal(rng, (1, horizon, 3))

        def _step(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y, t = carry
            batch_t = jnp.full((1, 1), t)
            y = y + inference_dt * model(y, norm_obs[None, :], batch_t)
            return jnp.clip(y, -1.5, 1.5), t + inference_dt

        y, _ = jax.lax.while_loop(
            lambda carry: carry[1] < 1.0,
            _step,
            (y, jnp.array(0.0)),
        )
        return y[0] * y_scale

    return infer


def clip_ctrl(model: mujoco.MjModel, ctrl: np.ndarray) -> np.ndarray:
    """Clip controls to actuator ranges."""
    return np.clip(ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])


def dls_ctrl(
    env: Any,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    damping: float,
    max_dq: float,
    gain: float,
) -> np.ndarray:
    """Compute a joint-position control command with damped least-squares IK."""
    model = env.task.mj_model
    mujoco.mj_forward(model, data)
    current = data.site_xpos[env.task.eef_site_id].copy()
    delta = gain * (target_pos - current)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, env.task.eef_site_id)
    J = jacp[:, : model.nu]
    A = J @ J.T + (damping**2) * np.eye(3)
    dq = J.T @ np.linalg.solve(A, delta)
    dq = np.clip(dq, -max_dq, max_dq)

    ctrl = data.ctrl.copy()
    ctrl[: model.nu] = data.qpos[: model.nu] + dq
    if ctrl.shape[0] > model.nu:
        ctrl[model.nu :] = np.asarray(env.task.home_ctrl)[model.nu :]
    return clip_ctrl(model, ctrl)


def evaluate_episode(
    env: Any,
    infer_flow: Any,
    rng: np.random.Generator,
    jax_rng: jax.Array,
    args: argparse.Namespace,
) -> dict[str, float | int | bool]:
    """Run one Flow+IK episode and return metrics."""
    data = reset_data(env, rng, args.target_mode == "random")
    target = data.mocap_pos[0].copy()
    initial_distance = float(
        np.linalg.norm(data.site_xpos[env.task.eef_site_id] - target)
    )
    min_distance = initial_distance
    path_length = 0.0
    ctrl_delta_sum = 0.0
    previous_ee = data.site_xpos[env.task.eef_site_id].copy()
    previous_ctrl = data.ctrl.copy()
    hold_steps = 0
    reached_at = -1
    diverged = False
    flow_calls = 0
    y_ref = np.zeros((args.planning_horizon, 3))
    base_ee = data.site_xpos[env.task.eef_site_id].copy()
    ref_idx = 0

    for step in range(args.max_steps):
        mujoco.mj_forward(env.task.mj_model, data)
        current_ee = data.site_xpos[env.task.eef_site_id].copy()
        distance = float(np.linalg.norm(current_ee - target))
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

        if args.reference_source == "goal":
            ref_pos = target
        elif step % args.replan_every == 0:
            obs = jnp.asarray(np.concatenate([current_ee, target, target - current_ee]))
            jax_rng, flow_rng = jax.random.split(jax_rng)
            y_ref = np.asarray(infer_flow(obs, flow_rng))
            base_ee = current_ee.copy()
            ref_idx = 0
            flow_calls += 1
            ref_step = min(ref_idx, y_ref.shape[0] - 1)
            ref_pos = base_ee + args.ref_scale * y_ref[ref_step]
        else:
            ref_step = min(ref_idx, y_ref.shape[0] - 1)
            ref_pos = base_ee + args.ref_scale * y_ref[ref_step]
        action = dls_ctrl(
            env,
            data,
            ref_pos,
            args.damping,
            args.max_dq,
            args.ik_gain,
        )
        data.ctrl[:] = action
        mujoco.mj_step(env.task.mj_model, data)

        mujoco.mj_forward(env.task.mj_model, data)
        new_ee = data.site_xpos[env.task.eef_site_id].copy()
        path_length += float(np.linalg.norm(new_ee - previous_ee))
        ctrl_delta_sum += float(np.linalg.norm(data.ctrl - previous_ctrl))
        previous_ee = new_ee
        previous_ctrl = data.ctrl.copy()
        ref_idx += 1

    final_distance = float(
        np.linalg.norm(data.site_xpos[env.task.eef_site_id] - target)
    )
    return {
        "success": reached_at >= 0,
        "reached_at": reached_at,
        "initial_distance": initial_distance,
        "min_distance": min_distance,
        "final_distance": final_distance,
        "path_length": path_length,
        "control_delta_sum": ctrl_delta_sum,
        "diverged": diverged,
        "flow_calls": flow_calls,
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
        "mean_initial_distance": float(np.mean([row["initial_distance"] for row in rows])),
        "mean_min_distance": float(np.mean([row["min_distance"] for row in rows])),
        "mean_final_distance": float(np.mean([row["final_distance"] for row in rows])),
        "mean_path_length": float(np.mean([row["path_length"] for row in rows])),
        "mean_control_delta_sum": float(
            np.mean([row["control_delta_sum"] for row in rows])
        ),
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
        description="Evaluate task-space Flow references executed by DLS IK."
    )
    parser.add_argument("--robot", choices=["all", *sorted(ROBOTS)], default="all")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/task_space_flow_franka_ur5e.pkl"),
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=3)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--damping", type=float, default=0.08)
    parser.add_argument("--max-dq", type=float, default=0.03)
    parser.add_argument("--ik-gain", type=float, default=1.0)
    parser.add_argument("--ref-scale", type=float, default=1.0)
    parser.add_argument(
        "--reference-source",
        choices=["flow", "goal"],
        default="flow",
        help="Use Flow-generated references or direct target references.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/task_space_ik_eval.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/task_space_ik_eval_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Run Flow+IK evaluation."""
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
        np_rng = np.random.default_rng(args.seed)
        jax_rng = jax.random.key(args.seed)
        label = "Flow+IK" if args.reference_source == "flow" else "Goal+IK"
        print(f"\nEvaluating {robot} {label}", flush=True)
        rows = []
        start = time.perf_counter()
        for episode in range(args.episodes):
            np_rng = np.random.default_rng(args.seed + 1009 * episode)
            jax_rng, episode_rng = jax.random.split(jax_rng)
            row = evaluate_episode(env, infer_flow, np_rng, episode_rng, args)
            row = {"robot": robot, "episode": episode, **row}
            rows.append(row)
            all_rows.append(row)
            status = "success" if row["success"] else "fail"
            if row["diverged"]:
                status = "diverged"
            print(
                f"{robot} {episode + 1:03d}/{args.episodes:03d} {status}"
                f" min={row['min_distance']:.4f}"
                f" final={row['final_distance']:.4f}",
                flush=True,
            )
        summary = {"robot": robot, **summarize(rows), "elapsed_sec": time.perf_counter() - start}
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
