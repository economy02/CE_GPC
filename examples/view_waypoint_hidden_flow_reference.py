import argparse
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from evaluate_flow_mppi_tracking import sample_axis_target, set_reference_target
from evaluate_task_space_ik import ROBOTS, load_policy, make_env, make_flow_fn, reset_data


def add_sphere(
    scene: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    """Add one marker sphere to the viewer user scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        pos,
        np.eye(3).reshape(-1),
        rgba,
    )
    scene.ngeom += 1


def sample_goal(
    env: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Sample a final goal only."""
    if args.target_mode == "random" and args.target_axis != "all":
        return sample_axis_target(env, rng, args.target_axis)
    if args.target_mode == "random":
        return np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    return np.asarray(env.target_pos)


def update_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    implicit_waypoint: np.ndarray,
    goal: np.ndarray,
    y_ref: np.ndarray,
    ref_scale: float,
) -> None:
    """Draw current EE, implicit waypoint, goal, and Flow references."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.011, np.array([0.1, 0.4, 1.0, 0.95]))
    add_sphere(scene, implicit_waypoint, 0.015, np.array([1.0, 0.82, 0.08, 0.95]))
    add_sphere(scene, goal, 0.016, np.array([1.0, 0.12, 0.08, 0.95]))
    for i, delta in enumerate(y_ref):
        alpha = 0.25 + 0.65 * (i + 1) / y_ref.shape[0]
        radius = 0.005 + 0.003 * (i + 1) / y_ref.shape[0]
        add_sphere(
            scene,
            current_ee + ref_scale * delta,
            radius,
            np.array([0.1, 0.85, 0.3, alpha]),
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View goal-conditioned Flow learned from hidden-waypoint data."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/phase2_waypoint_hidden_flow_franka_above.pkl"),
    )
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-axis", choices=["all", "x", "y", "z", "yz"], default="yz")
    parser.add_argument("--target-radius-min", type=float, default=0.08)
    parser.add_argument("--target-radius-max", type=float, default=0.12)
    parser.add_argument("--above-height", type=float, default=0.08)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.0)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.0)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--ref-scale", type=float, default=1.0)
    parser.add_argument("--retarget-sec", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Launch hidden-waypoint Flow-only viewer."""
    args = parse_args()
    env = make_env(args.robot, args)
    checkpoint = load_policy(args.policy)
    infer_flow = make_flow_fn(checkpoint, args.planning_horizon)

    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)
    data = reset_data(env, rng, args.target_mode == "random")
    mujoco.mj_forward(env.task.mj_model, data)
    goal = sample_goal(env, rng, args)
    implicit_waypoint = goal + np.array([0.0, 0.0, args.above_height])
    set_reference_target(data, goal)
    last_retarget = 0.0
    y_ref = np.zeros((args.planning_horizon, 3))

    print(
        f"Viewing hidden-waypoint Flow references for {args.robot} | "
        "blue=EE, yellow=implicit waypoint, red=goal, green=Flow"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            now = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()

            if now - last_retarget >= args.retarget_sec:
                goal = sample_goal(env, rng, args)
                implicit_waypoint = goal + np.array([0.0, 0.0, args.above_height])
                implicit_waypoint = np.clip(
                    implicit_waypoint,
                    np.asarray(env.target_low),
                    np.asarray(env.target_high),
                )
                set_reference_target(data, goal)
                obs = jnp.asarray(np.concatenate([current_ee, goal, goal - current_ee]))
                jax_rng, flow_rng = jax.random.split(jax_rng)
                y_ref = np.asarray(infer_flow(obs, flow_rng))
                last_retarget = now

            update_markers(
                viewer.user_scn,
                current_ee,
                implicit_waypoint,
                goal,
                y_ref,
                args.ref_scale,
            )
            viewer.sync()
            print(
                f"goal=({goal[0]:.3f},{goal[1]:.3f},{goal[2]:.3f}) "
                f"final_ref=({(current_ee + args.ref_scale * y_ref[-1])[0]:.3f},"
                f"{(current_ee + args.ref_scale * y_ref[-1])[1]:.3f},"
                f"{(current_ee + args.ref_scale * y_ref[-1])[2]:.3f})",
                end="\r",
                flush=True,
            )
            time.sleep(0.02)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
