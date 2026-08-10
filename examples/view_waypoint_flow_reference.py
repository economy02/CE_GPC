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
from evaluate_waypoint_mppi import sample_waypoint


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


def waypoint_obs(
    current_ee: np.ndarray,
    waypoint: np.ndarray,
    goal: np.ndarray,
    phase: int,
) -> jax.Array:
    """Build the Phase 2 waypoint Flow observation."""
    return jnp.asarray(
        np.concatenate(
            [
                current_ee,
                waypoint,
                goal,
                waypoint - current_ee,
                goal - current_ee,
                np.array([float(phase)]),
            ]
        )
    )


def sample_goal_waypoint(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a goal and its waypoint."""
    if args.target_mode == "random" and args.target_axis != "all":
        goal = sample_axis_target(env, rng, args.target_axis)
    elif args.target_mode == "random":
        goal = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        goal = np.asarray(env.target_pos)
    current_ee = data.site_xpos[env.task.eef_site_id].copy()
    waypoint = sample_waypoint(current_ee, goal, env, rng, args)
    return waypoint, goal


def update_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    waypoint: np.ndarray,
    goal: np.ndarray,
    phase0_y: np.ndarray,
    phase1_y: np.ndarray,
    ref_scale: float,
) -> None:
    """Draw two-stage Flow references."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.011, np.array([0.1, 0.4, 1.0, 0.95]))
    add_sphere(scene, waypoint, 0.015, np.array([1.0, 0.82, 0.08, 0.95]))
    add_sphere(scene, goal, 0.016, np.array([1.0, 0.12, 0.08, 0.95]))

    for i, delta in enumerate(phase0_y):
        alpha = 0.25 + 0.65 * (i + 1) / phase0_y.shape[0]
        radius = 0.005 + 0.003 * (i + 1) / phase0_y.shape[0]
        add_sphere(
            scene,
            current_ee + ref_scale * delta,
            radius,
            np.array([0.1, 0.85, 0.3, alpha]),
        )

    for i, delta in enumerate(phase1_y):
        alpha = 0.25 + 0.65 * (i + 1) / phase1_y.shape[0]
        radius = 0.005 + 0.003 * (i + 1) / phase1_y.shape[0]
        add_sphere(
            scene,
            waypoint + ref_scale * delta,
            radius,
            np.array([0.0, 0.75, 1.0, alpha]),
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View waypoint Flow-only reference trajectories."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/phase2_waypoint_flow_franka_above.pkl"),
    )
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=300)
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
    parser.add_argument("--qpos-noise-scale", type=float, default=0.0)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.0)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--ref-scale", type=float, default=1.0)
    parser.add_argument("--retarget-sec", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Launch Flow-only waypoint reference viewer."""
    args = parse_args()
    env = make_env(args.robot, args)
    checkpoint = load_policy(args.policy)
    infer_flow = make_flow_fn(checkpoint, args.planning_horizon)

    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)
    data = reset_data(env, rng, args.target_mode == "random")
    mujoco.mj_forward(env.task.mj_model, data)
    waypoint, goal = sample_goal_waypoint(env, data, rng, args)
    set_reference_target(data, goal)
    last_retarget = 0.0
    phase0_y = np.zeros((args.planning_horizon, 3))
    phase1_y = np.zeros((args.planning_horizon, 3))

    print(
        f"Viewing waypoint Flow references for {args.robot} | "
        "blue=EE, yellow=waypoint, red=goal, green=phase0, cyan=phase1"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            now = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()

            if now - last_retarget >= args.retarget_sec:
                waypoint, goal = sample_goal_waypoint(env, data, rng, args)
                set_reference_target(data, goal)
                obs0 = waypoint_obs(current_ee, waypoint, goal, phase=0)
                obs1 = waypoint_obs(waypoint, waypoint, goal, phase=1)
                jax_rng, rng0, rng1 = jax.random.split(jax_rng, 3)
                phase0_y = np.asarray(infer_flow(obs0, rng0))
                phase1_y = np.asarray(infer_flow(obs1, rng1))
                last_retarget = now

            update_markers(
                viewer.user_scn,
                current_ee,
                waypoint,
                goal,
                phase0_y,
                phase1_y,
                args.ref_scale,
            )
            viewer.sync()
            print(
                f"wp=({waypoint[0]:.3f},{waypoint[1]:.3f},{waypoint[2]:.3f}) "
                f"goal=({goal[0]:.3f},{goal[1]:.3f},{goal[2]:.3f})",
                end="\r",
                flush=True,
            )
            time.sleep(0.02)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
