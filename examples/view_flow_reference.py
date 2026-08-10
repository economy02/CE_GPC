import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from evaluate_task_space_ik import (
    ROBOTS,
    load_policy,
    make_env,
    make_flow_fn,
    reset_data,
)
from view_flow_mppi_tracking import apply_viewer_target, sample_axis_target


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View Flow-generated task-space reference trajectories."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/task_space_flow_franka_ur5e.pkl"),
    )
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-radius-min", type=float, default=0.08)
    parser.add_argument("--target-radius-max", type=float, default=0.14)
    parser.add_argument(
        "--target-axis",
        choices=["all", "x", "y", "z", "yz"],
        default="yz",
    )
    parser.add_argument("--qpos-noise-scale", type=float, default=0.0)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.0)
    parser.add_argument("--ref-scale", type=float, default=2.0)
    parser.add_argument("--retarget-sec", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def sample_target(env: object, data: mujoco.MjData, rng: np.random.Generator, args: argparse.Namespace) -> np.ndarray:
    """Sample and apply a target for Flow visualization."""
    if args.target_mode == "fixed":
        target = np.asarray(env.target_pos)
    elif args.target_axis == "all":
        target = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        target = sample_axis_target(env, rng, args.target_axis)
    apply_viewer_target(data, target)
    mujoco.mj_forward(env.task.mj_model, data)
    return target


def add_sphere(scene: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    """Add one sphere marker to the viewer user scene."""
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


def update_flow_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    target: np.ndarray,
    y_ref: np.ndarray,
    ref_scale: float,
) -> None:
    """Draw current EE, target, and Flow future reference points."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.011, np.array([0.1, 0.4, 1.0, 0.9]))
    add_sphere(scene, target, 0.014, np.array([1.0, 0.15, 0.1, 0.95]))
    for i, delta in enumerate(y_ref):
        alpha = 0.25 + 0.65 * (i + 1) / y_ref.shape[0]
        radius = 0.006 + 0.003 * (i + 1) / y_ref.shape[0]
        pos = current_ee + ref_scale * delta
        add_sphere(scene, pos, radius, np.array([0.1, 0.8, 0.35, alpha]))


def main() -> None:
    """Launch a viewer showing Flow-only reference trajectories."""
    args = parse_args()
    env = make_env(args.robot, args)
    checkpoint = load_policy(args.policy)
    infer_flow = make_flow_fn(checkpoint, args.planning_horizon)

    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)
    data = reset_data(env, rng, args.target_mode == "random")
    target = sample_target(env, data, rng, args)
    last_retarget = 0.0
    y_ref = np.zeros((args.planning_horizon, 3))

    print(
        f"Viewing Flow references for {args.robot} | "
        "blue=current EE, red=goal, green=Flow future reference"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            now = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()

            if now - last_retarget >= args.retarget_sec:
                target = sample_target(env, data, rng, args)
                obs = jnp.asarray(
                    np.concatenate([current_ee, target, target - current_ee])
                )
                jax_rng, flow_rng = jax.random.split(jax_rng)
                y_ref = np.asarray(infer_flow(obs, flow_rng))
                last_retarget = now

            update_flow_markers(
                viewer.user_scn,
                current_ee,
                target,
                y_ref,
                args.ref_scale,
            )
            viewer.sync()
            print(
                f"goal=({target[0]:.3f},{target[1]:.3f},{target[2]:.3f}) "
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
