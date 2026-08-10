import argparse
import time
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from evaluate_flow_mppi_tracking import (
    make_controller,
    put_mjx_data,
    sample_axis_target,
    set_reference_target,
)
from evaluate_task_space_ik import ROBOTS, make_env, reset_data
from evaluate_waypoint_mppi import sample_waypoint
from gpc.testing import _warm_start_controller_params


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


def update_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    waypoint: np.ndarray,
    goal: np.ndarray,
    active_target: np.ndarray,
) -> None:
    """Draw current EE, waypoint, goal, and active target."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.010, np.array([0.1, 0.4, 1.0, 0.9]))
    add_sphere(scene, waypoint, 0.015, np.array([1.0, 0.82, 0.08, 0.95]))
    add_sphere(scene, goal, 0.016, np.array([1.0, 0.12, 0.08, 0.95]))
    add_sphere(scene, active_target, 0.008, np.array([0.1, 0.9, 0.25, 0.85]))


def make_targets(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a waypoint and final goal."""
    if args.target_mode == "random" and args.target_axis != "all":
        goal = sample_axis_target(env, rng, args.target_axis)
    elif args.target_mode == "random":
        goal = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        goal = np.asarray(env.target_pos)
    current_ee = data.site_xpos[env.task.eef_site_id].copy()
    waypoint = sample_waypoint(current_ee, goal, env, rng, args)
    return waypoint, goal


def reset_episode(
    env: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[mujoco.MjData, np.ndarray, np.ndarray]:
    """Reset data and sample waypoint/goal."""
    data = reset_data(env, rng, args.target_mode == "random")
    waypoint, goal = make_targets(env, data, rng, args)
    set_reference_target(data, waypoint)
    mujoco.mj_forward(env.task.mj_model, data)
    return data, waypoint, goal


def reset_episode_in_place(
    env: Any,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Reset the viewer-owned data object without replacing it."""
    fresh, waypoint, goal = reset_episode(env, rng, args)
    data.time = fresh.time
    data.qpos[:] = fresh.qpos
    data.qvel[:] = fresh.qvel
    data.act[:] = fresh.act
    data.ctrl[:] = fresh.ctrl
    data.mocap_pos[:] = fresh.mocap_pos
    data.mocap_quat[:] = fresh.mocap_quat
    mujoco.mj_forward(env.task.mj_model, data)
    return waypoint, goal


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View waypoint->goal MPPI teacher behavior."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--noise-level", type=float, default=0.06)
    parser.add_argument("--temperature", type=float, default=0.06)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--waypoint-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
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
        "--reset-on-success",
        action="store_true",
        help="Start a new episode after reaching the final goal.",
    )
    return parser.parse_args()


def main() -> None:
    """Launch waypoint MPPI viewer."""
    args = parse_args()
    env = make_env(args.robot, args)
    ctrl = make_controller(env, args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
    rng = np.random.default_rng(args.seed)
    data, waypoint, goal = reset_episode(env, rng, args)

    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )
    phase = 0
    hold_steps = 0
    step = 0
    active_target = waypoint.copy()
    force_replan = False

    print("Jitting waypoint MPPI controller...")
    mjx_data = put_mjx_data(env, data, active_target)
    params, _ = jit_optimize(mjx_data, params)
    jax.block_until_ready(params)
    print(
        f"Viewing {args.robot} waypoint MPPI | "
        "blue=EE, yellow=waypoint, red=goal, green=active target"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()
            active_target = waypoint if phase == 0 else goal
            distance = float(np.linalg.norm(current_ee - active_target))
            radius = args.waypoint_radius if phase == 0 else args.success_radius

            if distance < radius:
                hold_steps += 1
            else:
                hold_steps = 0

            if hold_steps >= args.success_hold_steps:
                if phase == 0:
                    phase = 1
                    hold_steps = 0
                    active_target = goal.copy()
                    set_reference_target(data, active_target)
                    params = ctrl.init_params()
                    params = _warm_start_controller_params(
                        params,
                        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
                    )
                    force_replan = True
                elif args.reset_on_success:
                    rng = np.random.default_rng(args.seed + step + 1)
                    waypoint, goal = reset_episode_in_place(env, data, rng, args)
                    params = ctrl.init_params()
                    params = _warm_start_controller_params(
                        params,
                        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
                    )
                    phase = 0
                    hold_steps = 0
                    step = 0
                    active_target = waypoint.copy()
                    force_replan = True

            if force_replan or step % args.replan_every == 0:
                active_target = waypoint if phase == 0 else goal
                set_reference_target(data, active_target)
                mjx_data = put_mjx_data(env, data, active_target)
                plan_start = time.time()
                params, _ = jit_optimize(mjx_data, params)
                jax.block_until_ready(params)
                plan_time = time.time() - plan_start
                force_replan = False
            else:
                plan_time = 0.0

            action_time = (step % args.replan_every) * env.task.model.opt.timestep
            data.ctrl[:] = np.asarray(ctrl.get_action(params, action_time))
            mujoco.mj_step(env.task.mj_model, data)
            update_markers(viewer.user_scn, current_ee, waypoint, goal, active_target)
            viewer.sync()

            print(
                f"step={step:04d} phase={'waypoint' if phase == 0 else 'goal'} "
                f"dist={distance:.4f} hold={hold_steps}/{args.success_hold_steps} "
                f"plan={plan_time:.4f}s",
                end="\r",
                flush=True,
            )
            step = (step + 1) % max(args.max_steps, 1)
            elapsed = time.time() - start
            sleep_time = env.task.mj_model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
