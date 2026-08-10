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
from view_waypoint_hidden_flow_reference import add_sphere
from gpc.testing import _warm_start_controller_params


def sample_goal(
    env: Any,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Sample a final goal with no waypoint."""
    if args.target_mode == "random" and args.target_axis != "all":
        return sample_axis_target(env, rng, args.target_axis)
    if args.target_mode == "random":
        return np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    return np.asarray(env.target_pos)


def update_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    goal: np.ndarray,
) -> None:
    """Draw direct-goal baseline markers."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.011, np.array([0.1, 0.4, 1.0, 0.95]))
    add_sphere(scene, goal, 0.017, np.array([1.0, 0.12, 0.08, 0.95]))
    add_sphere(scene, goal, 0.009, np.array([0.0, 0.9, 1.0, 0.95]))


def reset_controller(ctrl: Any, env: Any) -> Any:
    """Warm-start MPPI from the robot home control."""
    params = ctrl.init_params()
    return _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View no-waypoint direct Goal+MPPI baseline."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument("--max-steps", type=int, default=320)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.06)
    parser.add_argument("--temperature", type=float, default=0.06)
    parser.add_argument("--success-radius", type=float, default=0.04)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-axis", choices=["all", "x", "y", "z", "yz"], default="yz")
    parser.add_argument("--target-radius-min", type=float, default=0.08)
    parser.add_argument("--target-radius-max", type=float, default=0.12)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reset-on-success", action="store_true")
    parser.add_argument(
        "--retarget-on-success",
        action="store_true",
        help="Keep robot state and sample only a new direct goal after success.",
    )
    return parser.parse_args()


def main() -> None:
    """Launch no-waypoint Goal+MPPI viewer."""
    args = parse_args()
    env = make_env(args.robot, args)
    ctrl = make_controller(env, args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))

    rng = np.random.default_rng(args.seed)
    data = reset_data(env, rng, args.target_mode == "random")
    goal = sample_goal(env, rng, args)
    set_reference_target(data, goal)
    mujoco.mj_forward(env.task.mj_model, data)

    params = reset_controller(ctrl, env)
    hold_steps = 0
    step = 0

    print("Jitting no-waypoint Goal+MPPI controller...")
    mjx_data = put_mjx_data(env, data, goal)
    params, _ = jit_optimize(mjx_data, params)
    jax.block_until_ready(params)
    print(
        f"Viewing {args.robot}: NO WAYPOINT direct Goal+MPPI | "
        "blue=EE, red/cyan=direct goal"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()
            distance = float(np.linalg.norm(current_ee - goal))

            if distance < args.success_radius:
                hold_steps += 1
            else:
                hold_steps = 0

            if args.reset_on_success and hold_steps >= args.success_hold_steps:
                rng = np.random.default_rng(args.seed + step + 1)
                if args.retarget_on_success:
                    goal = sample_goal(env, rng, args)
                else:
                    fresh = reset_data(env, rng, args.target_mode == "random")
                    data.time = fresh.time
                    data.qpos[:] = fresh.qpos
                    data.qvel[:] = fresh.qvel
                    data.act[:] = fresh.act
                    data.ctrl[:] = fresh.ctrl
                    data.mocap_pos[:] = fresh.mocap_pos
                    data.mocap_quat[:] = fresh.mocap_quat
                    goal = sample_goal(env, rng, args)
                set_reference_target(data, goal)
                mujoco.mj_forward(env.task.mj_model, data)
                params = reset_controller(ctrl, env)
                hold_steps = 0
                step = 0

            if step % args.replan_every == 0:
                mjx_data = put_mjx_data(env, data, goal)
                plan_start = time.time()
                params, _ = jit_optimize(mjx_data, params)
                jax.block_until_ready(params)
                plan_time = time.time() - plan_start
            else:
                plan_time = 0.0

            set_reference_target(data, goal)
            action_time = (step % args.replan_every) * env.task.model.opt.timestep
            data.ctrl[:] = np.asarray(ctrl.get_action(params, action_time))
            mujoco.mj_step(env.task.mj_model, data)
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()

            update_markers(viewer.user_scn, current_ee, goal)
            viewer.sync()

            print(
                f"step={step:04d} no_waypoint direct_goal_dist={distance:.4f} "
                f"hold={hold_steps}/{args.success_hold_steps} plan={plan_time:.4f}s "
                f"goal=({goal[0]:.3f},{goal[1]:.3f},{goal[2]:.3f})",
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
