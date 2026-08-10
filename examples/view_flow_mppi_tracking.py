import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from evaluate_flow_mppi_tracking import (
    flow_ref_pos,
    make_controller,
    put_mjx_data,
)
from evaluate_task_space_ik import (
    ROBOTS,
    load_policy,
    make_env,
    make_flow_fn,
    reset_data,
)
from gpc.testing import _warm_start_controller_params


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View Flow/Goal references tracked by robot-specific MPPI."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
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
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=3)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument(
        "--target-axis",
        choices=["all", "x", "y", "z", "yz"],
        default="all",
        help="Restrict random target direction. Use yz for left/right plus height.",
    )
    parser.add_argument(
        "--retarget-on-success",
        action="store_true",
        help="On success, keep the robot state and sample only a new target.",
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
    parser.add_argument("--reset-on-success", action="store_true")
    return parser.parse_args()


def sample_axis_target(env: object, rng: np.random.Generator, axis: str) -> np.ndarray:
    """Sample a target along one axis around the robot's target center."""
    if axis == "all":
        raise ValueError("axis target sampling expects x, y, or z")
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
        sign = rng.choice([-1.0, 1.0])
        radius = rng.uniform(env.target_radius_min, env.target_radius_max)
        offset = np.zeros(3)
        offset[axis_idx] = sign * radius
    target = np.asarray(env.target_center) + offset + jitter
    return np.clip(target, np.asarray(env.target_low), np.asarray(env.target_high))


def apply_viewer_target(data: mujoco.MjData, target: np.ndarray) -> None:
    """Keep the viewer marker at the true final target."""
    data.mocap_pos[0] = target
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]


def maybe_override_target(
    env: object,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Optionally force random target sampling to one Cartesian axis."""
    if args.target_mode == "random" and args.target_axis != "all":
        target = sample_axis_target(env, rng, args.target_axis)
        apply_viewer_target(data, target)
        mujoco.mj_forward(env.task.mj_model, data)
        return target
    return data.mocap_pos[0].copy()


def reset_data_in_place(
    env: object,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Reset the viewer-owned MuJoCo data object in place."""
    fresh = reset_data(env, rng, args.target_mode == "random")
    data.time = fresh.time
    data.qpos[:] = fresh.qpos
    data.qvel[:] = fresh.qvel
    data.act[:] = fresh.act
    data.ctrl[:] = fresh.ctrl
    data.mocap_pos[:] = fresh.mocap_pos
    data.mocap_quat[:] = fresh.mocap_quat
    target = maybe_override_target(env, data, rng, args)
    mujoco.mj_forward(env.task.mj_model, data)
    return target


def retarget_in_place(
    env: object,
    data: mujoco.MjData,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    """Keep robot state and sample only a new final target."""
    if args.target_mode == "random" and args.target_axis != "all":
        target = sample_axis_target(env, rng, args.target_axis)
    elif args.target_mode == "random":
        target = np.asarray(env.sample_target(jax.random.key(rng.integers(2**31))))
    else:
        target = np.asarray(env.target_pos)
    apply_viewer_target(data, target)
    mujoco.mj_forward(env.task.mj_model, data)
    return target


def main() -> None:
    """Launch a MuJoCo viewer for Flow/Goal + MPPI tracking."""
    args = parse_args()
    env = make_env(args.robot, args)
    ctrl = make_controller(env, args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))

    if args.reference_source == "flow":
        checkpoint = load_policy(args.policy)
        infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
    else:
        infer_flow = None

    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)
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
    step = 0
    ref_pos = true_target.copy()

    print("Jitting MPPI controller...")
    mjx_data = put_mjx_data(env, data, ref_pos)
    params, _ = jit_optimize(mjx_data, params)
    jax.block_until_ready(params)
    print(
        f"Viewing {args.robot} {args.reference_source}+MPPI | "
        f"true_target={true_target} | close viewer to stop"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()
            distance = float(np.linalg.norm(current_ee - true_target))

            if distance < args.success_radius:
                hold_steps += 1
            else:
                hold_steps = 0

            if args.reset_on_success and hold_steps >= args.success_hold_steps:
                rng = np.random.default_rng(args.seed + step + 1)
                if args.retarget_on_success:
                    true_target = retarget_in_place(env, data, rng, args)
                else:
                    true_target = reset_data_in_place(env, data, rng, args)
                y_ref = np.zeros((args.planning_horizon, 3))
                base_ee = data.site_xpos[env.task.eef_site_id].copy()
                ref_idx = 0
                hold_steps = 0
                step = 0
                params = ctrl.init_params()
                params = _warm_start_controller_params(
                    params,
                    jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
                )

            if step % args.replan_every == 0:
                if args.reference_source == "goal":
                    ref_pos = true_target.copy()
                    ref_idx = 0
                else:
                    obs = jnp.asarray(
                        np.concatenate(
                            [current_ee, true_target, true_target - current_ee]
                        )
                    )
                    jax_rng, flow_rng = jax.random.split(jax_rng)
                    y_ref = np.asarray(infer_flow(obs, flow_rng))
                    base_ee = current_ee.copy()
                    ref_idx = 0
                    ref_pos = flow_ref_pos(base_ee, y_ref, ref_idx, args)

                mjx_data = put_mjx_data(env, data, ref_pos)
                plan_start = time.time()
                params, _ = jit_optimize(mjx_data, params)
                jax.block_until_ready(params)
                plan_time = time.time() - plan_start
            elif args.reference_source == "flow":
                ref_pos = flow_ref_pos(base_ee, y_ref, ref_idx, args)
                plan_time = 0.0
            else:
                ref_pos = true_target.copy()
                plan_time = 0.0

            # Keep the visible marker at the final goal. The MPPI reference is
            # passed through MJX only, so the moving reference does not hide the
            # true target in the viewer.
            apply_viewer_target(data, true_target)

            action_time = ref_idx * env.task.model.opt.timestep
            data.ctrl[:] = np.asarray(ctrl.get_action(params, action_time))
            mujoco.mj_step(env.task.mj_model, data)
            viewer.sync()

            print(
                f"step={step:04d} dist_to_true={distance:.4f} "
                f"hold={hold_steps}/{args.success_hold_steps} "
                f"plan={plan_time:.4f}s "
                f"goal=({true_target[0]:.3f},{true_target[1]:.3f},{true_target[2]:.3f}) "
                f"ref=({ref_pos[0]:.3f},{ref_pos[1]:.3f},{ref_pos[2]:.3f})",
                end="\r",
                flush=True,
            )

            step = (step + 1) % max(args.max_steps, 1)
            ref_idx += 1
            elapsed = time.time() - start
            sleep_time = env.task.mj_model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
