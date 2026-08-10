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
from evaluate_task_space_ik import ROBOTS, load_policy, make_env, make_flow_fn, reset_data
from view_flow_mppi_tracking import (
    maybe_override_target,
    reset_data_in_place,
    retarget_in_place,
)
from view_waypoint_hidden_flow_reference import add_sphere
from gpc.testing import _warm_start_controller_params


def update_markers(
    scene: mujoco.MjvScene,
    current_ee: np.ndarray,
    implicit_waypoint: np.ndarray,
    goal: np.ndarray,
    base_ee: np.ndarray,
    y_ref: np.ndarray,
    ref_pos: np.ndarray,
    ref_scale: float,
) -> None:
    """Draw EE, implicit waypoint, goal, Flow references, and active ref."""
    scene.ngeom = 0
    add_sphere(scene, current_ee, 0.011, np.array([0.1, 0.4, 1.0, 0.95]))
    add_sphere(scene, implicit_waypoint, 0.015, np.array([1.0, 0.82, 0.08, 0.95]))
    add_sphere(scene, goal, 0.016, np.array([1.0, 0.12, 0.08, 0.95]))
    add_sphere(scene, ref_pos, 0.010, np.array([0.1, 0.95, 0.25, 0.95]))
    for i, delta in enumerate(y_ref):
        alpha = 0.20 + 0.55 * (i + 1) / y_ref.shape[0]
        radius = 0.004 + 0.0025 * (i + 1) / y_ref.shape[0]
        add_sphere(
            scene,
            base_ee + ref_scale * delta,
            radius,
            np.array([0.1, 0.85, 0.3, alpha]),
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View goal-conditioned hidden-waypoint Flow tracked by MPPI."
    )
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="franka")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("recordings/phase2_waypoint_hidden_flow_franka_above_phase0.pkl"),
    )
    parser.add_argument(
        "--reference-mode",
        choices=["flow", "implicit-waypoint", "goal"],
        default="flow",
        help="Track Flow output, the implicit waypoint, or the final goal.",
    )
    parser.add_argument("--max-steps", type=int, default=300)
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
    parser.add_argument("--above-height", type=float, default=0.08)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--ref-scale", type=float, default=2.5)
    parser.add_argument("--flow-lookahead", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reset-on-success", action="store_true")
    parser.add_argument("--retarget-on-success", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Launch hidden-waypoint Flow+MPPI viewer."""
    args = parse_args()
    env = make_env(args.robot, args)
    ctrl = make_controller(env, args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
    if args.reference_mode == "flow":
        checkpoint = load_policy(args.policy)
        infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
    else:
        infer_flow = None

    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)
    data = reset_data(env, rng, args.target_mode == "random")
    true_target = maybe_override_target(env, data, rng, args)
    implicit_waypoint = np.clip(
        true_target + np.array([0.0, 0.0, args.above_height]),
        np.asarray(env.target_low),
        np.asarray(env.target_high),
    )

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

    print("Jitting hidden-waypoint Flow+MPPI controller...")
    mjx_data = put_mjx_data(env, data, ref_pos)
    params, _ = jit_optimize(mjx_data, params)
    jax.block_until_ready(params)
    print(
        f"Viewing {args.robot} hidden-waypoint Flow+MPPI | "
        "blue=EE, yellow=implicit waypoint, red=goal, green=Flow/ref"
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
                implicit_waypoint = np.clip(
                    true_target + np.array([0.0, 0.0, args.above_height]),
                    np.asarray(env.target_low),
                    np.asarray(env.target_high),
                )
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
                if args.reference_mode == "flow":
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
                elif args.reference_mode == "implicit-waypoint":
                    y_ref = np.zeros((args.planning_horizon, 3))
                    base_ee = current_ee.copy()
                    ref_idx = 0
                    ref_pos = implicit_waypoint.copy()
                else:
                    y_ref = np.zeros((args.planning_horizon, 3))
                    base_ee = current_ee.copy()
                    ref_idx = 0
                    ref_pos = true_target.copy()
                mjx_data = put_mjx_data(env, data, ref_pos)
                plan_start = time.time()
                params, _ = jit_optimize(mjx_data, params)
                jax.block_until_ready(params)
                plan_time = time.time() - plan_start
            else:
                if args.reference_mode == "flow":
                    ref_pos = flow_ref_pos(base_ee, y_ref, ref_idx, args)
                elif args.reference_mode == "implicit-waypoint":
                    ref_pos = implicit_waypoint.copy()
                else:
                    ref_pos = true_target.copy()
                plan_time = 0.0

            data.mocap_pos[0] = true_target
            data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
            action_time = (step % args.replan_every) * env.task.model.opt.timestep
            data.ctrl[:] = np.asarray(ctrl.get_action(params, action_time))
            mujoco.mj_step(env.task.mj_model, data)
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()
            update_markers(
                viewer.user_scn,
                current_ee,
                implicit_waypoint,
                true_target,
                base_ee,
                y_ref,
                ref_pos,
                args.ref_scale,
            )
            viewer.sync()

            print(
                f"step={step:04d} dist={distance:.4f} "
                f"hold={hold_steps}/{args.success_hold_steps} "
                f"plan={plan_time:.4f}s "
                f"mode={args.reference_mode} "
                f"goal=({true_target[0]:.3f},{true_target[1]:.3f},{true_target[2]:.3f}) "
                f"ref=({ref_pos[0]:.3f},{ref_pos[1]:.3f},{ref_pos[2]:.3f})",
                end="\r",
                flush=True,
            )

            step = (step + 1) % max(args.max_steps, 1)
            ref_idx = (ref_idx + 1) % max(args.replan_every, 1)
            elapsed = time.time() - start
            sleep_time = env.task.mj_model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
