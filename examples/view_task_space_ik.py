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
    dls_ctrl,
    load_policy,
    make_env,
    make_flow_fn,
    reset_data,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="View task-space Flow/Goal references executed by DLS IK."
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
    parser.add_argument("--success-radius", type=float, default=0.03)
    parser.add_argument("--success-hold-steps", type=int, default=3)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.16)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=5)
    parser.add_argument("--damping", type=float, default=0.08)
    parser.add_argument("--max-dq", type=float, default=0.06)
    parser.add_argument("--ik-gain", type=float, default=1.5)
    parser.add_argument("--ref-scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reset-on-success", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Launch a MuJoCo viewer for Flow/Goal + IK."""
    args = parse_args()
    env = make_env(args.robot, args)
    rng = np.random.default_rng(args.seed)
    jax_rng = jax.random.key(args.seed)

    if args.reference_source == "flow":
        checkpoint = load_policy(args.policy)
        infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
    else:
        infer_flow = None

    data = reset_data(env, rng, args.target_mode == "random")
    target = data.mocap_pos[0].copy()
    y_ref = np.zeros((args.planning_horizon, 3))
    base_ee = data.site_xpos[env.task.eef_site_id].copy()
    ref_idx = 0
    hold_steps = 0
    step = 0

    print(
        f"Viewing {args.robot} {args.reference_source}+IK | "
        f"target={target} | press Esc/window close to stop"
    )

    with mujoco.viewer.launch_passive(env.task.mj_model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_forward(env.task.mj_model, data)
            current_ee = data.site_xpos[env.task.eef_site_id].copy()
            target = data.mocap_pos[0].copy()
            distance = float(np.linalg.norm(current_ee - target))

            if distance < args.success_radius:
                hold_steps += 1
            else:
                hold_steps = 0

            if args.reset_on_success and hold_steps >= args.success_hold_steps:
                rng = np.random.default_rng(args.seed + step + 1)
                data = reset_data(env, rng, args.target_mode == "random")
                target = data.mocap_pos[0].copy()
                y_ref = np.zeros((args.planning_horizon, 3))
                base_ee = data.site_xpos[env.task.eef_site_id].copy()
                ref_idx = 0
                hold_steps = 0
                step = 0

            if args.reference_source == "goal":
                ref_pos = target
            else:
                if step % args.replan_every == 0:
                    obs = jnp.asarray(
                        np.concatenate([current_ee, target, target - current_ee])
                    )
                    jax_rng, flow_rng = jax.random.split(jax_rng)
                    y_ref = np.asarray(infer_flow(obs, flow_rng))
                    base_ee = current_ee.copy()
                    ref_idx = 0
                ref_step = min(ref_idx, y_ref.shape[0] - 1)
                ref_pos = base_ee + args.ref_scale * y_ref[ref_step]

            data.ctrl[:] = dls_ctrl(
                env,
                data,
                ref_pos,
                args.damping,
                args.max_dq,
                args.ik_gain,
            )
            mujoco.mj_step(env.task.mj_model, data)
            viewer.sync()

            print(
                f"step={step:04d} dist={distance:.4f} "
                f"hold={hold_steps}/{args.success_hold_steps} "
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
