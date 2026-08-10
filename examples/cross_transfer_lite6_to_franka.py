import argparse
from functools import partial

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np
from mujoco import mjx

from gpc.envs import FrankaEnv, Lite6Env
from gpc.policy import Policy


def make_data(env, target_offset: np.ndarray) -> mujoco.MjData:
    """Create a deterministic home state with a fixed-offset target."""
    data = mujoco.MjData(env.task.mj_model)
    data.qpos[:] = np.array(env.task.home_qpos)
    data.qvel[:] = 0.0
    data.ctrl[:] = np.array(env.task.home_ctrl)
    data.mocap_pos[0] = np.array(env.home_eef_pos()) + target_offset
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(env.task.mj_model, data)
    return data


def make_obs_fn(env):
    """Create a JIT observation function for a MuJoCo data snapshot."""
    task = env.task
    mjx_template = mjx.make_data(task.model)

    @jax.jit
    def get_obs(
        qpos: jax.Array,
        qvel: jax.Array,
        mocap_pos: jax.Array,
        mocap_quat: jax.Array,
    ) -> jax.Array:
        data = mjx_template.replace(
            qpos=qpos,
            qvel=qvel,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )
        data = mjx.forward(task.model, data)
        return env.get_obs(data)

    return get_obs


def clip_ctrl(model: mujoco.MjModel, ctrl: np.ndarray) -> np.ndarray:
    """Clip controls to MuJoCo actuator ranges."""
    ctrlrange = model.actuator_ctrlrange
    return np.clip(ctrl, ctrlrange[:, 0], ctrlrange[:, 1])


def lite6_desired_delta(
    env: Lite6Env, data: mujoco.MjData, lite6_ctrl: np.ndarray
) -> np.ndarray:
    """Infer the task-space displacement implied by a Lite6 joint action."""
    model = env.task.mj_model
    current_eef = data.site_xpos[env.task.eef_site_id].copy()

    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = 0.0
    probe.ctrl[:] = data.ctrl
    probe.qpos[: env.task.model.nu] = lite6_ctrl
    mujoco.mj_forward(model, probe)
    desired_eef = probe.site_xpos[env.task.eef_site_id].copy()
    return desired_eef - current_eef


def franka_dls_decode(
    env: FrankaEnv,
    data: mujoco.MjData,
    delta_x: np.ndarray,
    damping: float,
    max_dq: float,
) -> np.ndarray:
    """Decode a task-space EE displacement into Franka joint controls."""
    model = env.task.mj_model
    mujoco.mj_forward(model, data)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, env.task.eef_site_id)
    J = jacp[:, :7]

    A = J @ J.T + (damping**2) * np.eye(3)
    dq = J.T @ np.linalg.solve(A, delta_x)
    dq = np.clip(dq, -max_dq, max_dq)

    ctrl = data.ctrl.copy()
    ctrl[:7] = data.qpos[:7] + dq
    ctrl[7] = env.task.home_ctrl[7]
    return clip_ctrl(model, ctrl)


def direct_decode(env: FrankaEnv, data: mujoco.MjData, lite6_ctrl: np.ndarray):
    """Naively place Lite6 controls into the first six Franka arm joints."""
    ctrl = data.ctrl.copy()
    ctrl[:6] = lite6_ctrl
    ctrl[6] = env.task.home_ctrl[6]
    ctrl[7] = env.task.home_ctrl[7]
    return clip_ctrl(env.task.mj_model, ctrl)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transfer a Lite6 policy to Franka with naive or IK decoding"
    )
    parser.add_argument(
        "--mode",
        choices=["direct", "structured"],
        default="structured",
        help="Transfer mode to visualize",
    )
    parser.add_argument(
        "--save-file",
        default="/tmp/lite6_fixed_reach_cnn_gpc.pkl",
        help="Lite6 policy file",
    )
    parser.add_argument(
        "--target-offset",
        type=float,
        nargs=3,
        default=(0.12, 0.10, 0.04),
        help="Fixed target offset used for both robots",
    )
    parser.add_argument(
        "--inference-timestep",
        type=float,
        default=0.02,
        help="Flow integration step size",
    )
    parser.add_argument(
        "--warm-start-level",
        type=float,
        default=1.0,
        help="Warm-start level for the Lite6 policy",
    )
    parser.add_argument(
        "--delta-scale",
        type=float,
        default=1.0,
        help="Scale applied to transferred EE delta in structured mode",
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=0.08,
        help="Damped least-squares IK damping",
    )
    parser.add_argument(
        "--max-dq",
        type=float,
        default=0.025,
        help="Maximum Franka joint command change per step",
    )
    args = parser.parse_args()

    target_offset = np.array(args.target_offset)
    lite6_env = Lite6Env(
        episode_length=150,
        planning_horizon=20,
        target_offset=target_offset,
        qpos_noise_scale=0.0,
        qvel_noise_scale=0.0,
    )
    franka_env = FrankaEnv(
        episode_length=150,
        planning_horizon=20,
        target_offset=target_offset,
        qpos_noise_scale=0.0,
        qvel_noise_scale=0.0,
    )

    lite6_data = make_data(lite6_env, target_offset)
    franka_data = make_data(franka_env, target_offset)
    lite6_obs = make_obs_fn(lite6_env)

    policy = Policy.load(args.save_file).replace(dt=args.inference_timestep)
    policy.model.eval()
    jit_policy = jax.jit(
        partial(policy.apply, warm_start_level=args.warm_start_level)
    )

    rng = jax.random.key(0)
    lite6_actions = jnp.tile(
        jnp.array(lite6_data.ctrl), (lite6_env.task.planning_horizon, 1)
    )

    print(
        "Transfer setup: "
        f"mode={args.mode}, "
        f"lite6_home={np.array(lite6_env.home_eef_pos())}, "
        f"franka_home={np.array(franka_env.home_eef_pos())}, "
        f"franka_target={np.array(franka_env.target_pos)}"
    )

    with mujoco.viewer.launch_passive(
        franka_env.task.mj_model, franka_data
    ) as viewer:
        while viewer.is_running():
            obs = lite6_obs(
                jnp.array(lite6_data.qpos),
                jnp.array(lite6_data.qvel),
                jnp.array(lite6_data.mocap_pos),
                jnp.array(lite6_data.mocap_quat),
            )
            rng, policy_rng = jax.random.split(rng)
            lite6_actions = jit_policy(lite6_actions, obs, policy_rng)
            lite6_ctrl = np.array(lite6_actions[0])
            lite6_ctrl = clip_ctrl(lite6_env.task.mj_model, lite6_ctrl)

            if args.mode == "direct":
                franka_ctrl = direct_decode(
                    franka_env, franka_data, lite6_ctrl
                )
            else:
                delta_x = lite6_desired_delta(
                    lite6_env, lite6_data, lite6_ctrl
                )
                franka_ctrl = franka_dls_decode(
                    franka_env,
                    franka_data,
                    args.delta_scale * delta_x,
                    args.damping,
                    args.max_dq,
                )

            lite6_data.ctrl[:] = lite6_ctrl
            mujoco.mj_step(lite6_env.task.mj_model, lite6_data)

            franka_data.ctrl[:] = franka_ctrl
            franka_data.mocap_pos[0] = np.array(franka_env.target_pos)
            franka_data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_step(franka_env.task.mj_model, franka_data)
            viewer.sync()


if __name__ == "__main__":
    main()
