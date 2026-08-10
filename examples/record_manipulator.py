import argparse
from functools import partial
from pathlib import Path

import imageio
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import nnx
from hydrax.algs import MPPI, PredictiveSampling
from mujoco import mjx

from gpc.envs import FrankaEnv, Lite6Env, UR5eEnv
from gpc.policy import Policy
from gpc.sampling import BootstrappedMPPI, BootstrappedPredictiveSampling
from gpc.testing import _warm_start_controller_params


ENV_BY_ROBOT = {
    "lite6": Lite6Env,
    "ur5e": UR5eEnv,
    "franka": FrankaEnv,
}


def make_env(args: argparse.Namespace):
    """Create a deterministic fixed-reaching manipulator environment."""
    env_cls = ENV_BY_ROBOT[args.robot]
    return env_cls(
        episode_length=int(round(args.seconds / 0.005)),
        planning_horizon=args.planning_horizon,
        target_offset=args.target_offset,
        qpos_noise_scale=0.0,
        qvel_noise_scale=0.0,
        success_hold_steps=1,
    )


def make_initial_data(env) -> mujoco.MjData:
    """Create a MuJoCo state at home with the configured fixed target."""
    data = mujoco.MjData(env.task.mj_model)
    data.qpos[:] = np.array(env.task.home_qpos)
    data.qvel[:] = 0.0
    data.ctrl[:] = np.array(env.task.home_ctrl)
    data.mocap_pos[0] = np.array(env.target_pos)
    data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(env.task.mj_model, data)
    return data


def make_controller(env, args: argparse.Namespace):
    """Create the requested sampling controller."""
    if args.mode == "sample":
        policy = Policy.load(args.save_file)
        if args.controller == "mppi":
            return BootstrappedMPPI(
                policy,
                observation_fn=env.get_obs,
                num_policy_samples=args.num_policy_samples,
                warm_start_level=args.warm_start_level,
                task=env.task,
                num_samples=args.num_samples,
                noise_level=args.noise_level,
                temperature=args.temperature,
                num_randomizations=1,
            )
        return BootstrappedPredictiveSampling(
            policy,
            observation_fn=env.get_obs,
            num_policy_samples=args.num_policy_samples,
            warm_start_level=args.warm_start_level,
            task=env.task,
            num_samples=args.num_samples,
            noise_level=args.noise_level,
        )

    if args.controller == "mppi":
        return MPPI(
            env.task,
            num_samples=args.num_samples,
            noise_level=args.noise_level,
            temperature=args.temperature,
            num_randomizations=1,
        )
    return PredictiveSampling(
        env.task, num_samples=args.num_samples, noise_level=args.noise_level
    )


def make_camera(env, args: argparse.Namespace) -> mujoco.MjvCamera:
    """Create a consistent free camera for manipulator recordings."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.distance
    home = np.array(env.home_eef_pos())
    target = np.array(env.target_pos)
    lookat = 0.5 * (home + target)
    lookat[2] += args.lookat_z_offset
    camera.lookat[:] = lookat
    return camera


def render_frame(renderer: mujoco.Renderer, data: mujoco.MjData, camera):
    """Render one RGB frame."""
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def run_sampling_recording(env, controller, args: argparse.Namespace) -> list:
    """Run SPC/sample and collect rendered frames."""
    model = env.task.mj_model
    data = make_initial_data(env)
    mjx_data = mjx.put_data(model, data)
    mjx_data = mjx_data.replace(
        mocap_pos=data.mocap_pos, mocap_quat=data.mocap_quat
    )

    params = controller.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(jnp.array(data.ctrl), (env.task.planning_horizon, 1)),
    )
    jit_optimize = jax.jit(controller.optimize, donate_argnums=(1,))

    print("Jitting controller...")
    params, _ = jit_optimize(mjx_data, params)
    params, _ = jit_optimize(mjx_data, params)

    model.vis.global_.offwidth = args.width
    model.vis.global_.offheight = args.height
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
    camera = make_camera(env, args)

    sim_dt = model.opt.timestep
    replan_period = 1.0 / args.frequency
    sim_steps_per_replan = max(1, int(round(replan_period / sim_dt)))
    render_every = max(1, int(round((1.0 / args.fps) / sim_dt)))
    num_steps = int(round(args.seconds / sim_dt))

    frames = []
    for step in range(num_steps):
        if step % sim_steps_per_replan == 0:
            mjx_data = mjx_data.replace(
                qpos=jnp.array(data.qpos),
                qvel=jnp.array(data.qvel),
                mocap_pos=jnp.array(data.mocap_pos),
                mocap_quat=jnp.array(data.mocap_quat),
                time=data.time,
            )
            params, _ = jit_optimize(mjx_data, params)

        t = (step % sim_steps_per_replan) * sim_dt
        data.ctrl[:] = np.array(controller.get_action(params, t))
        data.mocap_pos[0] = np.array(env.target_pos)
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_step(model, data)

        if step % render_every == 0:
            frames.append(render_frame(renderer, data, camera))

    return frames


def run_policy_recording(env, args: argparse.Namespace) -> list:
    """Record policy-only execution."""
    policy = Policy.load(args.save_file).replace(dt=args.inference_timestep)
    policy.model.eval()
    jit_policy = jax.jit(
        partial(policy.apply, warm_start_level=args.test_warm_start_level)
    )

    model = env.task.mj_model
    data = make_initial_data(env)
    actions = jnp.tile(jnp.array(data.ctrl), (env.task.planning_horizon, 1))
    mjx_template = mjx.make_data(env.task.model)

    @jax.jit
    def get_obs(qpos, qvel, mocap_pos, mocap_quat):
        mjx_data = mjx_template.replace(
            qpos=qpos,
            qvel=qvel,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )
        mjx_data = mjx.forward(env.task.model, mjx_data)
        return env.get_obs(mjx_data)

    model.vis.global_.offwidth = args.width
    model.vis.global_.offheight = args.height
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    camera = make_camera(env, args)

    rng = jax.random.key(0)
    sim_dt = model.opt.timestep
    render_every = max(1, int(round((1.0 / args.fps) / sim_dt)))
    num_steps = int(round(args.seconds / sim_dt))
    frames = []
    for step in range(num_steps):
        obs = get_obs(
            jnp.array(data.qpos),
            jnp.array(data.qvel),
            jnp.array(data.mocap_pos),
            jnp.array(data.mocap_quat),
        )
        rng, policy_rng = jax.random.split(rng)
        actions = jit_policy(actions, obs, policy_rng)
        action = actions[0]
        if args.max_action_delta is not None:
            action = jnp.clip(
                action,
                jnp.array(data.ctrl) - args.max_action_delta,
                jnp.array(data.ctrl) + args.max_action_delta,
            )
            actions = actions.at[0].set(action)
        data.ctrl[:] = np.array(action)
        data.mocap_pos[0] = np.array(env.target_pos)
        mujoco.mj_step(model, data)
        if step % render_every == 0:
            frames.append(render_frame(renderer, data, camera))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record manipulator SPC/GPC rollouts to MP4"
    )
    parser.add_argument("--robot", choices=ENV_BY_ROBOT, default="lite6")
    parser.add_argument(
        "--mode", choices=["spc", "sample", "test"], default="spc"
    )
    parser.add_argument(
        "--target-offset",
        type=float,
        nargs=3,
        default=(0.12, 0.10, 0.04),
    )
    parser.add_argument(
        "--controller", choices=["mppi", "predictive"], default="mppi"
    )
    parser.add_argument("--planning-horizon", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--num-policy-samples", type=int, default=8)
    parser.add_argument("--noise-level", type=float, default=0.08)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--warm-start-level", type=float, default=0.95)
    parser.add_argument("--save-file", default="")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--frequency", type=float, default=50.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-25.0)
    parser.add_argument("--distance", type=float, default=1.05)
    parser.add_argument("--lookat-z-offset", type=float, default=0.03)
    parser.add_argument("--inference-timestep", type=float, default=0.02)
    parser.add_argument("--test-warm-start-level", type=float, default=1.0)
    parser.add_argument("--max-action-delta", type=float, default=0.01)
    parser.add_argument(
        "--output",
        default="recordings/lite6_spc_camera_check.mp4",
        help="Output MP4 path",
    )
    args = parser.parse_args()

    if args.mode in {"sample", "test"} and not args.save_file:
        raise ValueError("--save-file is required for sample/test recordings.")

    env = make_env(args)
    print(
        "Recording setup: "
        f"robot={args.robot}, mode={args.mode}, "
        f"home_eef={np.array(env.home_eef_pos())}, "
        f"target={np.array(env.target_pos)}, "
        f"offset={np.array(env.target_pos - env.home_eef_pos())}"
    )

    if args.mode == "test":
        frames = run_policy_recording(env, args)
    else:
        controller = make_controller(env, args)
        frames = run_sampling_recording(env, controller, args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames, fps=args.fps)
    print(f"Saved video to {output}")


if __name__ == "__main__":
    nnx.display = lambda *args, **kwargs: None
    main()
