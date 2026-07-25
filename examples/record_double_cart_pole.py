import argparse
from functools import partial
from pathlib import Path

import imageio
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from gpc.envs import DoubleCartPoleEnv
from gpc.policy import Policy


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record a trained double cart-pole policy to MP4"
    )
    parser.add_argument(
        "--policy",
        default="/tmp/double_cart_pole_policy.pkl",
        help="Path to the trained policy file",
    )
    parser.add_argument(
        "--output",
        default="/tmp/double_cart_pole.mp4",
        help="Path to the output MP4 file",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=8.0,
        help="Simulation duration to record",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Video frames per second",
    )
    parser.add_argument(
        "--inference-timestep",
        type=float,
        default=0.1,
        help="Flow-matching inference timestep",
    )
    parser.add_argument(
        "--warm-start-level",
        type=float,
        default=1.0,
        help="Warm start level in [0, 1]",
    )
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-28.0)
    parser.add_argument("--distance", type=float, default=0.0)
    args = parser.parse_args()

    env = DoubleCartPoleEnv(episode_length=1_000_000)
    policy = Policy.load(args.policy)
    policy = policy.replace(dt=args.inference_timestep)
    policy.model.eval()

    rng = jax.random.key(0)
    rng, init_rng = jax.random.split(rng)
    state = env.init_state(init_rng)
    actions = jnp.zeros((env.task.planning_horizon, env.task.model.nu))

    jit_policy = jax.jit(
        partial(policy.apply, warm_start_level=args.warm_start_level)
    )

    @jax.jit
    def get_obs(data: mjx.Data) -> jax.Array:
        data = mjx.forward(env.task.model, data)
        return env.get_obs(data)

    @jax.jit
    def step(carry: tuple, _: None) -> tuple:
        state, actions, rng = carry
        obs = get_obs(state.data)
        rng, policy_rng = jax.random.split(rng)
        actions = jit_policy(actions, obs, policy_rng)
        state = env.step(state, actions[0])
        return (state, actions, rng), state

    sim_dt = env.task.model.opt.timestep
    num_steps = int(round(args.seconds / sim_dt))
    (_, _, _), states = jax.lax.scan(
        step, (state, actions, rng), xs=None, length=num_steps
    )
    jax.tree.leaves(states)[0].block_until_ready()

    sim_dt = env.task.model.opt.timestep
    render_every = int(round((1.0 / args.fps) / sim_dt))
    render_steps = np.arange(0, len(states.t), render_every)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.distance or 1.5 * env.task.mj_model.stat.extent
    camera.lookat[:] = env.task.mj_model.stat.center

    env.task.mj_model.vis.global_.offwidth = args.width
    env.task.mj_model.vis.global_.offheight = args.height
    renderer = mujoco.Renderer(
        env.task.mj_model, height=args.height, width=args.width
    )
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False

    frames = []
    for i in render_steps:
        state_data = jax.tree.map(lambda x: x[i], states.data)
        mj_data = mjx.get_data(env.task.mj_model, state_data)
        renderer.update_scene(mj_data, camera=camera)
        frames.append(renderer.render())

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames, fps=args.fps)
    print(f"Saved video to {output}")


if __name__ == "__main__":
    main()
