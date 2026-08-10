import time
from functools import partial

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np
from hydrax.alg_base import SamplingBasedController
from mujoco import mjx

from gpc.envs import TrainingEnv
from gpc.policy import Policy


def _warm_start_controller_params(
    params: object, action_sequence: jax.Array
) -> object:
    """Seed controller sampling around the robot's current control state."""
    if hasattr(params, "mean"):
        return params.replace(mean=action_sequence)
    if hasattr(params, "base_params") and hasattr(params.base_params, "mean"):
        base_params = params.base_params.replace(mean=action_sequence)
        return params.replace(base_params=base_params)
    return params


def _sample_interactive_target(env: TrainingEnv) -> np.ndarray:
    """Sample a random interactive target using env workspace settings."""
    target_low = np.array(env.target_low)
    target_high = np.array(env.target_high)
    if all(
        hasattr(env, attr)
        for attr in (
            "target_center",
            "target_radius_min",
            "target_radius_max",
            "target_jitter",
        )
    ):
        directions = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ]
        )
        direction = directions[np.random.randint(len(directions))]
        radius = np.random.uniform(env.target_radius_min, env.target_radius_max)
        jitter = np.random.uniform(-env.target_jitter, env.target_jitter, 3)
        target = np.array(env.target_center) + radius * direction + jitter
        return np.clip(target, target_low, target_high)

    return np.random.uniform(target_low, target_high)


def _update_interactive_target(
    env: TrainingEnv, mj_data: mujoco.MjData
) -> None:
    """Update MuJoCo mocap target from an env waypoint schedule, if present."""
    if env.task.mj_model.nmocap == 0:
        return

    if getattr(env, "random_targets", False):
        eef_site_id = getattr(env.task, "eef_site_id", None)
        if eef_site_id is None:
            return

        position_err = mj_data.site_xpos[eef_site_id] - mj_data.mocap_pos[0]
        success_radius = getattr(env, "success_radius", 0.03)
        success_hold_steps = getattr(env, "success_hold_steps", 1)
        if not hasattr(env, "_interactive_success_t"):
            env._interactive_success_t = 0

        if np.linalg.norm(position_err) < success_radius:
            env._interactive_success_t += 1
        else:
            env._interactive_success_t = 0

        if env._interactive_success_t >= success_hold_steps:
            mj_data.mocap_pos[0] = _sample_interactive_target(env)
            mj_data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
            env._interactive_success_t = 0
        return

    if hasattr(env, "_target_for_step"):
        step = int(round(mj_data.time / env.task.mj_model.opt.timestep))
        mj_data.mocap_pos[0] = np.array(env._target_for_step(step))
        mj_data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]


def test_interactive(
    env: TrainingEnv,
    policy: Policy,
    mj_data: mujoco.MjData = None,
    inference_timestep: float = 0.1,
    warm_start_level: float = 1.0,
    max_action_delta: float | None = None,
) -> None:
    """Test a GPC policy with an interactive simulation.

    Args:
        env: The environment, which defines the system to simulate.
        policy: The GPC policy to test.
        mj_data: The initial state for the simulation.
        inference_timestep: The timestep dt to use for flow matching inference.
        warm_start_level: The warm start level to use for the policy.
        max_action_delta: Optional per-step action slew-rate limit.
    """
    rng = jax.random.key(0)
    task = env.task

    # Set up the policy
    policy = policy.replace(dt=inference_timestep)
    policy.model.eval()
    jit_policy = jax.jit(
        partial(policy.apply, warm_start_level=warm_start_level)
    )

    # Set up the mujoco simultion
    mj_model = task.mj_model
    if mj_data is None:
        mj_data = mujoco.MjData(mj_model)

    # Initialize the action sequence from the current MuJoCo control state.
    actions = jnp.tile(jnp.array(mj_data.ctrl), (task.planning_horizon, 1))

    # Set up an observation function
    mjx_data = mjx.make_data(task.model)

    @jax.jit
    def get_obs(mjx_data: mjx.Data) -> jax.Array:
        """Get an observation from the mujoco data."""
        mjx_data = mjx.forward(task.model, mjx_data)  # update sites & sensors
        return env.get_obs(mjx_data)

    # Run the simulation
    try:
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            while viewer.is_running():
                st = time.time()
                _update_interactive_target(env, mj_data)

                # Get an observation
                mjx_data = mjx_data.replace(
                    qpos=jnp.array(mj_data.qpos),
                    qvel=jnp.array(mj_data.qvel),
                    mocap_pos=jnp.array(mj_data.mocap_pos),
                    mocap_quat=jnp.array(mj_data.mocap_quat),
                )
                obs = get_obs(mjx_data)

                # Update the action sequence
                inference_start = time.time()
                rng, policy_rng = jax.random.split(rng)
                actions = jit_policy(actions, obs, policy_rng)
                action = actions[0]
                if max_action_delta is not None:
                    action = jnp.clip(
                        action,
                        jnp.array(mj_data.ctrl) - max_action_delta,
                        jnp.array(mj_data.ctrl) + max_action_delta,
                    )
                    actions = actions.at[0].set(action)
                mj_data.ctrl[:] = action

                inference_time = time.time() - inference_start
                obs_time = inference_start - st
                print(
                    f"  Observation time: {obs_time:.5f}s "
                    f" Inference time: {inference_time:.5f}s",
                    end="\r",
                )

                mujoco.mj_step(mj_model, mj_data)
                viewer.sync()

                elapsed = time.time() - st
                if elapsed < mj_model.opt.timestep:
                    time.sleep(mj_model.opt.timestep - elapsed)
    except KeyboardInterrupt:
        print("\nClosing MuJoCo viewer.")

    # Save what was last in the print buffer
    print("")


def run_sampling_interactive(
    env: TrainingEnv,
    controller: SamplingBasedController,
    mj_data: mujoco.MjData,
    frequency: float = 50.0,
) -> None:
    """Run a sampling controller while honoring environment waypoint updates."""
    mj_model = env.task.mj_model
    replan_period = 1.0 / frequency
    sim_steps_per_replan = int(replan_period / mj_model.opt.timestep)
    sim_steps_per_replan = max(sim_steps_per_replan, 1)
    step_dt = sim_steps_per_replan * mj_model.opt.timestep

    mjx_data = mjx.put_data(mj_model, mj_data)
    mjx_data = mjx_data.replace(
        mocap_pos=mj_data.mocap_pos, mocap_quat=mj_data.mocap_quat
    )
    params = controller.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(jnp.array(mj_data.ctrl), (env.task.planning_horizon, 1)),
    )
    jit_optimize = jax.jit(controller.optimize, donate_argnums=(1,))

    print("Jitting the controller...")
    params, _ = jit_optimize(mjx_data, params)
    params, _ = jit_optimize(mjx_data, params)

    try:
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            while viewer.is_running():
                start_time = time.time()
                _update_interactive_target(env, mj_data)

                mjx_data = mjx_data.replace(
                    qpos=jnp.array(mj_data.qpos),
                    qvel=jnp.array(mj_data.qvel),
                    mocap_pos=jnp.array(mj_data.mocap_pos),
                    mocap_quat=jnp.array(mj_data.mocap_quat),
                    time=mj_data.time,
                )

                plan_start = time.time()
                params, _ = jit_optimize(mjx_data, params)
                plan_time = time.time() - plan_start

                for i in range(sim_steps_per_replan):
                    t = i * mj_model.opt.timestep
                    mj_data.ctrl[:] = np.array(controller.get_action(params, t))
                    mujoco.mj_step(mj_model, mj_data)
                    _update_interactive_target(env, mj_data)
                    viewer.sync()

                elapsed = time.time() - start_time
                if elapsed < step_dt:
                    time.sleep(step_dt - elapsed)

                rtr = step_dt / (time.time() - start_time)
                print(
                    f"Realtime rate: {rtr:.2f}, plan time: {plan_time:.4f}s",
                    end="\r",
                )
    except KeyboardInterrupt:
        print("\nClosing MuJoCo viewer.")

    print("")
