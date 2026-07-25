import importlib

import jax
import jax.numpy as jnp
import mujoco

from gpc.testing import _update_interactive_target


def test_ur5e_import() -> None:
    """UR5eEnv is importable from the environment package."""
    mod = importlib.import_module("gpc.envs")
    assert hasattr(mod, "UR5eEnv")


def test_ur5e_model_loads_official_menagerie_scene() -> None:
    """The UR5e environment loads the copied MuJoCo Menagerie scene."""
    mod = importlib.import_module("gpc.envs.ur5e")
    env = mod.UR5eEnv(episode_length=10)

    assert env.task.model.nq == 6
    assert env.task.model.nv == 6
    assert env.task.model.nu == 6
    assert env.task.mj_model.nmocap == 1
    assert env.task.eef_site_id >= 0


def test_ur5e_fixed_target_reset() -> None:
    """Reset initializes the robot near home and places the target mocap."""
    mod = importlib.import_module("gpc.envs.ur5e")
    target = jnp.array([-0.10, 0.45, 0.50])
    env = mod.UR5eEnv(episode_length=10, target_pos=target)
    state = env.init_state(jax.random.key(0))

    assert jnp.allclose(state.data.mocap_pos[0], target)
    assert env.observation_size == 15


def test_ur5e_env_cycles_waypoints() -> None:
    """The target changes after the configured number of simulation steps."""
    mod = importlib.import_module("gpc.envs.ur5e")
    waypoints = jnp.array([[-0.10, 0.45, 0.50], [-0.10, 0.35, 0.55]])
    env = mod.UR5eEnv(episode_length=10, waypoints=waypoints, goal_interval=2)
    state = env.init_state(jax.random.key(0))
    action = env.task.home_ctrl

    assert jnp.allclose(state.data.mocap_pos[0], waypoints[0])
    state = env.step(state, action)
    assert jnp.allclose(state.data.mocap_pos[0], waypoints[0])
    state = env.step(state, action)
    assert jnp.allclose(state.data.mocap_pos[0], waypoints[1])


def test_ur5e_interactive_target_update_cycles_waypoints() -> None:
    """Interactive MuJoCo loops update mocap target from waypoints."""
    mod = importlib.import_module("gpc.envs.ur5e")
    waypoints = jnp.array([[-0.10, 0.45, 0.50], [-0.10, 0.35, 0.55]])
    env = mod.UR5eEnv(episode_length=10, waypoints=waypoints, goal_interval=2)
    mj_data = mujoco.MjData(env.task.mj_model)

    mj_data.time = 0.0
    _update_interactive_target(env, mj_data)
    assert jnp.allclose(mj_data.mocap_pos[0], waypoints[0])

    mj_data.time = 2 * env.task.mj_model.opt.timestep
    _update_interactive_target(env, mj_data)
    assert jnp.allclose(mj_data.mocap_pos[0], waypoints[1])


def test_ur5e_random_targets_reset_within_bounds() -> None:
    """Random target reset samples from the configured workspace box."""
    mod = importlib.import_module("gpc.envs.ur5e")
    low = jnp.array([-0.28, 0.25, 0.42])
    high = jnp.array([0.08, 0.62, 0.62])
    env = mod.UR5eEnv(
        episode_length=10,
        random_targets=True,
        target_low=low,
        target_high=high,
    )
    state = env.init_state(jax.random.key(0))

    assert jnp.all(state.data.mocap_pos[0] >= low)
    assert jnp.all(state.data.mocap_pos[0] <= high)


def test_ur5e_random_targets_do_not_change_on_time_schedule() -> None:
    """Random target mode waits for success instead of changing by time."""
    mod = importlib.import_module("gpc.envs.ur5e")
    target = jnp.array([0.08, 0.62, 0.62])
    env = mod.UR5eEnv(
        episode_length=10,
        target_pos=target,
        random_targets=True,
        target_low=target,
        target_high=target,
        goal_interval=1,
        success_radius=1e-6,
    )
    state = env.init_state(jax.random.key(0))
    initial_target = state.data.mocap_pos[0]
    state = env.step(state, env.task.home_ctrl)

    assert jnp.allclose(state.data.mocap_pos[0], initial_target)


def test_ur5e_random_targets_wait_for_success_hold_steps() -> None:
    """Random target mode requires consecutive successful hold steps."""
    mod = importlib.import_module("gpc.envs.ur5e")
    target = jnp.array([-0.10, 0.45, 0.50])
    env = mod.UR5eEnv(
        episode_length=10,
        random_targets=True,
        target_low=target,
        target_high=target,
        target_center=target,
        success_radius=999.0,
        success_hold_steps=2,
    )
    state = env.init_state(jax.random.key(0))
    state = env.step(state, env.task.home_ctrl)

    assert state.success_t == 1

    state = env.step(state, env.task.home_ctrl)

    assert state.success_t == 0
