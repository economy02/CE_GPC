import importlib

import jax
import jax.numpy as jnp
import mujoco

from gpc.testing import _update_interactive_target


def test_franka_env_imports() -> None:
    """FrankaEnv is importable from its environment module."""
    mod = importlib.import_module("gpc.envs.franka")
    assert mod.FrankaEnv.__name__ == "FrankaEnv"


def test_franka_model_loads() -> None:
    """The bundled Franka MuJoCo model has the expected robot dimensions."""
    model = mujoco.MjModel.from_xml_path(
        "gpc/models/franka_emika_panda/mjx_scene.xml"
    )

    assert model.nq == 9
    assert model.nv == 9
    assert model.nu == 8
    assert model.nmocap == 1


def test_franka_env_uses_fixed_target() -> None:
    """Reset places the mocap target at the configured fixed target."""
    mod = importlib.import_module("gpc.envs.franka")
    target = jnp.array([0.4, 0.1, 0.5])
    env = mod.FrankaEnv(episode_length=10, target_pos=target)

    state = env.init_state(jax.random.PRNGKey(0))

    assert jnp.allclose(state.data.mocap_pos[0], target)
    assert env.observation_size == 21


def test_franka_env_cycles_waypoints() -> None:
    """Waypoint target changes after the configured interval."""
    mod = importlib.import_module("gpc.envs.franka")
    waypoints = jnp.array([[0.35, 0.2, 0.5], [0.35, -0.2, 0.5]])
    env = mod.FrankaEnv(episode_length=10, waypoints=waypoints, goal_interval=2)
    state = env.init_state(jax.random.PRNGKey(0))
    action = env.task.home_ctrl

    assert jnp.allclose(state.data.mocap_pos[0], waypoints[0])
    state = env.step(state, action)
    assert jnp.allclose(state.data.mocap_pos[0], waypoints[0])
    state = env.step(state, action)
    assert jnp.allclose(state.data.mocap_pos[0], waypoints[1])


def test_interactive_target_update_cycles_waypoints() -> None:
    """Interactive MuJoCo loops update mocap target from waypoints."""
    mod = importlib.import_module("gpc.envs.franka")
    waypoints = jnp.array([[0.35, 0.2, 0.5], [0.35, -0.2, 0.5]])
    env = mod.FrankaEnv(episode_length=10, waypoints=waypoints, goal_interval=2)
    mj_data = mujoco.MjData(env.task.mj_model)

    mj_data.time = 0.0
    _update_interactive_target(env, mj_data)
    assert jnp.allclose(mj_data.mocap_pos[0], waypoints[0])

    mj_data.time = 2 * env.task.mj_model.opt.timestep
    _update_interactive_target(env, mj_data)
    assert jnp.allclose(mj_data.mocap_pos[0], waypoints[1])


def test_franka_random_targets_reset_within_bounds() -> None:
    """Random target reset samples from the configured workspace."""
    mod = importlib.import_module("gpc.envs.franka")
    low = jnp.array([0.20, -0.18, 0.34])
    high = jnp.array([0.50, 0.18, 0.64])
    env = mod.FrankaEnv(
        episode_length=10,
        random_targets=True,
        target_low=low,
        target_high=high,
    )
    state = env.init_state(jax.random.PRNGKey(0))

    assert jnp.all(state.data.mocap_pos[0] >= low)
    assert jnp.all(state.data.mocap_pos[0] <= high)


def test_franka_random_targets_wait_for_success_hold_steps() -> None:
    """Random target mode requires consecutive successful hold steps."""
    mod = importlib.import_module("gpc.envs.franka")
    target = jnp.array([0.35, 0.0, 0.50])
    env = mod.FrankaEnv(
        episode_length=10,
        random_targets=True,
        target_low=target,
        target_high=target,
        target_center=target,
        success_radius=999.0,
        success_hold_steps=2,
    )
    state = env.init_state(jax.random.PRNGKey(0))
    state = env.step(state, env.task.home_ctrl)

    assert state.success_t == 1

    state = env.step(state, env.task.home_ctrl)

    assert state.success_t == 0
