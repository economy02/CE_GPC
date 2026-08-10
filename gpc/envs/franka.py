from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import mujoco
from hydrax.task_base import Task
from mujoco import mjx

from gpc.envs import SimulatorState, TrainingEnv


class FrankaTask(Task):
    """Franka end-effector reaching task."""

    home_qpos = jnp.array(
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
    )
    home_ctrl = jnp.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04])

    def __init__(
        self,
        model_path: str | Path,
        planning_horizon: int = 20,
        sim_steps_per_control_step: int = 1,
    ) -> None:
        """Load the MuJoCo model and initialize the task interface."""
        mj_model = mujoco.MjModel.from_xml_path(str(model_path))
        super().__init__(
            mj_model,
            planning_horizon=planning_horizon,
            sim_steps_per_control_step=sim_steps_per_control_step,
            trace_sites=["gripper"],
        )
        self.gripper_site_id = mujoco.mj_name2id(
            mj_model, mujoco.mjtObj.mjOBJ_SITE, "gripper"
        )
        self.eef_site_id = self.gripper_site_id
        self.joint_lower = jnp.array(mj_model.jnt_range[:7, 0])
        self.joint_upper = jnp.array(mj_model.jnt_range[:7, 1])

    def running_cost(self, state: mjx.Data, control: jax.Array) -> jax.Array:
        """Penalize target error, posture, velocity, and control effort."""
        position_err = self._get_position_err(state)
        posture_err = state.qpos - self.home_qpos
        control_err = control - self.home_ctrl

        distance = jnp.linalg.norm(position_err)
        near_target = jnp.exp(-jnp.square(distance / 0.06))

        arm_qpos = state.qpos[:7]
        lower_margin = arm_qpos - (self.joint_lower + 0.12)
        upper_margin = (self.joint_upper - 0.12) - arm_qpos
        joint_limit_cost = jnp.sum(jnp.square(jnp.minimum(lower_margin, 0.0)))
        joint_limit_cost += jnp.sum(jnp.square(jnp.minimum(upper_margin, 0.0)))

        position_cost = 150.0 * jnp.sum(jnp.square(position_err))
        position_cost += 20.0 * distance
        posture_cost = 0.06 * jnp.sum(jnp.square(posture_err[:7]))
        finger_cost = 0.2 * jnp.sum(jnp.square(state.qpos[7:] - 0.04))
        velocity_cost = (0.03 + 0.35 * near_target) * jnp.sum(
            jnp.square(state.qvel)
        )
        control_cost = (0.01 + 0.02 * near_target) * jnp.sum(
            jnp.square(control_err)
        )
        return (
            position_cost
            + posture_cost
            + finger_cost
            + 4.0 * joint_limit_cost
            + velocity_cost
            + control_cost
        )

    def terminal_cost(self, state: mjx.Data) -> jax.Array:
        """Penalize terminal target error."""
        position_err = self._get_position_err(state)
        distance = jnp.linalg.norm(position_err)
        return 700.0 * jnp.sum(jnp.square(position_err)) + 60.0 * distance

    def _get_position_err(self, state: mjx.Data) -> jax.Array:
        """Position of the end-effector relative to the target."""
        gripper_pos = state.site_xpos[self.gripper_site_id]
        return gripper_pos - state.mocap_pos[0]


class FrankaEnv(TrainingEnv):
    """Training environment for a Franka-style MuJoCo model."""

    def __init__(
        self,
        episode_length: int,
        model_path: str | Path | None = None,
        planning_horizon: int = 20,
        target_pos: Sequence[float] = (0.35, 0.0, 0.5),
        target_offset: Sequence[float] | None = None,
        waypoints: Sequence[Sequence[float]] | None = None,
        goal_interval: int = 75,
        random_targets: bool = False,
        target_low: Sequence[float] = (0.20, -0.18, 0.34),
        target_high: Sequence[float] = (0.50, 0.18, 0.64),
        target_center: Sequence[float] = (0.35, 0.0, 0.50),
        target_radius_min: float = 0.08,
        target_radius_max: float = 0.18,
        target_jitter: float = 0.025,
        qpos_noise_scale: float = 0.05,
        qvel_noise_scale: float = 0.02,
        success_radius: float = 0.03,
        success_hold_steps: int = 20,
    ) -> None:
        """Set up the Franka training environment."""
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[1]
                / "models"
                / "franka_emika_panda"
                / "mjx_scene.xml"
            )

        super().__init__(
            task=FrankaTask(
                model_path=model_path, planning_horizon=planning_horizon
            ),
            episode_length=episode_length,
        )
        if target_offset is not None:
            target_pos = self.home_eef_pos() + jnp.array(target_offset)
            waypoints = None
        if waypoints is None:
            waypoints = [target_pos]
        self.waypoints = jnp.array(waypoints)
        self.goal_interval = goal_interval
        self.target_pos = self.waypoints[0]
        self.random_targets = random_targets
        self.target_low = jnp.array(target_low)
        self.target_high = jnp.array(target_high)
        self.target_center = jnp.array(target_center)
        self.target_radius_min = target_radius_min
        self.target_radius_max = target_radius_max
        self.target_jitter = target_jitter
        self.qpos_noise_scale = qpos_noise_scale
        self.qvel_noise_scale = qvel_noise_scale
        self.success_radius = success_radius
        self.success_hold_steps = success_hold_steps

    def home_eef_pos(self) -> jax.Array:
        """Return the home-pose end-effector position."""
        data = mujoco.MjData(self.task.mj_model)
        data.qpos[:] = self.task.home_qpos
        data.qvel[:] = 0.0
        data.ctrl[:] = self.task.home_ctrl
        mujoco.mj_forward(self.task.mj_model, data)
        return jnp.array(data.site_xpos[self.task.eef_site_id])

    def sample_target(self, rng: jax.Array) -> jax.Array:
        """Sample a target from directional offsets around home."""
        dir_rng, radius_rng, jitter_rng = jax.random.split(rng, 3)
        directions = jnp.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ]
        )
        direction = directions[jax.random.randint(dir_rng, (), 0, 6)]
        radius = jax.random.uniform(
            radius_rng,
            (),
            minval=self.target_radius_min,
            maxval=self.target_radius_max,
        )
        jitter = jax.random.uniform(
            jitter_rng,
            (3,),
            minval=-self.target_jitter,
            maxval=self.target_jitter,
        )
        target = self.target_center + radius * direction + jitter
        return jnp.clip(target, self.target_low, self.target_high)

    def _target_for_step(self, step: int) -> jax.Array:
        """Return the active waypoint for a simulation step."""
        waypoint_idx = (step // self.goal_interval) % self.waypoints.shape[0]
        return self.waypoints[waypoint_idx]

    def reset(self, data: mjx.Data, rng: jax.Array) -> mjx.Data:
        """Reset the simulator to start a new episode."""
        rng, pos_rng, vel_rng = jax.random.split(rng, 3)

        qpos_noise = jax.random.uniform(
            pos_rng,
            (7,),
            minval=-self.qpos_noise_scale,
            maxval=self.qpos_noise_scale,
        )
        qpos = self.task.home_qpos + jnp.concatenate([qpos_noise, jnp.zeros(2)])
        qvel = jax.random.uniform(
            vel_rng,
            (self.task.model.nv,),
            minval=-self.qvel_noise_scale,
            maxval=self.qvel_noise_scale,
        )
        target = jax.lax.cond(
            self.random_targets,
            lambda _: self.sample_target(rng),
            lambda _: self.target_pos,
            operand=None,
        )
        mocap_pos = data.mocap_pos.at[0].set(target)
        mocap_quat = data.mocap_quat.at[0].set(jnp.array([1.0, 0.0, 0.0, 0.0]))

        return data.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=self.task.home_ctrl,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )

    def get_obs(self, data: mjx.Data) -> jax.Array:
        """Observe robot state and end-effector target error."""
        return jnp.concatenate(
            [
                data.qpos - self.task.home_qpos,
                data.qvel,
                self.task._get_position_err(data),
            ]
        )

    @property
    def observation_size(self) -> int:
        """The size of the observation space."""
        return int(self.task.model.nq + self.task.model.nv + 3)

    def goal_reached(self, state: SimulatorState) -> bool:
        """Random-target mode updates goals only after close target contact."""
        return self.random_targets & (
            state.success_t >= self.success_hold_steps
        )

    def update_goal(self, data: mjx.Data, rng: jax.Array) -> mjx.Data:
        """Sample a new target in random-target mode."""
        mocap_pos = data.mocap_pos.at[0].set(self.sample_target(rng))
        return data.replace(mocap_pos=mocap_pos)

    def step(self, state: SimulatorState, action: jax.Array) -> SimulatorState:
        """Take a simulation step and update the active waypoint."""
        if self.random_targets:
            stepped_state = jax.lax.cond(
                self.episode_over(state),
                lambda _: self._reset_state(state),
                lambda _: state.replace(
                    data=mjx.step(
                        self.task.model, state.data.replace(ctrl=action)
                    ),
                    t=state.t + 1,
                    goal_t=state.goal_t + 1,
                ),
                operand=None,
            )
            position_err = self.task._get_position_err(stepped_state.data)
            is_success = jnp.linalg.norm(position_err) < self.success_radius
            next_state = stepped_state.replace(
                success_t=jnp.where(is_success, stepped_state.success_t + 1, 0)
            )
            return jax.lax.cond(
                self.goal_reached(next_state),
                lambda _: self._update_goal(next_state),
                lambda _: next_state,
                operand=None,
            )

        next_state = super().step(state, action)
        mocap_pos = next_state.data.mocap_pos.at[0].set(
            self._target_for_step(next_state.t)
        )
        return next_state.replace(
            data=next_state.data.replace(mocap_pos=mocap_pos)
        )
