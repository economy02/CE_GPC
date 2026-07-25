import argparse

import mujoco
import numpy as np
from flax import nnx
from hydrax.algs import PredictiveSampling

from gpc.architectures import DenoisingMLP
from gpc.envs import FrankaEnv
from gpc.policy import Policy
from gpc.sampling import BootstrappedPredictiveSampling
from gpc.testing import (
    _sample_interactive_target,
    run_sampling_interactive,
    test_interactive,
)
from gpc.training import train

if __name__ == "__main__":
    # Parse command-line arguments
    target_parser = argparse.ArgumentParser(add_help=False)
    target_parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.35, 0.0, 0.5),
        help="Fixed end-effector target position",
    )
    target_parser.add_argument(
        "--waypoints",
        type=float,
        nargs="+",
        default=None,
        help="Flat list of XYZ waypoints to cycle through",
    )
    target_parser.add_argument(
        "--random-targets",
        action="store_true",
        help=(
            "Sample a new target after the end-effector reaches the current one"
        ),
    )
    target_parser.add_argument(
        "--target-low",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.20, -0.18, 0.34),
        help="Lower XYZ bound for random targets",
    )
    target_parser.add_argument(
        "--target-high",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.50, 0.18, 0.64),
        help="Upper XYZ bound for random targets",
    )
    target_parser.add_argument(
        "--success-radius",
        type=float,
        default=0.03,
        help="Distance threshold for changing random targets",
    )
    target_parser.add_argument(
        "--success-hold-steps",
        type=int,
        default=20,
        help="Consecutive successful steps before changing random targets",
    )
    target_parser.add_argument(
        "--success-hold-sec",
        type=float,
        default=None,
        help="Seconds to stay within success radius before changing targets",
    )
    target_parser.add_argument(
        "--target-center",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.35, 0.0, 0.50),
        help="Center point for directional random target offsets",
    )
    target_parser.add_argument(
        "--target-radius-min",
        type=float,
        default=0.08,
        help="Minimum directional offset radius for random targets",
    )
    target_parser.add_argument(
        "--target-radius-max",
        type=float,
        default=0.18,
        help="Maximum directional offset radius for random targets",
    )
    target_parser.add_argument(
        "--target-jitter",
        type=float,
        default=0.025,
        help="Uniform XYZ jitter added to directional random targets",
    )
    target_parser.add_argument(
        "--goal-interval",
        type=int,
        default=75,
        help="Number of simulation steps to hold each waypoint",
    )
    target_parser.add_argument(
        "--goal-hold-sec",
        type=float,
        default=None,
        help="Seconds to hold each waypoint; overrides --goal-interval",
    )
    target_parser.add_argument(
        "--episode-length",
        type=int,
        default=150,
        help="Training episode length in simulation steps",
    )
    target_parser.add_argument(
        "--num-iters",
        type=int,
        default=10,
        help="Number of GPC training iterations",
    )
    target_parser.add_argument(
        "--num-envs",
        type=int,
        default=64,
        help="Number of parallel training environments",
    )
    target_parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of sampling-based MPC candidates",
    )
    target_parser.add_argument(
        "--num-policy-samples",
        type=int,
        default=4,
        help="Number of policy-generated MPC candidates",
    )
    target_parser.add_argument(
        "--num-epochs",
        type=int,
        default=20,
        help="Number of policy fitting epochs per iteration",
    )
    target_parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Policy fitting batch size",
    )
    target_parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Policy optimizer learning rate",
    )
    target_parser.add_argument(
        "--noise-level",
        type=float,
        default=0.25,
        help="Sampling-based MPC action noise level",
    )
    target_parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Number of iterations between policy checkpoints",
    )
    target_parser.add_argument(
        "--strategy",
        choices=["policy", "best"],
        default="best",
        help="Action selection strategy during training rollouts",
    )
    target_parser.add_argument(
        "--save-file",
        default="/tmp/franka_policy.pkl",
        help="Path used to save or load the policy",
    )

    parser = argparse.ArgumentParser(
        description="Move a Franka-style arm to a target position",
        parents=[target_parser],
    )
    subparsers = parser.add_subparsers(
        dest="task", help="What to do (choose one)"
    )
    subparsers.add_parser(
        "train",
        help="Train (and save) a generative policy",
        parents=[target_parser],
    )
    subparsers.add_parser(
        "test", help="Test a generative policy", parents=[target_parser]
    )
    subparsers.add_parser(
        "sample",
        help="Bootstrap sampling-based MPC with a generative policy",
        parents=[target_parser],
    )
    args = parser.parse_args()

    waypoints = None
    if args.waypoints is not None:
        if len(args.waypoints) % 3 != 0:
            raise ValueError("--waypoints must contain complete XYZ triples.")
        waypoints = np.array(args.waypoints).reshape((-1, 3))

    # Set up the environment and save file
    env = FrankaEnv(
        episode_length=args.episode_length,
        target_pos=args.target,
        waypoints=waypoints,
        goal_interval=args.goal_interval,
        random_targets=args.random_targets,
        target_low=args.target_low,
        target_high=args.target_high,
        target_center=args.target_center,
        target_radius_min=args.target_radius_min,
        target_radius_max=args.target_radius_max,
        target_jitter=args.target_jitter,
        success_radius=args.success_radius,
        success_hold_steps=args.success_hold_steps,
    )
    if args.goal_hold_sec is not None:
        timestep = env.task.mj_model.opt.timestep
        env.goal_interval = max(1, round(args.goal_hold_sec / timestep))
        print(
            f"Holding each waypoint for {args.goal_hold_sec:.3f}s "
            f"({env.goal_interval} simulation steps)"
        )
    if args.success_hold_sec is not None:
        timestep = env.task.mj_model.opt.timestep
        env.success_hold_steps = max(1, round(args.success_hold_sec / timestep))
        print(
            f"Requiring success for {args.success_hold_sec:.3f}s "
            f"({env.success_hold_steps} simulation steps)"
        )
    save_file = args.save_file

    def make_initial_data() -> mujoco.MjData:
        """Create a MuJoCo state matching the Franka training reset."""
        mj_data = mujoco.MjData(env.task.mj_model)
        mj_data.qpos[:] = env.task.home_qpos
        mj_data.qvel[:] = 0.0
        mj_data.ctrl[:] = env.task.home_ctrl
        if env.random_targets:
            mj_data.mocap_pos[0] = _sample_interactive_target(env)
        else:
            mj_data.mocap_pos[0] = env.target_pos
        mj_data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.task.mj_model, mj_data)
        return mj_data

    if args.task == "train":
        # Train the policy and save it to a file
        ctrl = PredictiveSampling(
            env.task, num_samples=args.num_samples, noise_level=args.noise_level
        )
        net = DenoisingMLP(
            action_size=env.task.model.nu,
            observation_size=env.observation_size,
            horizon=env.task.planning_horizon,
            hidden_layers=[128, 128],
            rngs=nnx.Rngs(0),
        )
        policy = train(
            env,
            ctrl,
            net,
            num_policy_samples=args.num_policy_samples,
            log_dir="/tmp/gpc_franka",
            num_iters=args.num_iters,
            num_envs=args.num_envs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            checkpoint_every=args.checkpoint_every,
            num_videos=0,
            strategy=args.strategy,
        )
        policy.save(save_file)
        print(f"Saved policy to {save_file}")

    elif args.task == "test":
        # Load the policy from a file and test it interactively
        print(f"Loading policy from {save_file}")
        policy = Policy.load(save_file)
        test_interactive(env, policy, make_initial_data())

    elif args.task == "sample":
        # Use the policy to bootstrap sampling-based MPC
        policy = Policy.load(save_file)
        ctrl = BootstrappedPredictiveSampling(
            policy,
            observation_fn=env.get_obs,
            num_policy_samples=args.num_policy_samples,
            warm_start_level=0.8,
            task=env.task,
            num_samples=args.num_samples,
            noise_level=args.noise_level,
        )
        mj_data = make_initial_data()
        run_sampling_interactive(env, ctrl, mj_data, frequency=50)

    else:
        parser.print_help()
