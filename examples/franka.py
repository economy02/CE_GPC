import argparse

import mujoco
import numpy as np
from flax import nnx
from hydrax.algs import MPPI, PredictiveSampling

from gpc.architectures import DenoisingCNN, DenoisingMLP
from gpc.envs import FrankaEnv
from gpc.policy import Policy
from gpc.sampling import BootstrappedMPPI, BootstrappedPredictiveSampling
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
        "--target-offset",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        default=None,
        help="Target offset from the home-pose end-effector position",
    )
    target_parser.add_argument(
        "--fixed-reach",
        action="store_true",
        help="Use deterministic home reset and a single fixed reaching target",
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
        "--qpos-noise-scale",
        type=float,
        default=0.05,
        help="Uniform joint-position reset noise scale in radians",
    )
    target_parser.add_argument(
        "--qvel-noise-scale",
        type=float,
        default=0.02,
        help="Uniform joint-velocity reset noise scale",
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
        "--planning-horizon",
        type=int,
        default=20,
        help="Number of control knots optimized by the sampling controller",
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
        "--policy-net",
        choices=["mlp", "cnn"],
        default="cnn",
        help="Policy architecture used for training",
    )
    target_parser.add_argument(
        "--noise-level",
        type=float,
        default=0.08,
        help="Sampling-based MPC action noise level",
    )
    target_parser.add_argument(
        "--temperature",
        type=float,
        default=0.08,
        help="MPPI soft-min temperature",
    )
    target_parser.add_argument(
        "--controller",
        choices=["mppi", "predictive"],
        default="mppi",
        help="Sampling-based controller used for train/spc/sample",
    )
    target_parser.add_argument(
        "--exploration-noise-level",
        type=float,
        default=0.0,
        help="Gaussian action noise added during training rollouts",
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
    target_parser.add_argument(
        "--max-action-delta",
        type=float,
        default=None,
        help="Optional per-step action change limit for policy-only testing",
    )
    target_parser.add_argument(
        "--inference-timestep",
        type=float,
        default=0.05,
        help="Flow integration step size for policy-only testing",
    )
    target_parser.add_argument(
        "--test-warm-start-level",
        type=float,
        default=1.0,
        help="Warm-start level for policy-only testing",
    )
    target_parser.add_argument(
        "--warm-start-level",
        type=float,
        default=0.9,
        help="Warm-start level for policy samples in bootstrapped controllers",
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
    subparsers.add_parser(
        "spc",
        help="Run sampling-based MPC without a learned policy",
        parents=[target_parser],
    )
    args = parser.parse_args()

    if args.fixed_reach:
        args.random_targets = False
        args.qpos_noise_scale = 0.0
        args.qvel_noise_scale = 0.0
        args.success_hold_steps = 1

    waypoints = None
    if args.waypoints is not None:
        if args.target_offset is not None:
            raise ValueError("--waypoints and --target-offset are exclusive.")
        if len(args.waypoints) % 3 != 0:
            raise ValueError("--waypoints must contain complete XYZ triples.")
        waypoints = np.array(args.waypoints).reshape((-1, 3))

    # Set up the environment and save file
    env = FrankaEnv(
        episode_length=args.episode_length,
        planning_horizon=args.planning_horizon,
        target_pos=args.target,
        target_offset=args.target_offset,
        waypoints=waypoints,
        goal_interval=args.goal_interval,
        random_targets=args.random_targets,
        target_low=args.target_low,
        target_high=args.target_high,
        target_center=args.target_center,
        target_radius_min=args.target_radius_min,
        target_radius_max=args.target_radius_max,
        target_jitter=args.target_jitter,
        qpos_noise_scale=args.qpos_noise_scale,
        qvel_noise_scale=args.qvel_noise_scale,
        success_radius=args.success_radius,
        success_hold_steps=args.success_hold_steps,
    )
    print(
        "Fixed target setup: "
        f"home_eef={np.array(env.home_eef_pos())}, "
        f"target={np.array(env.target_pos)}, "
        f"offset={np.array(env.target_pos - env.home_eef_pos())}"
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

    def make_controller():
        """Create the configured sampling-based controller."""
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

    if args.task == "train":
        # Train the policy and save it to a file
        ctrl = make_controller()
        if args.policy_net == "cnn":
            net = DenoisingCNN(
                action_size=env.task.model.nu,
                observation_size=env.observation_size,
                horizon=env.task.planning_horizon,
                feature_dims=(128, 128, 128),
                timestep_embedding_dim=64,
                rngs=nnx.Rngs(0),
            )
        else:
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
            exploration_noise_level=args.exploration_noise_level,
            num_videos=0,
            strategy=args.strategy,
        )
        policy.save(save_file)
        print(f"Saved policy to {save_file}")

    elif args.task == "test":
        # Load the policy from a file and test it interactively
        print(f"Loading policy from {save_file}")
        policy = Policy.load(save_file)
        test_interactive(
            env,
            policy,
            make_initial_data(),
            inference_timestep=args.inference_timestep,
            warm_start_level=args.test_warm_start_level,
            max_action_delta=args.max_action_delta,
        )

    elif args.task == "sample":
        # Use the policy to bootstrap sampling-based MPC
        policy = Policy.load(save_file)
        if args.controller == "mppi":
            ctrl = BootstrappedMPPI(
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
        else:
            ctrl = BootstrappedPredictiveSampling(
                policy,
                observation_fn=env.get_obs,
                num_policy_samples=args.num_policy_samples,
                warm_start_level=args.warm_start_level,
                task=env.task,
                num_samples=args.num_samples,
                noise_level=args.noise_level,
            )
        mj_data = make_initial_data()
        run_sampling_interactive(env, ctrl, mj_data, frequency=50)

    elif args.task == "spc":
        # Run plain sampling-based MPC before involving the learned policy.
        ctrl = make_controller()
        mj_data = make_initial_data()
        run_sampling_interactive(env, ctrl, mj_data, frequency=50)

    else:
        parser.print_help()
