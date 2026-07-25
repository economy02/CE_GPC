import argparse

import mujoco
from flax import nnx
from hydrax.algs import PredictiveSampling
from hydrax.simulation.deterministic import run_interactive as run_sampling

from gpc.architectures import DenoisingMLP
from gpc.envs import DoubleCartPoleEnv
from gpc.policy import Policy
from gpc.sampling import BootstrappedPredictiveSampling
from gpc.testing import test_interactive
from gpc.training import train

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Balance a double inverted pendulum on a cart"
    )
    subparsers = parser.add_subparsers(
        dest="task", help="What to do (choose one)"
    )
    train_parser = subparsers.add_parser(
        "train", help="Train (and save) a generative policy"
    )
    train_parser.add_argument("--num-iters", type=int, default=50)
    train_parser.add_argument("--num-envs", type=int, default=256)
    train_parser.add_argument("--num-epochs", type=int, default=100)
    train_parser.add_argument("--num-videos", type=int, default=0)
    train_parser.add_argument(
        "--log-dir", default="/tmp/gpc_double_cart_pole"
    )
    train_parser.add_argument(
        "--save-file", default="/tmp/double_cart_pole_policy.pkl"
    )

    test_parser = subparsers.add_parser(
        "test", help="Test a generative policy"
    )
    test_parser.add_argument(
        "--policy", default="/tmp/double_cart_pole_policy.pkl"
    )

    sample_parser = subparsers.add_parser(
        "sample", help="Bootstrap sampling-based MPC with a generative policy"
    )
    sample_parser.add_argument(
        "--policy", default="/tmp/double_cart_pole_policy.pkl"
    )
    args = parser.parse_args()

    # Set up the environment and save file
    env = DoubleCartPoleEnv(episode_length=400)

    if args.task == "train":
        # Train the policy and save it to a file
        ctrl = PredictiveSampling(env.task, num_samples=16, noise_level=0.3)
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
            num_policy_samples=16,
            log_dir=args.log_dir,
            num_iters=args.num_iters,
            num_envs=args.num_envs,
            num_epochs=args.num_epochs,
            checkpoint_every=5,
            num_videos=args.num_videos,
        )
        policy.save(args.save_file)
        print(f"Saved policy to {args.save_file}")

    elif args.task == "test":
        # Load the policy from a file and test it interactively
        print(f"Loading policy from {args.policy}")
        policy = Policy.load(args.policy)
        test_interactive(env, policy, inference_timestep=0.1)

    elif args.task == "sample":
        # Use the policy to bootstrap sampling-based MPC
        policy = Policy.load(args.policy)
        ctrl = BootstrappedPredictiveSampling(
            policy,
            env.get_obs,
            inference_timestep=0.01,
            num_policy_samples=4,
            task=env.task,
            num_samples=1,
            noise_level=0.3,
        )
        mj_model = env.task.mj_model
        mj_data = mujoco.MjData(mj_model)
        run_sampling(ctrl, mj_model, mj_data, frequency=50)

    else:
        parser.print_help()
