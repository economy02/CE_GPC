import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from gpc.architectures import DenoisingMLP


ROBOT_IDS = {
    "franka": 0,
    "lite6": 1,
    "ur5e": 2,
}


def parse_hidden_layers(value: str) -> list[int]:
    """Parse comma-separated hidden layer sizes."""
    return [int(item) for item in value.split(",") if item]


def load_dataset(
    path: Path,
    robots: Sequence[str],
    train_fraction: float,
    seed: int,
) -> dict[str, jax.Array]:
    """Load, filter, normalize, and split a task-space dataset."""
    with np.load(path, allow_pickle=False) as data:
        obs = np.asarray(data["obs"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32)
        cost = np.asarray(data["cost"], dtype=np.float32)
        robot_name = np.asarray(data["robot_name"])

    if robots:
        mask = np.zeros(robot_name.shape, dtype=bool)
        for robot in robots:
            mask |= robot_name == robot
        obs = obs[mask]
        y = y[mask]
        cost = cost[mask]
        robot_name = robot_name[mask]

    rng = np.random.default_rng(seed)
    indices = rng.permutation(obs.shape[0])
    obs = obs[indices]
    y = y[indices]
    cost = cost[indices]
    robot_name = robot_name[indices]

    split = max(1, int(obs.shape[0] * train_fraction))
    split = min(split, obs.shape[0] - 1)

    obs_mean = obs[:split].mean(axis=0)
    obs_std = obs[:split].std(axis=0) + 1e-6
    y_scale = np.max(np.abs(y[:split])) + 1e-6

    return {
        "train_obs": jnp.asarray((obs[:split] - obs_mean) / obs_std),
        "train_y": jnp.asarray(y[:split] / y_scale),
        "train_cost": jnp.asarray(cost[:split]),
        "val_obs": jnp.asarray((obs[split:] - obs_mean) / obs_std),
        "val_y": jnp.asarray(y[split:] / y_scale),
        "val_cost": jnp.asarray(cost[split:]),
        "raw_val_obs": jnp.asarray(obs[split:]),
        "raw_val_y": jnp.asarray(y[split:]),
        "obs_mean": jnp.asarray(obs_mean),
        "obs_std": jnp.asarray(obs_std),
        "y_scale": jnp.asarray(y_scale),
        "robot_name": robot_name,
    }


def flow_loss(
    model: nnx.Module,
    obs: jax.Array,
    target: jax.Array,
    noise: jax.Array,
    t: jax.Array,
    weight: jax.Array,
    sigma_min: float,
) -> jax.Array:
    """Flow matching loss for task-space trajectories."""
    alpha = 1.0 - sigma_min
    noised = t[:, None] * target + (1.0 - alpha * t[:, None]) * noise
    velocity_target = target - alpha * noise
    pred = model(noised, obs, t)
    per_sample_loss = jnp.mean(jnp.square(pred - velocity_target), axis=(1, 2))
    return jnp.mean(weight * per_sample_loss)


def generate(
    model: nnx.Module,
    obs: jax.Array,
    rng: jax.Array,
    horizon: int,
    dt: float,
) -> jax.Array:
    """Generate normalized task-space trajectories with flow integration."""
    y = jax.random.normal(rng, (obs.shape[0], horizon, 3))

    def _step(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y, t = carry
        batch_t = jnp.full((obs.shape[0], 1), t)
        y = y + dt * model(y, obs, batch_t)
        return jnp.clip(y, -1.5, 1.5), t + dt

    y, _ = jax.lax.while_loop(
        lambda carry: carry[1] < 1.0,
        _step,
        (y, jnp.array(0.0)),
    )
    return y


def rollout_metrics(obs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute task-space sanity metrics for generated trajectories."""
    current_ee = obs[:, :3]
    goal = obs[:, 3:6]
    goal_vec = goal - current_ee
    endpoint = y[:, -1]
    start_distance = np.linalg.norm(goal_vec, axis=1)
    final_distance = np.linalg.norm(goal_vec - endpoint, axis=1)
    improvement = start_distance - final_distance
    cosine = np.sum(endpoint * goal_vec, axis=1) / (
        np.linalg.norm(endpoint, axis=1) * np.linalg.norm(goal_vec, axis=1)
        + 1e-8
    )
    return {
        "mean_start_distance": float(np.mean(start_distance)),
        "mean_final_distance": float(np.mean(final_distance)),
        "mean_improvement": float(np.mean(improvement)),
        "positive_improvement_fraction": float(np.mean(improvement > 0.0)),
        "mean_goal_cosine": float(np.mean(cosine)),
    }


def save_checkpoint(
    path: Path,
    model: nnx.Module,
    stats: dict[str, Any],
) -> None:
    """Save the trained task-space flow model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        cloudpickle.dump({"model": model, "stats": stats}, f)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a shared task-space flow policy."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all.npz"),
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        choices=sorted(ROBOT_IDS),
        default=["franka", "ur5e"],
        help="Robots to train on. Omit lite6 initially for a cleaner baseline.",
    )
    parser.add_argument("--num-iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--hidden-layers",
        type=parse_hidden_layers,
        default=parse_hidden_layers("256,256"),
    )
    parser.add_argument("--train-fraction", type=float, default=0.85)
    parser.add_argument("--sigma-min", type=float, default=1e-2)
    parser.add_argument("--cost-weighted", action="store_true")
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--inference-dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--save-file",
        type=Path,
        default=Path("recordings/task_space_flow_policy.pkl"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("recordings/task_space_flow_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Train a small shared Flow Matching model for task-space trajectories."""
    args = parse_args()
    data = load_dataset(
        args.dataset,
        args.robots,
        args.train_fraction,
        args.seed,
    )
    horizon = int(data["train_y"].shape[1])
    obs_size = int(data["train_obs"].shape[1])

    model = DenoisingMLP(
        action_size=3,
        observation_size=obs_size,
        horizon=horizon,
        hidden_layers=args.hidden_layers,
        rngs=nnx.Rngs(args.seed),
    )
    optimizer = nnx.Optimizer(
        model,
        optax.adamw(args.learning_rate),
        wrt=nnx.Param,
    )

    if args.cost_weighted:
        train_weight = 1.0 / (data["train_cost"] + 1e-3)
        train_weight = train_weight / jnp.mean(train_weight)
    else:
        train_weight = jnp.ones_like(data["train_cost"])

    @nnx.jit
    def train_step(
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        rng, batch_rng, noise_rng, t_rng = jax.random.split(rng, 4)
        idx = jax.random.randint(
            batch_rng,
            (args.batch_size,),
            0,
            data["train_obs"].shape[0],
        )
        obs = data["train_obs"][idx]
        target = data["train_y"][idx]
        weight = train_weight[idx]
        noise = jax.random.normal(noise_rng, target.shape)
        t = jax.random.uniform(t_rng, (args.batch_size, 1))
        loss, grad = nnx.value_and_grad(flow_loss)(
            model,
            obs,
            target,
            noise,
            t,
            weight,
            args.sigma_min,
        )
        optimizer.update(model, grad)
        return rng, loss

    @nnx.jit
    def eval_loss(model: nnx.Module, rng: jax.Array) -> jax.Array:
        rng, noise_rng, t_rng = jax.random.split(rng, 3)
        noise = jax.random.normal(noise_rng, data["val_y"].shape)
        t = jax.random.uniform(t_rng, (data["val_y"].shape[0], 1))
        weight = jnp.ones((data["val_y"].shape[0],))
        return flow_loss(
            model,
            data["val_obs"],
            data["val_y"],
            noise,
            t,
            weight,
            args.sigma_min,
        )

    @nnx.jit
    def sample_model(model: nnx.Module, obs: jax.Array, rng: jax.Array) -> jax.Array:
        return generate(model, obs, rng, horizon, args.inference_dt)

    rng = jax.random.key(args.seed)
    print(
        "Training task-space flow:"
        f" robots={','.join(args.robots)}"
        f" train={data['train_obs'].shape[0]}"
        f" val={data['val_obs'].shape[0]}"
        f" horizon={horizon}",
        flush=True,
    )

    last_loss = None
    for i in range(args.num_iters):
        rng, loss_rng = jax.random.split(rng)
        rng, last_loss = train_step(model, optimizer, loss_rng)
        if (i + 1) % args.log_every == 0 or i == 0:
            rng, eval_rng = jax.random.split(rng)
            val_loss = eval_loss(model, eval_rng)
            last_loss.block_until_ready()
            val_loss.block_until_ready()
            print(
                f"{i + 1:05d}/{args.num_iters}"
                f" train_loss={float(last_loss):.6f}"
                f" val_loss={float(val_loss):.6f}",
                flush=True,
            )

    sample_n = min(args.sample_count, data["val_obs"].shape[0])
    rng, sample_rng = jax.random.split(rng)
    generated = sample_model(model, data["val_obs"][:sample_n], sample_rng)
    generated = np.asarray(generated * data["y_scale"])
    raw_obs = np.asarray(data["raw_val_obs"][:sample_n])
    raw_target = np.asarray(data["raw_val_y"][:sample_n])
    generated_metrics = rollout_metrics(raw_obs, generated)
    target_metrics = rollout_metrics(raw_obs, raw_target)

    stats = {
        "robots": args.robots,
        "train_size": int(data["train_obs"].shape[0]),
        "val_size": int(data["val_obs"].shape[0]),
        "horizon": horizon,
        "obs_size": obs_size,
        "y_scale": float(data["y_scale"]),
        "final_train_loss": float(last_loss),
        "generated_metrics": generated_metrics,
        "target_metrics": target_metrics,
    }
    save_checkpoint(
        args.save_file,
        model,
        {
            **stats,
            "obs_mean": np.asarray(data["obs_mean"]),
            "obs_std": np.asarray(data["obs_std"]),
            "y_scale": float(data["y_scale"]),
            "inference_dt": args.inference_dt,
        },
    )
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w") as f:
        json.dump(stats, f, indent=2, sort_keys=True)

    print("\nGenerated sanity")
    print(
        f"target improve={target_metrics['mean_improvement']:.4f} "
        f"cos={target_metrics['mean_goal_cosine']:.3f}"
    )
    print(
        f"model  improve={generated_metrics['mean_improvement']:.4f} "
        f"cos={generated_metrics['mean_goal_cosine']:.3f}"
    )
    print(f"\nWrote {args.save_file}")
    print(f"Wrote {args.summary_json}")


if __name__ == "__main__":
    main()
