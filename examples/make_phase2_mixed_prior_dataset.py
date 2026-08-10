import argparse
import json
from pathlib import Path

import numpy as np


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load a compressed NPZ dataset."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def direct_subset(data: dict[str, np.ndarray], robot: str) -> dict[str, np.ndarray]:
    """Convert Phase 1 direct reaching samples to Phase 2 hidden schema."""
    mask = data["robot_name"] == robot
    obs = np.asarray(data["obs"][mask], dtype=np.float32)
    n = obs.shape[0]
    goal = np.asarray(data["goal"][mask], dtype=np.float32)
    current_ee = obs[:, :3]
    return {
        "obs": obs,
        "y": np.asarray(data["y"][mask], dtype=np.float32),
        "ee_pos": np.asarray(data["ee_pos"][mask], dtype=np.float32),
        "current_ee": current_ee,
        "waypoint": goal.copy(),
        "goal": goal,
        "active_target": goal.copy(),
        "phase": np.full((n,), -1, dtype=np.int32),
        "cost": np.asarray(data["cost"][mask], dtype=np.float32),
        "start_active_distance": np.asarray(
            data["start_distance"][mask], dtype=np.float32
        ),
        "best_active_final_distance": np.asarray(
            data["best_final_distance"][mask], dtype=np.float32
        ),
        "step": np.zeros((n,), dtype=np.int32),
        "robot_id": np.asarray(data["robot_id"][mask], dtype=np.int32),
        "robot_name": np.asarray(data["robot_name"][mask]),
    }


def take_count(
    arrays: dict[str, np.ndarray],
    count: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Take up to count shuffled samples from a dataset."""
    n = arrays["obs"].shape[0]
    count = min(count, n) if count > 0 else n
    idx = rng.choice(np.arange(n), size=count, replace=False)
    return {key: value[idx] for key, value in arrays.items()}


def concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate datasets with matching keys."""
    keys = chunks[0].keys()
    return {key: np.concatenate([chunk[key] for chunk in chunks], axis=0) for key in keys}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create mixed direct/above-prior Phase 2 dataset."
    )
    parser.add_argument(
        "--direct-dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all_lite6_relaxed.npz"),
    )
    parser.add_argument("--direct-robot", default="franka")
    parser.add_argument(
        "--above-dataset",
        type=Path,
        default=Path("recordings/phase2_waypoint_hidden_dataset_ur5e_above_phase0.npz"),
    )
    parser.add_argument("--above-robot", default="ur5e")
    parser.add_argument(
        "--samples-per-source",
        type=int,
        default=160,
        help="Use 0 to keep all samples from each source.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/phase2_mixed_franka_direct_ur5e_above_phase0.npz"),
    )
    return parser.parse_args()


def main() -> None:
    """Build the mixed prior transfer dataset."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    direct = direct_subset(load_npz(args.direct_dataset), args.direct_robot)
    above_data = load_npz(args.above_dataset)
    above_mask = above_data["robot_name"] == args.above_robot
    above = {
        key: value[above_mask]
        for key, value in above_data.items()
        if key != "metadata"
    }

    direct = take_count(direct, args.samples_per_source, rng)
    above = take_count(above, args.samples_per_source, rng)
    dataset = concat([direct, above])
    order = rng.permutation(dataset["obs"].shape[0])
    dataset = {key: value[order] for key, value in dataset.items()}

    metadata = {
        "direct_dataset": str(args.direct_dataset),
        "direct_robot": args.direct_robot,
        "above_dataset": str(args.above_dataset),
        "above_robot": args.above_robot,
        "samples_per_source": args.samples_per_source,
        "samples": int(dataset["obs"].shape[0]),
        "obs_schema": ["current_ee", "goal", "goal-current_ee"],
        "purpose": (
            "Direct reaching data from one robot mixed with hidden above-goal "
            "prior data from another robot."
        ),
        "robot_counts": {
            robot: int(np.sum(dataset["robot_name"] == robot))
            for robot in sorted(set(dataset["robot_name"].tolist()))
        },
        "phase_counts": {
            str(int(value)): int(np.sum(dataset["phase"] == value))
            for value in sorted(set(dataset["phase"].tolist()))
        },
    }
    dataset["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)
    print("Mixed prior dataset")
    print(f"samples: {metadata['samples']}")
    print(f"robot_counts: {metadata['robot_counts']}")
    print(f"phase_counts: {metadata['phase_counts']}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
