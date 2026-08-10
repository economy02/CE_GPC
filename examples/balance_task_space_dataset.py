import argparse
import json
from pathlib import Path

import numpy as np


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load a compressed NPZ dataset into memory."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Balance a task-space dataset by sampling the same number "
        "of examples per robot."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all_lite6_relaxed.npz"),
    )
    parser.add_argument(
        "--robots",
        nargs="+",
        default=["franka", "lite6", "ur5e"],
    )
    parser.add_argument(
        "--samples-per-robot",
        type=int,
        default=0,
        help="Samples per robot. 0 uses the minimum available count.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all_balanced.npz"),
    )
    return parser.parse_args()


def main() -> None:
    """Create and save a balanced dataset."""
    args = parse_args()
    data = load_npz(args.dataset)
    robot_name = data["robot_name"]
    rng = np.random.default_rng(args.seed)

    available = {
        robot: np.flatnonzero(robot_name == robot)
        for robot in args.robots
    }
    missing = [robot for robot, idx in available.items() if len(idx) == 0]
    if missing:
        raise ValueError(f"No samples found for robots: {missing}")

    if args.samples_per_robot > 0:
        sample_count = args.samples_per_robot
    else:
        sample_count = min(len(idx) for idx in available.values())

    selected = []
    for robot, idx in available.items():
        if len(idx) < sample_count:
            raise ValueError(
                f"Robot {robot} has only {len(idx)} samples, "
                f"cannot take {sample_count}."
            )
        selected.append(rng.choice(idx, size=sample_count, replace=False))

    indices = np.concatenate(selected)
    rng.shuffle(indices)

    output = {}
    for key, value in data.items():
        if key == "metadata":
            continue
        output[key] = value[indices]

    metadata = {
        "source_dataset": str(args.dataset),
        "robots": args.robots,
        "samples_per_robot": int(sample_count),
        "seed": args.seed,
        "samples": int(len(indices)),
        "robot_counts": {
            robot: int(np.sum(output["robot_name"] == robot))
            for robot in sorted(set(output["robot_name"].tolist()))
        },
    }
    output["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)

    print("Balanced dataset")
    for robot, count in metadata["robot_counts"].items():
        print(f"{robot}: {count}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
