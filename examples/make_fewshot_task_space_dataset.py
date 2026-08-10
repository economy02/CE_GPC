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
        description="Create a task-space dataset with full source robots and "
        "few-shot target robot samples."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_all_lite6_relaxed.npz"),
    )
    parser.add_argument(
        "--source-robots",
        nargs="+",
        default=["franka", "ur5e"],
        help="Robots to keep fully.",
    )
    parser.add_argument(
        "--target-robot",
        default="lite6",
        help="Robot to keep only as few-shot calibration data.",
    )
    parser.add_argument(
        "--target-fraction",
        type=float,
        default=0.10,
        help="Fraction of target-robot samples to keep.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=0,
        help="Exact number of target-robot samples to keep. Overrides fraction.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/task_space_mppi_dataset_franka_ur5e_lite6_fewshot.npz"),
    )
    return parser.parse_args()


def main() -> None:
    """Write a source-full plus target-few-shot dataset."""
    args = parse_args()
    data = load_npz(args.dataset)
    robot_name = data["robot_name"]
    rng = np.random.default_rng(args.seed)

    source_mask = np.zeros(robot_name.shape, dtype=bool)
    for robot in args.source_robots:
        source_mask |= robot_name == robot

    target_idx = np.flatnonzero(robot_name == args.target_robot)
    if args.target_count > 0:
        target_count = min(args.target_count, len(target_idx))
    else:
        target_count = int(round(len(target_idx) * args.target_fraction))
    target_keep = (
        rng.choice(target_idx, size=target_count, replace=False)
        if target_count > 0
        else np.array([], dtype=int)
    )

    keep = source_mask.copy()
    keep[target_keep] = True
    kept_indices = np.flatnonzero(keep)
    rng.shuffle(kept_indices)

    output = {}
    for key, value in data.items():
        if key == "metadata":
            continue
        output[key] = value[kept_indices]

    metadata = {
        "source_dataset": str(args.dataset),
        "source_robots": args.source_robots,
        "target_robot": args.target_robot,
        "target_fraction": args.target_fraction,
        "target_count": int(target_count),
        "seed": args.seed,
        "samples": int(len(kept_indices)),
        "robot_counts": {
            robot: int(np.sum(output["robot_name"] == robot))
            for robot in sorted(set(output["robot_name"].tolist()))
        },
    }
    output["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)

    print("Few-shot dataset")
    for robot, count in metadata["robot_counts"].items():
        print(f"{robot}: {count}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
