import argparse
import json
from pathlib import Path

import numpy as np


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load an NPZ dataset into memory."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def parse_drop_robots(value: str) -> set[str]:
    """Parse comma-separated robot names."""
    return {item for item in value.split(",") if item}


def main() -> None:
    """Merge task-space datasets, optionally replacing robots."""
    parser = argparse.ArgumentParser(description="Merge task-space NPZ datasets.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--drop-base-robots",
        type=parse_drop_robots,
        default=set(),
        help="Comma-separated robot names to remove from the base dataset.",
    )
    args = parser.parse_args()

    base = load_npz(args.base)
    extra = load_npz(args.extra)
    keys = [key for key in base if key != "metadata"]

    if args.drop_base_robots:
        keep = np.ones(base["robot_name"].shape, dtype=bool)
        for robot in args.drop_base_robots:
            keep &= base["robot_name"] != robot
    else:
        keep = np.ones(base["robot_name"].shape, dtype=bool)

    merged = {}
    for key in keys:
        if key not in extra:
            continue
        merged[key] = np.concatenate([base[key][keep], extra[key]], axis=0)

    metadata = {
        "base": str(args.base),
        "extra": str(args.extra),
        "drop_base_robots": sorted(args.drop_base_robots),
        "samples": int(merged["obs"].shape[0]),
        "robot_counts": {
            robot: int(np.sum(merged["robot_name"] == robot))
            for robot in sorted(set(merged["robot_name"].tolist()))
        },
    }
    merged["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **merged)
    print("Merged dataset")
    for robot, count in metadata["robot_counts"].items():
        print(f"{robot}: {count}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
