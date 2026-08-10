import argparse
import json
from pathlib import Path

import numpy as np


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load an NPZ dataset into memory."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Hide waypoint information from a waypoint teacher dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("recordings/phase2_waypoint_dataset_franka_above.npz"),
    )
    parser.add_argument(
        "--phase-filter",
        choices=["all", "0", "1"],
        default="all",
        help="Keep all samples or only one waypoint phase.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/phase2_waypoint_hidden_dataset_franka_above.npz"),
    )
    return parser.parse_args()


def main() -> None:
    """Save a goal-conditioned dataset from waypoint teacher trajectories."""
    args = parse_args()
    data = load_npz(args.dataset)
    phase = np.asarray(data["phase"])
    if args.phase_filter == "all":
        mask = np.ones(phase.shape, dtype=bool)
    else:
        mask = phase == int(args.phase_filter)

    current_ee = np.asarray(data["current_ee"], dtype=np.float32)[mask]
    goal = np.asarray(data["goal"], dtype=np.float32)[mask]
    obs = np.concatenate([current_ee, goal, goal - current_ee], axis=1)

    output = {}
    passthrough = [
        "y",
        "ee_pos",
        "current_ee",
        "waypoint",
        "goal",
        "active_target",
        "phase",
        "cost",
        "start_active_distance",
        "best_active_final_distance",
        "step",
        "robot_id",
        "robot_name",
    ]
    output["obs"] = obs.astype(np.float32)
    for key in passthrough:
        output[key] = data[key][mask]

    metadata = {
        "source_dataset": str(args.dataset),
        "phase_filter": args.phase_filter,
        "samples": int(obs.shape[0]),
        "obs_schema": ["current_ee", "goal", "goal-current_ee"],
        "teacher_info": "waypoint hidden from student observation",
        "robot_counts": {
            robot: int(np.sum(output["robot_name"] == robot))
            for robot in sorted(set(output["robot_name"].tolist()))
        },
        "phase_counts": {
            str(int(value)): int(np.sum(output["phase"] == value))
            for value in sorted(set(output["phase"].tolist()))
        },
    }
    output["metadata"] = np.array(json.dumps(metadata, sort_keys=True))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)

    print("Waypoint-hidden dataset")
    print(f"samples: {metadata['samples']}")
    print(f"robot_counts: {metadata['robot_counts']}")
    print(f"phase_counts: {metadata['phase_counts']}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
