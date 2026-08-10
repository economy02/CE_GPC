import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evaluate_flow_mppi_tracking import (
    evaluate_episode,
    make_controller,
    summarize,
)
from evaluate_task_space_ik import ROBOTS, load_policy, make_env, make_flow_fn
from gpc.testing import _warm_start_controller_params


DEFAULT_FLOWS = {
    "all_relaxed": Path("recordings/task_space_flow_all_lite6_relaxed.pkl"),
    "balanced160": Path("recordings/task_space_flow_all_balanced160.pkl"),
    "franka_ur5e_to_lite6": Path(
        "recordings/task_space_flow_franka_ur5e.pkl"
    ),
    "franka_ur5e_lite6_fewshot20": Path(
        "recordings/task_space_flow_franka_ur5e_lite6_fewshot20.pkl"
    ),
    "ur5e_lite6_to_franka_zero": Path(
        "recordings/task_space_flow_ur5e_lite6_to_franka_zero.pkl"
    ),
    "ur5e_lite6_franka_fewshot20": Path(
        "recordings/task_space_flow_ur5e_lite6_franka_fewshot20.pkl"
    ),
}


def parse_flow(value: str) -> tuple[str, Path]:
    """Parse LABEL=PATH policy spec."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("flow spec must be LABEL=PATH")
    label, path = value.split("=", 1)
    if not label:
        raise argparse.ArgumentTypeError("flow label cannot be empty")
    return label, Path(path)


def write_summary_markdown(path: Path, summaries: list[dict[str, Any]]) -> None:
    """Write a compact Markdown result table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Flow + MPPI Comparison",
        "",
        "| Robot | Method | Success | Diverged | Final Error | Min Error | Reached Step | Solve Time |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        reached = row["mean_reached_at"]
        reached_text = "nan" if np.isnan(reached) else f"{reached:.1f}"
        lines.append(
            "| "
            f"{row['robot']} | {row['method']} | "
            f"{100.0 * row['success_rate']:.1f}% | "
            f"{100.0 * row['divergence_rate']:.1f}% | "
            f"{100.0 * row['mean_final_distance']:.2f} cm | "
            f"{100.0 * row['mean_min_distance']:.2f} cm | "
            f"{reached_text} | "
            f"{row['mean_solve_time']:.3f}s |"
        )
    path.write_text("\n".join(lines) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write flat CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare Goal+MPPI and multiple Flow+MPPI policies."
    )
    parser.add_argument("--robot", choices=["all", *sorted(ROBOTS)], default="lite6")
    parser.add_argument(
        "--flows",
        nargs="*",
        type=parse_flow,
        default=[],
        help="Flow policies as LABEL=PATH. Empty uses a practical default set.",
    )
    parser.add_argument("--no-goal-baseline", action="store_true")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--planning-horizon", type=int, default=15)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.06)
    parser.add_argument("--temperature", type=float, default=0.06)
    parser.add_argument("--success-radius", type=float, default=0.05)
    parser.add_argument("--success-hold-steps", type=int, default=2)
    parser.add_argument("--divergence-distance", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=["fixed", "random"], default="random")
    parser.add_argument("--target-axis", choices=["all", "x", "y", "z", "yz"], default="yz")
    parser.add_argument("--target-radius-min", type=float, default=0.06)
    parser.add_argument("--target-radius-max", type=float, default=0.10)
    parser.add_argument("--qpos-noise-scale", type=float, default=0.04)
    parser.add_argument("--qvel-noise-scale", type=float, default=0.015)
    parser.add_argument("--replan-every", type=int, default=3)
    parser.add_argument("--ref-scale", type=float, default=2.5)
    parser.add_argument("--flow-lookahead", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("recordings/flow_mppi_comparison.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("recordings/flow_mppi_comparison_summary.json"),
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=Path("recordings/flow_mppi_comparison.md"),
    )
    return parser.parse_args()


def default_flows_for_robot(robot: str) -> list[tuple[str, Path]]:
    """Return a useful default policy list for one target robot."""
    if robot == "lite6":
        keys = [
            "franka_ur5e_to_lite6",
            "franka_ur5e_lite6_fewshot20",
            "all_relaxed",
            "balanced160",
        ]
    elif robot == "franka":
        keys = [
            "ur5e_lite6_to_franka_zero",
            "ur5e_lite6_franka_fewshot20",
            "all_relaxed",
            "balanced160",
        ]
    else:
        keys = ["all_relaxed", "balanced160"]
    return [(key, DEFAULT_FLOWS[key]) for key in keys if DEFAULT_FLOWS[key].exists()]


def evaluate_method(
    robot: str,
    method: str,
    infer_flow: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one method on one robot."""
    eval_args = SimpleNamespace(**vars(args))
    eval_args.reference_source = "goal" if infer_flow is None else "flow"
    env = make_env(robot, eval_args)
    ctrl = make_controller(env, eval_args)
    jit_optimize = jax.jit(ctrl.optimize, donate_argnums=(1,))
    params = ctrl.init_params()
    params = _warm_start_controller_params(
        params,
        jnp.tile(env.task.home_ctrl, (env.task.planning_horizon, 1)),
    )
    del params

    rows = []
    start = time.perf_counter()
    for episode in range(args.episodes):
        np_rng = np.random.default_rng(args.seed + 1009 * episode)
        jax_rng = jax.random.key(args.seed + 9176 * episode)
        row = evaluate_episode(
            env, ctrl, jit_optimize, infer_flow, np_rng, jax_rng, eval_args
        )
        status = "success" if row["success"] else "fail"
        if row["diverged"]:
            status = "diverged"
        print(
            f"{robot} | {method} | {episode + 1:03d}/{args.episodes:03d} "
            f"{status} final={row['final_distance']:.4f}",
            flush=True,
        )
        rows.append({"robot": robot, "method": method, "episode": episode, **row})
    summary = {
        "robot": robot,
        "method": method,
        **summarize(rows),
        "elapsed_sec": time.perf_counter() - start,
    }
    return rows, summary


def main() -> None:
    """Run comparison and write CSV/JSON/Markdown summaries."""
    args = parse_args()
    robots = sorted(ROBOTS) if args.robot == "all" else [args.robot]
    all_rows = []
    summaries = []

    for robot in robots:
        methods: list[tuple[str, Any]] = []
        if not args.no_goal_baseline:
            methods.append(("goal_mppi", None))

        flow_specs = args.flows if args.flows else default_flows_for_robot(robot)
        for label, path in flow_specs:
            checkpoint = load_policy(path)
            infer_flow = make_flow_fn(checkpoint, args.planning_horizon)
            methods.append((label, infer_flow))

        for method, infer_flow in methods:
            print(f"\nEvaluating {robot} | {method}", flush=True)
            rows, summary = evaluate_method(robot, method, infer_flow, args)
            all_rows.extend(rows)
            summaries.append(summary)

    write_csv(args.csv, all_rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with args.json.open("w") as f:
        json.dump({"summaries": summaries}, f, indent=2, sort_keys=True)
    write_summary_markdown(args.md, summaries)

    print("\nSummary")
    for row in summaries:
        print(
            f"{row['robot']} | {row['method']} | "
            f"success={row['success_rate']:.3f} "
            f"div={row['divergence_rate']:.3f} "
            f"final={row['mean_final_distance']:.4f}"
        )
    print(f"\nWrote {args.csv}")
    print(f"Wrote {args.json}")
    print(f"Wrote {args.md}")


if __name__ == "__main__":
    main()
