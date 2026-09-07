"""Curriculum variants for RL tasks.

For every task whose optimal path is longer than 3 hops, create shorter
variants (1 hop and 2 hops) by moving the start node onto the optimal path,
a fixed number of hops before the final node. The query, emitted nodes, and
emitted edges stay identical; only the start node (and the truncated
optimal path) change.
"""

import argparse
import json
from pathlib import Path


MAX_BASE_HOPS = 3
CURRICULUM_HOP_COUNTS = (1, 2)
TASK_DIR = Path(__file__).resolve().parents[1] / "data" / "tasks"


def task_hops(task: dict) -> int:
    """Return the number of hops (edges) in a task's optimal path."""
    return max(len(task["optimal_path"]) - 1, 0)


def curriculum_variant(task: dict, hops: int) -> dict:
    """Build one shorter variant of a task by advancing the start node.

    The new start node sits ``hops`` nodes before the end of the optimal
    path, so the remaining optimal path is exactly ``hops`` hops long.
    """
    if hops < 1 or hops >= len(task["optimal_path"]):
        raise ValueError(
            f"Cannot build a {hops}-hop variant of task {task['id']} with an "
            f"optimal path of {len(task['optimal_path'])} nodes."
        )
    variant_path = task["optimal_path"][-(hops + 1) :]
    variant = dict(task)
    variant["id"] = f"{task['id']}__hop{hops}"
    variant["start_node"] = variant_path[0]
    variant["optimal_path"] = variant_path
    return variant


def curriculum_variants(task: dict) -> list[dict]:
    """Return the 1-hop and 2-hop variants of a long-path task, if applicable."""
    if task_hops(task) <= MAX_BASE_HOPS:
        return []
    path_length = len(task["optimal_path"])
    return [
        curriculum_variant(task, hops)
        for hops in CURRICULUM_HOP_COUNTS
        if hops < path_length
    ]


def add_curriculum_variants(tasks: list[dict]) -> list[dict]:
    """Expand a task list with curriculum variants for every long-path task.

    Each original task is kept unchanged and followed by its shorter
    variants, ordered from the shortest (1 hop) to longer (2 hops) paths.
    """
    expanded = []
    for task in tasks:
        expanded.append(task)
        expanded.extend(curriculum_variants(task))
    return expanded


def main():
    parser = argparse.ArgumentParser(
        description="Add curriculum variants to an existing RL task file."
    )
    parser.add_argument(
        "task_file",
        type=Path,
        help="Path to a task JSON file (e.g. data/tasks/<repo_id>/repofuse.json).",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Drop previously generated variants before expanding again.",
    )
    args = parser.parse_args()

    tasks = json.loads(args.task_file.read_text(encoding="utf-8"))
    if args.prune:
        tasks = [
            task
            for task in tasks
            if not any(task["id"].endswith(f"__hop{hops}") for hops in CURRICULUM_HOP_COUNTS)
        ]
    expanded = add_curriculum_variants(tasks)

    variant_count = len(expanded) - len(tasks)
    args.task_file.write_text(
        json.dumps(expanded, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(expanded)} tasks ({variant_count} new curriculum variants) "
        f"to {args.task_file}"
    )


if __name__ == "__main__":
    main()
