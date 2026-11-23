import argparse
import json
from pathlib import Path

from harness import DECISION_TYPES, KEV_URL, STILL_NEEDED_MODEL_ID, build_manager, load_graph_by_id
from kev_data import TASK_DATASETS, load_dataset_tasks, metaqa_tasks_by_split, task_start_nodes

SPLITS = ("train", "validation", "test")
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "eval"


def dataset_task(task: dict) -> dict:
    return {
        "id": task["id"],
        "graph_id": task["graph_id"],
        "query": task["query"],
        "start_node": task_start_nodes(task),
        "target_nodes": sorted(set(task["emitted_nodes"])),
        "target_edges": sorted(set(task["emitted_edges"])),
        "reference_path": task["optimal_path"],
    }


def load_tasks(dataset: str, split: str) -> list[dict]:
    tasks = metaqa_tasks_by_split()[split] if dataset == "metaqa" else load_dataset_tasks(dataset).get(split, [])
    return [dataset_task(task) for task in tasks]


def precision_recall(predicted: set, target: set) -> tuple[float, float]:
    true_positives = len(predicted & target)
    precision = true_positives / len(predicted) if predicted else float(not target)
    recall = true_positives / len(target) if target else 1.0
    return precision, recall


def score_task(task: dict, result: dict) -> dict:
    node_precision, node_recall = precision_recall(
        set(result["emitted_nodes"]), set(task["target_nodes"])
    )
    edge_precision, edge_recall = precision_recall(
        set(result["emitted_edges"]), set(task["target_edges"])
    )
    emitted = {
        *(("node", node_id) for node_id in result["emitted_nodes"]),
        *(("edge", edge_id) for edge_id in result["emitted_edges"]),
    }
    target = {
        *(("node", node_id) for node_id in task["target_nodes"]),
        *(("edge", edge_id) for edge_id in task["target_edges"]),
    }
    precision, recall = precision_recall(emitted, target)
    path_nodes = set(task["reference_path"][1:])
    path_coverage = (
        len(result["visited_nodes"] & path_nodes) / len(path_nodes) if path_nodes else 1.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "exact_match": float(emitted == target),
        "node_precision": node_precision,
        "node_recall": node_recall,
        "edge_precision": edge_precision,
        "edge_recall": edge_recall,
        "path_coverage": path_coverage,
        "turns": len(result["steps"]),
        "satisfied": float(not result["still_needed"].strip()),
    }


def serialize_result(task: dict, result: dict, metrics: dict) -> dict:
    return {
        **task,
        "metrics": metrics,
        "emitted_nodes": sorted(result["emitted_nodes"]),
        "emitted_edges": sorted(result["emitted_edges"]),
        "visited_nodes": sorted(result["visited_nodes"]),
        "still_needed": result["still_needed"],
        "steps": [vars(step) for step in result["steps"]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("metaqa", *TASK_DATASETS), default="metaqa")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kev-url", default=KEV_URL)
    for name in DECISION_TYPES:
        parser.add_argument(f"--{name.replace('_', '-')}-url")
    parser.add_argument("--still-needed-model", default=STILL_NEEDED_MODEL_ID)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--emit-node-threshold", type=float, default=0.5)
    parser.add_argument("--emit-edge-threshold", type=float, default=0.5)
    parser.add_argument("--emit-relevance-threshold", type=float)
    parser.add_argument("--traverse-threshold", type=float)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    manager = build_manager(
        kev_url=args.kev_url,
        decision_urls={name: getattr(args, f"{name}_url") for name in DECISION_TYPES},
        still_needed_model_id=args.still_needed_model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        emit_node_threshold=args.emit_node_threshold,
        emit_edge_threshold=args.emit_edge_threshold,
        emit_relevance_threshold=args.emit_relevance_threshold,
        traverse_threshold=args.traverse_threshold,
    )

    tasks = load_tasks(args.dataset, args.split)[:args.limit]
    graphs = {graph_id: load_graph_by_id(graph_id) for graph_id in {task["graph_id"] for task in tasks}}
    results = manager.crawl_batch(
        [(graphs[task["graph_id"]], task["query"], task["start_node"]) for task in tasks],
        max_turns=args.max_turns,
    )

    records = []
    for task, result in zip(tasks, results, strict=True):
        records.append(serialize_result(task, result, score_task(task, result)))

    summary = {
        key: sum(record["metrics"][key] for record in records) / len(records)
        for key in records[0]["metrics"]
    }
    summary["tasks"] = len(records)

    out_path = args.out or OUTPUT_DIR / f"{args.dataset}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "summary": summary, "results": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
