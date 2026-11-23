import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from data import (
    DATA_DIR,
    METAQA_GRAPH_IDS,
    load_graph_data_by_id,
    load_rl_tasks_by_graph_id,
)
from decisions import EMIT_EDGE_PREFIX, EMIT_NODE_KEY, RELEVANCE_PREFIX, build_request

OUTPUT_DIR = DATA_DIR / "kev"
SPLITS = ("train", "validation", "test")
TASK_DATASETS = ("rog_cwq", "rog_webqsp", "2wiki", "stark_prime", "sherpa")
METAQA_SPLIT_FRACTIONS = {"train": 2 / 3, "validation": 1 / 6, "test": 1 / 6}
METAQA_ATTRIBUTE_RELATIONS = {
    "has genre",
    "release year",
    "in language",
    "has tags",
    "has imdb rating",
    "has imdb votes",
}
OFF_TREE_ROWS_PER_TREE_NODE = 1
SHERPA_MAX_NEGATIVES = 8
CAPPED_NEGATIVE_SOURCES = {"sherpa"}


def index_graph(graph: dict) -> tuple[dict, dict]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    }
    return nodes, edges


def node_neighbors(node: dict, nodes: dict, edges: dict) -> list[dict]:
    neighbors = []
    for edge_id in node["edges"]:
        edge = edges[edge_id]
        target = nodes[edge["target"]]
        neighbors.append({
            "node_id": target["id"],
            "via_edge": edge_id,
            "summary": target["summary"],
            "relation": edge["summary"],
        })
    return neighbors


def query_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9_]+", text.lower()) if len(token) > 2}


def cap_negatives(
    source: str,
    query: str,
    node: dict,
    neighbors: list[dict],
    keep_nodes: set[str],
) -> list[dict]:
    if source not in CAPPED_NEGATIVE_SOURCES:
        return neighbors
    negatives = sorted({
        neighbor["node_id"]: neighbor["summary"]
        for neighbor in neighbors
        if neighbor["node_id"] not in keep_nodes
    }.items())
    if len(negatives) <= SHERPA_MAX_NEGATIVES:
        return neighbors
    rng = random.Random(f"{node['id']}|{query}")
    tokens = query_tokens(query)
    ranked = sorted(
        negatives,
        key=lambda item: (-len(tokens & query_tokens(item[1])), rng.random()),
    )
    hard = (SHERPA_MAX_NEGATIVES + 1) // 2
    chosen = {node_id for node_id, _ in ranked[:hard]}
    rest = [node_id for node_id, _ in ranked[hard:]]
    chosen.update(rng.sample(rest, SHERPA_MAX_NEGATIVES - hard))
    return [
        neighbor for neighbor in neighbors
        if neighbor["node_id"] in keep_nodes or neighbor["node_id"] in chosen
    ]


def labelled_row(
    source: str,
    query: str,
    still_needed: str,
    node: dict,
    neighbors: list[dict],
    emit_node: bool,
    relevant_nodes: set[str],
    emitted_edges: set[str],
) -> dict:
    request = build_request(query, still_needed, node["summary"], neighbors)
    questions = request["questions"]
    questions[EMIT_NODE_KEY]["label"] = emit_node
    for neighbor in neighbors:
        questions[f"{RELEVANCE_PREFIX}{neighbor['node_id']}"]["label"] = (
            neighbor["node_id"] in relevant_nodes
        )
        questions[f"{EMIT_EDGE_PREFIX}{neighbor['via_edge']}"]["label"] = (
            neighbor["via_edge"] in emitted_edges
        )
    for key, question in questions.items():
        question["src"] = f"{source}_{key.split(':')[0]}"
    return request


def off_tree_rows(
    source: str,
    query: str,
    still_needed_by_node: dict[str, str],
    answer_nodes: set[str],
    nodes: dict,
    edges: dict,
    seed: str,
) -> list[dict]:
    tree = set(still_needed_by_node)
    candidates = sorted({
        (edges[edge_id]["target"], parent)
        for parent in tree
        for edge_id in nodes[parent]["edges"]
        if edges[edge_id]["target"] not in tree
    })
    candidates = list({target: parent for target, parent in candidates}.items())
    sample = random.Random(seed).sample(
        candidates, min(len(candidates), OFF_TREE_ROWS_PER_TREE_NODE * len(tree))
    )
    return [
        labelled_row(
            source,
            query,
            still_needed_by_node[parent],
            nodes[target],
            cap_negatives(
                source,
                query,
                nodes[target],
                node_neighbors(nodes[target], nodes, edges),
                answer_nodes,
            ),
            False,
            answer_nodes,
            set(),
        )
        for target, parent in sample
    ]


def task_start_nodes(task: dict) -> list[str]:
    return task.get("start_nodes", [task["start_node"]])


GOLD_ONLY_EMIT_SOURCES = {"sherpa"}


def task_rows(source: str, task: dict, nodes: dict, edges: dict) -> list[dict]:
    gold_edges = set(task["emitted_edges"])
    gold_nodes = set(task["emitted_nodes"])
    if source in GOLD_ONLY_EMIT_SOURCES:
        emit_edges = {
            edge_id
            for edge_id in gold_edges
            if edges[edge_id]["relation"] != "contains"
            and edges[edge_id]["source"] in gold_nodes
            and edges[edge_id]["target"] in gold_nodes
        }
    else:
        emit_edges = gold_edges
    rows = []
    frontier = list(task_start_nodes(task))
    start_nodes = set(frontier)
    visited = set(frontier)
    while frontier:
        node = nodes[frontier.pop(0)]
        tree_children = {
            edges[edge_id]["target"]
            for edge_id in node["edges"]
            if edge_id in gold_edges and edges[edge_id]["target"] not in visited
        }
        rows.append(labelled_row(
            source,
            task["query"],
            task["query"],
            node,
            cap_negatives(
                source,
                task["query"],
                node,
                node_neighbors(node, nodes, edges),
                tree_children | {
                    edges[edge_id]["target"]
                    for edge_id in node["edges"]
                    if edge_id in emit_edges
                },
            ),
            node["id"] in gold_nodes
            or (source not in GOLD_ONLY_EMIT_SOURCES and node["id"] not in start_nodes),
            tree_children,
            emit_edges,
        ))
        for child in sorted(tree_children):
            visited.add(child)
            frontier.append(child)
    rows.extend(off_tree_rows(
        source,
        task["query"],
        {node_id: task["query"] for node_id in visited},
        gold_nodes,
        nodes,
        edges,
        f"{task['graph_id']}/{task['id']}",
    ))
    return rows


def metaqa_task_clusters(graphs: dict[str, tuple[dict, dict]], tasks: list[dict]) -> list[list[dict]]:
    parent = {}

    def find(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for task in tasks:
        _, edges = graphs[task["graph_id"]]
        attribute_values = {
            edge["target"]
            for edge in edges.values()
            if edge["summary"] in METAQA_ATTRIBUTE_RELATIONS
        }
        tree = {task["start_node"]}
        for edge_id in task["emitted_edges"]:
            tree |= {edges[edge_id]["source"], edges[edge_id]["target"]}
        for node_id in tree - attribute_values:
            parent[find(("task", task["id"]))] = find(("node", node_id))

    clusters = {}
    for task in tasks:
        clusters.setdefault(find(("task", task["id"])), []).append(task)
    return sorted(clusters.values(), key=lambda cluster: (-len(cluster), cluster[0]["id"]))


def metaqa_tasks_by_split(graphs: dict[str, tuple[dict, dict]] | None = None) -> dict[str, list[dict]]:
    graphs = graphs or {
        graph_id: index_graph(load_graph_data_by_id(graph_id))
        for graph_id in METAQA_GRAPH_IDS
    }
    tasks = [task for graph_id in METAQA_GRAPH_IDS for task in load_rl_tasks_by_graph_id(graph_id)]
    hop_totals = Counter(task["graph_id"] for task in tasks)
    assigned = Counter()
    tasks_by_split = {split: [] for split in SPLITS}
    for cluster in metaqa_task_clusters(graphs, tasks):
        cluster_hops = Counter(task["graph_id"] for task in cluster)
        split = max(
            SPLITS,
            key=lambda name: sum(
                count * (METAQA_SPLIT_FRACTIONS[name] * hop_totals[graph_id] - assigned[name, graph_id])
                for graph_id, count in cluster_hops.items()
            ),
        )
        for graph_id, count in cluster_hops.items():
            assigned[split, graph_id] += count
        tasks_by_split[split].extend(cluster)
    return tasks_by_split


def metaqa_rows_by_split() -> dict[str, list[dict]]:
    graphs = {
        graph_id: index_graph(load_graph_data_by_id(graph_id))
        for graph_id in METAQA_GRAPH_IDS
    }
    return {
        split: [
            row
            for task in tasks
            for row in task_rows("metaqa", task, *graphs[task["graph_id"]])
        ]
        for split, tasks in metaqa_tasks_by_split(graphs).items()
    }


def load_dataset_tasks(dataset: str) -> dict[str, list[dict]]:
    return {
        split: load_rl_tasks_by_graph_id(f"{dataset}/{split}")
        for split in SPLITS
        if (DATA_DIR / "tasks" / dataset / f"{split}.json").exists()
    }


def dataset_rows_by_split(dataset: str) -> dict[str, list[dict]]:
    graphs = {}
    rows = {split: [] for split in SPLITS}
    for split, tasks in load_dataset_tasks(dataset).items():
        for task in tasks:
            if task["graph_id"] not in graphs:
                graphs[task["graph_id"]] = index_graph(load_graph_data_by_id(task["graph_id"]))
            nodes, edges = graphs[task["graph_id"]]
            rows[split].extend(task_rows(dataset, task, nodes, edges))
    return rows


def chunk_questions(row: dict, max_questions: int) -> list[dict]:
    items = list(row["questions"].items())
    return [
        {"state": row["state"], "questions": dict(items[start:start + max_questions])}
        for start in range(0, len(items), max_questions)
    ]


def write_rows(path: Path, rows: list[dict], max_questions: int) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            for chunk in chunk_questions(row, max_questions):
                handle.write(json.dumps(chunk) + "\n")
                count += 1
    return count


def main():
    global OFF_TREE_ROWS_PER_TREE_NODE, SHERPA_MAX_NEGATIVES
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-metaqa", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=list(TASK_DATASETS))
    parser.add_argument("--max-questions", type=int, default=32)
    parser.add_argument("--off-tree-rows-per-node", type=int, default=OFF_TREE_ROWS_PER_TREE_NODE)
    parser.add_argument("--sherpa-max-negatives", type=int, default=SHERPA_MAX_NEGATIVES)
    args = parser.parse_args()
    OFF_TREE_ROWS_PER_TREE_NODE = args.off_tree_rows_per_node
    SHERPA_MAX_NEGATIVES = args.sherpa_max_negatives
    args.out.mkdir(parents=True, exist_ok=True)
    rows_by_source = {} if args.no_metaqa else {"metaqa": metaqa_rows_by_split()}
    for dataset in args.datasets:
        rows_by_source[dataset] = dataset_rows_by_split(dataset)
    for split in SPLITS:
        rows = []
        counts = []
        for source, source_rows in rows_by_source.items():
            rows.extend(source_rows[split])
            counts.append(f"{len(source_rows[split])} {source}")
        written = write_rows(args.out / f"{split}.jsonl", rows, args.max_questions)
        print(f"{split}: {' + '.join(counts)} steps, {written} rows of at most {args.max_questions} questions")


if __name__ == "__main__":
    main()
