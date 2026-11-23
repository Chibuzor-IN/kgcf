"""Shared builder for knowledge-graph QA datasets given as triples.

Turns a list of (subject, relation, object) triples plus questions with
start entities and answer entities into the graph and task JSON schema used
by the MetaQA tasks. Triples are treated as undirected (every triple yields a
forward and an inverse edge). Each answer gets one gold path from the nearest
start entity, unless the question supplies its own gold triples. The graph is
pruned to the gold edges plus a shell of distractor edges around every node
on a gold path, so every node keeps a bounded number of neighbors.
"""

import json
import random
from collections import deque
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
TASK_DIR = ROOT_DIR / "data" / "tasks"


def prettify_relation(relation: str) -> str:
    return relation.replace("_", " ")


def edge_id(triple_index: int, forward: bool) -> str:
    return f"e{2 * triple_index + (0 if forward else 1)}"


def edge_entry(triple: tuple[str, str, str], forward: bool, symmetric: bool = False) -> dict:
    subject, relation, obj = triple
    pretty = prettify_relation(relation)
    return {
        "source": subject if forward else obj,
        "target": obj if forward else subject,
        "summary": pretty if forward or symmetric else f"inverse of {pretty}",
    }


def build_adjacency(triples: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, int, bool]]]:
    adjacency = {}
    for index, (subject, _, obj) in enumerate(triples):
        if subject == obj:
            continue
        adjacency.setdefault(subject, []).append((obj, index, True))
        adjacency.setdefault(obj, []).append((subject, index, False))
    return adjacency


def nearest_paths(
    adjacency: dict[str, list[tuple[str, int, bool]]],
    starts: list[str],
    targets: set[str],
    max_hops: int,
) -> dict[str, tuple[str, list[tuple[str, int, bool]]]]:
    parents = {start: None for start in starts if start in adjacency}
    queue = deque((start, 0) for start in parents)
    found = {}
    while queue and len(found) < len(targets):
        node, depth = queue.popleft()
        if node in targets and node not in found:
            path = []
            cursor = node
            while parents[cursor] is not None:
                previous, triple_index, forward = parents[cursor]
                path.append((cursor, triple_index, forward))
                cursor = previous
            found[node] = (cursor, path[::-1])
        if depth >= max_hops:
            continue
        for neighbor, triple_index, forward in adjacency[node]:
            if neighbor not in parents:
                parents[neighbor] = (node, triple_index, forward)
                queue.append((neighbor, depth + 1))
    return found


def build_graph_and_tasks(
    graph_id: str,
    triples: list[tuple[str, str, str]],
    questions: list[dict],
    max_hops: int,
    distractors: int,
    rng: random.Random,
    node_summaries: dict[str, str] | None = None,
    adjacency: dict[str, list[tuple[str, int, bool]]] | None = None,
    symmetric: bool = False,
) -> tuple[dict, list[dict]]:
    """questions: dicts with id, split, query, start_nodes, answers and
    optionally gold_path (a list of (node, triple_index, forward) steps from
    start_nodes[0]). Questions with an unreachable answer are dropped."""
    adjacency = adjacency if adjacency is not None else build_adjacency(triples)
    edge_entries = {}
    tree_nodes = set()
    tasks = []
    for question in questions:
        if "gold_path" in question:
            paths = [(question["start_nodes"][0], question["gold_path"])]
        else:
            starts = [node for node in question["start_nodes"] if node in adjacency]
            found = nearest_paths(adjacency, starts, set(question["answers"]), max_hops)
            if not starts or len(found) < len(set(question["answers"])):
                continue
            paths = [found[answer] for answer in question["answers"]]

        emitted_edges = []
        for _, path in paths:
            for node, triple_index, forward in path:
                tree_nodes.add(node)
                edge = edge_id(triple_index, forward)
                if edge not in emitted_edges:
                    emitted_edges.append(edge)
                edge_entries.setdefault(edge, edge_entry(triples[triple_index], forward, symmetric))
        path_starts = list(dict.fromkeys(start for start, _ in paths))
        used_starts = path_starts + [
            node for node in question["start_nodes"]
            if node in adjacency and node not in path_starts
        ]
        tree_nodes.update(used_starts)
        tree_nodes.update(question["answers"])
        tasks.append({
            "id": question["id"],
            "graph_id": graph_id,
            "split": question["split"],
            "query": question["query"],
            "start_node": used_starts[0],
            "start_nodes": used_starts,
            "emitted_nodes": list(dict.fromkeys(question["answers"])),
            "emitted_edges": emitted_edges,
            "optimal_path": [paths[0][0]] + [node for node, _, _ in paths[0][1]],
            **({"type": question["type"]} if "type" in question else {}),
        })

    node_ids = set(tree_nodes)
    for node in sorted(tree_nodes):
        candidates = [
            (neighbor, triple_index, forward)
            for neighbor, triple_index, forward in adjacency.get(node, [])
            if edge_id(triple_index, forward) not in edge_entries
        ]
        for neighbor, triple_index, forward in rng.sample(candidates, min(distractors, len(candidates))):
            edge_entries[edge_id(triple_index, forward)] = edge_entry(triples[triple_index], forward, symmetric)
            node_ids.add(neighbor)

    outgoing = {node: [] for node in node_ids}
    ordered_edges = sorted(edge_entries.items(), key=lambda item: int(item[0][1:]))
    for edge, entry in ordered_edges:
        if entry["source"] in outgoing:
            outgoing[entry["source"]].append(edge)

    summaries = node_summaries or {}
    graph = {
        "id": graph_id,
        "nodes": [
            {"id": node, "summary": summaries.get(node, node), "edges": outgoing[node]}
            for node in sorted(node_ids)
        ],
        "edges": [{edge: entry} for edge, entry in ordered_edges],
    }
    return graph, tasks


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
