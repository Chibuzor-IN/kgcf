"""Convert the MetaQA benchmark into graph and task JSON files.

Expects the vanilla MetaQA text data and kb.txt under data/metaqa_raw
(downloaded from the official yuyuz/metaqa distribution). For each hop
count (1, 2, 3) the script builds one subgraph of the movie knowledge
base and a task file whose tasks follow the same schema as the dummy and
CrossCodeEval tasks.

The knowledge base is treated as undirected: every triple yields a
forward edge subject -> object and a reverse edge object -> subject,
because MetaQA questions frequently anchor on the object of a triple.
"""

import argparse
import json
import random
import re
from collections import deque
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "metaqa_raw"
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
TASK_DIR = ROOT_DIR / "data" / "tasks"
ENTITY_PATTERN = re.compile(r"\[([^\[\]]+)\]")

SPLIT_SAMPLE_COUNTS = {"train": 100, "dev": 25, "test": 25}
MAX_ANSWERS = 8


def prettify_relation(relation: str) -> str:
    return relation.replace("_", " ")


def load_kb() -> tuple[list[tuple[str, str, str]], dict[str, list[tuple[str, int, bool]]]]:
    """Return the triples and an undirected adjacency map.

    The adjacency maps every entity to (neighbor, triple_index, forward)
    entries where forward marks the subject -> object direction.
    """
    triples = []
    adjacency = {}
    with (RAW_DIR / "kb" / "kb.txt").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            subject, relation, obj = line.rstrip("\n").split("|")
            triples.append((subject, relation, obj))
            adjacency.setdefault(subject, []).append((obj, index, True))
            adjacency.setdefault(obj, []).append((subject, index, False))
    return triples, adjacency


def shortest_path(
    adjacency: dict[str, list[tuple[str, int, bool]]],
    start: str,
    target: str,
    max_hops: int,
) -> list[tuple[str, int, bool]] | None:
    """Shortest undirected path of at most max_hops edges (BFS)."""
    queue = deque([(start, ())])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        if node == target:
            return list(path)
        if len(path) >= max_hops:
            continue
        for neighbor, triple_index, forward in sorted(adjacency.get(node, [])):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append((neighbor, path + ((neighbor, triple_index, forward),)))
    return None


def exact_hop_path(
    adjacency: dict[str, list[tuple[str, int, bool]]],
    start: str,
    target: str,
    hops: int,
    expansion_cap: int = 500_000,
) -> list[tuple[str, int, bool]] | None:
    """Find a path of exactly `hops` edges from start to target.

    MetaQA questions are generated from a fixed relation chain, so a
    shortest path can be shorter than the question's hop count and follow
    the wrong relations. This depth-first search prefers the intended
    path length and gives up after expansion_cap steps.
    """
    path = []
    on_path = {start}
    expansions = 0

    def search(node: str, depth: int) -> bool:
        nonlocal expansions
        if depth == hops:
            return node == target
        expansions += 1
        if expansions > expansion_cap:
            return False
        for neighbor, triple_index, forward in sorted(adjacency.get(node, [])):
            if neighbor in on_path:
                continue
            on_path.add(neighbor)
            path.append((neighbor, triple_index, forward))
            if search(neighbor, depth + 1):
                return True
            path.pop()
            on_path.remove(neighbor)
        return False

    return path if search(start, 0) else None


def answer_path(
    adjacency: dict[str, list[tuple[str, int, bool]]],
    start: str,
    target: str,
    hops: int,
) -> list[tuple[str, int, bool]] | None:
    """Prefer an exact-hop path; fall back to any path of at most hops."""
    return (
        exact_hop_path(adjacency, start, target, hops)
        or shortest_path(adjacency, start, target, hops)
    )



def load_questions(hop: int, split: str) -> list[tuple[str, str, list[str]]]:
    questions = []
    path = RAW_DIR / f"{hop}-hop" / "vanilla" / f"qa_{split}.txt"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            question, _, answer_part = line.rstrip("\n").partition("\t")
            match = ENTITY_PATTERN.search(question)
            if not match:
                continue
            answers = answer_part.split("|")
            questions.append((match.group(1), question, answers))
    return questions


def edge_id(triple_index: int, forward: bool) -> str:
    return f"e{2 * triple_index + (0 if forward else 1)}"


def edge_entry(triple: tuple[str, str, str], forward: bool) -> dict:
    subject, relation, obj = triple
    pretty = prettify_relation(relation)
    return {
        "source": subject if forward else obj,
        "target": obj if forward else subject,
        "summary": pretty if forward else f"inverse of {pretty}",
    }


def build_hop(hop: int, distractors: int, seed: int) -> None:
    triples, adjacency = load_kb()
    graph_id = f"metaqa/{hop}hop"

    tasks = []
    task_edge_entries = {}
    # Every node on every answer path (not just the first answer's path, which
    # becomes optimal_path) must be in the graph, or its edges dangle.
    task_path_nodes = set()
    rng = random.Random(seed)

    for split, sample_count in SPLIT_SAMPLE_COUNTS.items():
        candidates = []
        for start, question, answers in load_questions(hop, split):
            if start not in adjacency:
                continue
            if not answers or len(answers) > MAX_ANSWERS:
                continue
            if any(answer not in adjacency for answer in answers):
                continue
            candidates.append((start, question, answers))

        sampled = rng.sample(candidates, min(sample_count, len(candidates)))
        kept = 0
        for start, question, answers in sampled:
            paths = [answer_path(adjacency, start, answer, hop) for answer in answers]
            if any(path is None for path in paths):
                continue

            emitted_edges = []
            for path in paths:
                task_path_nodes.update(node for node, _, _ in path)
                for _, triple_index, forward in path:
                    edge = edge_id(triple_index, forward)
                    if edge not in emitted_edges:
                        emitted_edges.append(edge)
                    task_edge_entries.setdefault(
                        edge, edge_entry(triples[triple_index], forward)
                    )

            tasks.append(
                {
                    "id": f"metaqa_{hop}hop_{split}_{kept:04d}",
                    "graph_id": graph_id,
                    "split": split,
                    "query": question,
                    "start_node": start,
                    "emitted_nodes": answers,
                    "emitted_edges": emitted_edges,
                    "optimal_path": [start] + [node for node, _, _ in paths[0]],
                }
            )
            kept += 1
        print(f"{hop}-hop {split}: kept {kept} of {len(sampled)} sampled questions")

    # Distractor shell: around every task node, add a few extra outgoing
    # edges (plus their targets) so the crawler must score, not just follow.
    node_ids = set(task_path_nodes)
    for task in tasks:
        node_ids.update(task["optimal_path"])
        node_ids.update(task["emitted_nodes"])

    for node in sorted(node_ids):
        extra = [
            (neighbor, triple_index, forward)
            for neighbor, triple_index, forward in sorted(adjacency.get(node, []))
            if neighbor != node
        ][:distractors]
        for neighbor, triple_index, forward in extra:
            edge = edge_id(triple_index, forward)
            if edge in task_edge_entries:
                continue
            task_edge_entries[edge] = edge_entry(triples[triple_index], forward)
            node_ids.add(neighbor)

    outgoing = {node: [] for node in node_ids}
    for edge, entry in sorted(task_edge_entries.items(), key=lambda item: int(item[0][1:])):
        if entry["source"] in outgoing:
            outgoing[entry["source"]].append(edge)

    graph = {
        "id": graph_id,
        "nodes": [
            {"id": node, "summary": node, "edges": outgoing[node]}
            for node in sorted(node_ids)
        ],
        "edges": [
            {edge: entry}
            for edge, entry in sorted(
                task_edge_entries.items(), key=lambda item: int(item[0][1:])
            )
        ],
    }

    graph_path = GRAPH_DIR / "metaqa" / f"{hop}hop.json"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")

    task_path = TASK_DIR / "metaqa" / f"{hop}hop.json"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    task_path.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")

    print(
        f"Wrote {len(tasks)} tasks and a graph with {len(graph['nodes'])} nodes "
        f"and {len(graph['edges'])} edges for {graph_id}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--distractors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for hop in args.hops:
        build_hop(hop, args.distractors, args.seed)


if __name__ == "__main__":
    main()

