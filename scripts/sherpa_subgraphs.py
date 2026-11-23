"""Sample anchor subgraphs from the Sherpa code graphs.

For every repo in data/sherpa/repos.json, samples anchors that are neither
root nor a vague component (weighting functions, classes and components so all
are covered, without repeats) and writes one file per anchor to
data/sherpa/subgraphs/<repo_id>/<n>.json. Each subgraph holds the root, the
shortest outgoing paths from root to the anchor, every node within two outgoing
hops of the anchor and all edges among those nodes, capped at about 60 nodes by
trimming the farthest ones. The files are the input for hand-written task
drafts that build_sherpa_tasks.py validates.
"""

import argparse
import json
import random
from collections import deque
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPOS_PATH = ROOT_DIR / "data" / "sherpa" / "repos.json"
SUBGRAPH_DIR = ROOT_DIR / "data" / "sherpa" / "subgraphs"
KIND_WEIGHTS = {"function": 3, "class": 3, "higher_level_entity": 2, "variable": 1}
ANCHOR_HOPS = 2
MAX_SUBGRAPH_NODES = 60
VAGUE_NAMES = {"community", "developers", "programming", "general", "misc", "other"}


def index_graph(graph: dict) -> tuple[dict, dict]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    }
    return nodes, edges


def outgoing(nodes: dict, edges: dict) -> dict[str, list[str]]:
    adjacency = {node_id: [] for node_id in nodes}
    for edge_id, edge in edges.items():
        if edge["source"] in adjacency:
            adjacency[edge["source"]].append(edge["target"])
    return adjacency


def bfs_parents(adjacency: dict[str, list[str]], start: str) -> tuple[dict[str, str | None], dict[str, int]]:
    parents = {start: None}
    distances = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in parents:
                parents[neighbor] = node
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return parents, distances


def path_edges(parents: dict[str, str | None], node_id: str) -> list[tuple[str, str]]:
    steps = []
    cursor = node_id
    while parents[cursor] is not None:
        steps.append((parents[cursor], cursor))
        cursor = parents[cursor]
    return steps[::-1]


def edge_lookup(edges: dict) -> dict[tuple[str, str], list[str]]:
    lookup = {}
    for edge_id, edge in edges.items():
        lookup.setdefault((edge["source"], edge["target"]), []).append(edge_id)
    return lookup


def is_vague(node: dict) -> bool:
    if node["kind"] != "higher_level_entity":
        return False
    name = node["name"].strip().lower()
    text = f"{name} {node['summary'].lower()}"
    if name in VAGUE_NAMES:
        return True
    return any(word in text for word in VAGUE_NAMES) and len(name.split()) <= 2


def anchor_candidates(nodes: dict) -> list[dict]:
    return [
        node for node in nodes.values()
        if node["id"] != "root" and not is_vague(node)
    ]


def build_subgraph(
    anchor_id: str,
    nodes: dict,
    edges: dict,
    adjacency: dict[str, list[str]],
    parents: dict[str, str | None],
    distances: dict[str, int],
) -> tuple[list[dict], list[dict]]:
    selected = {"root", anchor_id}
    for _, target in path_edges(parents, anchor_id):
        selected.add(target)
    frontier = {anchor_id}
    for _ in range(ANCHOR_HOPS):
        next_frontier = set()
        for node in frontier:
            for neighbor in adjacency.get(node, []):
                if neighbor not in selected:
                    selected.add(neighbor)
                    next_frontier.add(neighbor)
        frontier = next_frontier
    if len(selected) > MAX_SUBGRAPH_NODES:
        keep = {"root", anchor_id} | {
            target for _, target in path_edges(parents, anchor_id)
        }
        removable = sorted(
            (node for node in selected if node not in keep),
            key=lambda node: (-distances.get(node, 0), node),
        )
        for node in removable:
            if len(selected) <= MAX_SUBGRAPH_NODES:
                break
            selected.remove(node)
    subgraph_nodes = [
        {"id": node["id"], "kind": node["kind"], "name": node["name"], "summary": node["summary"]}
        for node in nodes.values() if node["id"] in selected
    ]
    subgraph_edges = [
        {"id": edge_id, "source": edge["source"], "target": edge["target"],
         "relation": edge["relation"], "summary": edge["summary"]}
        for edge_id, edge in edges.items()
        if edge["source"] in selected and edge["target"] in selected
    ]
    return subgraph_nodes, subgraph_edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-repo", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    records = json.loads(REPOS_PATH.read_text(encoding="utf-8"))
    for record in records:
        repo_id = record["id"]
        graph = json.loads((ROOT_DIR / "data" / "graphs" / repo_id / "sherpa.json").read_text(encoding="utf-8"))
        nodes, edges = index_graph(graph)
        adjacency = outgoing(nodes, edges)
        parents, distances = bfs_parents(adjacency, "root")
        candidates = anchor_candidates(nodes)
        anchors = rng.choices(
            candidates,
            weights=[KIND_WEIGHTS.get(node["kind"], 1) for node in candidates],
            k=min(args.per_repo, len(candidates)),
        )
        output_dir = SUBGRAPH_DIR / repo_id
        output_dir.mkdir(parents=True, exist_ok=True)
        for old in output_dir.glob("*.json"):
            old.unlink()
        seen: set[str] = set()
        written = 0
        for anchor in anchors:
            if anchor["id"] in seen:
                continue
            seen.add(anchor["id"])
            subgraph_nodes, subgraph_edges = build_subgraph(
                anchor["id"], nodes, edges, adjacency, parents, distances,
            )
            payload = {
                "repo_id": repo_id,
                "language": record["languages"][0],
                "anchor": anchor["id"],
                "nodes": subgraph_nodes,
                "edges": subgraph_edges,
            }
            (output_dir / f"{written}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            written += 1
        print(f"{repo_id}: wrote {written} subgraphs to {output_dir}")


if __name__ == "__main__":
    main()

