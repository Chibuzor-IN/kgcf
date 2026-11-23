"""Validate hand-written Sherpa task drafts and build the split task files.

Reads one draft per subgraph from data/sherpa/drafts/<repo_id>/<n>.json and
repairs each task against the full Sherpa graph: unknown ids, empty or
root-containing emitted_nodes and duplicate queries or emitted-node sets are
dropped (with the reason printed), and every surviving task gets the shortest
outgoing path edges from root added so its emitted_edges form a tree rooted at
root that reaches every emitted node and edge endpoint. The optimal path is a
DFS walk of that tree. Splits are fixed per repo, so no graph spans two splits.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from sherpa_subgraphs import index_graph, outgoing, bfs_parents, path_edges, edge_lookup
from triple_tasks import GRAPH_DIR, TASK_DIR, write_json

ROOT_DIR = Path(__file__).resolve().parents[1]
DRAFT_DIR = ROOT_DIR / "data" / "sherpa" / "drafts"
REPOS_PATH = ROOT_DIR / "data" / "sherpa" / "repos.json"
TASK_KINDS = ("locate", "behaviour", "dependency", "structure", "multi-hop", "impact")
SPLITS = {
    "pallets-click-2247b35": "train",
    "psf-requests-3c7baaa": "train",
    "marshmallow-code-marshmallow-b762ea2": "train",
    "huggingface-transformers-1f9f57a": "train",
    "ansible-ansible-1733253": "train",
    "internetarchive-openlibrary-cb6c053": "train",
    "scrapy-scrapy-00acf3f": "train",
    "beetbox-beets-458390e": "train",
    "celery-celery-ebf4be5": "train",
    "healthchecks-healthchecks-ac59dec": "train",
    "mealie-recipes-mealie-083a040": "train",
    "tobymao-sqlglot-089891f": "train",
    "msiemens-tinydb-edff96a": "validation",
    "Chibuzor-IN-sherpa-a8ec5db": "validation",
    "paramiko-paramiko-0e9ccb9": "validation",
    "networkx-networkx-6c1a31d": "train",
    "pallets-itsdangerous-672971d": "test",
}


def repair_task(
    raw: dict,
    nodes: dict,
    edges: dict,
    parents: dict[str, str | None],
    by_pair: dict[tuple[str, str], list[str]],
) -> tuple[dict | None, str | None]:
    query = raw.get("query")
    kind = raw.get("kind")
    emitted_nodes = raw.get("emitted_nodes")
    if not isinstance(query, str) or not query:
        return None, "empty query"
    if kind not in TASK_KINDS:
        return None, f"bad kind {kind!r}"
    if not isinstance(emitted_nodes, list) or not emitted_nodes:
        return None, "empty emitted_nodes"
    emitted_nodes = list(dict.fromkeys(node for node in emitted_nodes if isinstance(node, str)))
    if not emitted_nodes:
        return None, "emitted_nodes not strings"
    if "root" in emitted_nodes:
        return None, "emits root"
    unknown = [node for node in emitted_nodes if node not in nodes]
    if unknown:
        return None, f"unknown node ids {unknown}"
    emitted_edges = [
        edge for edge in raw.get("emitted_edges", [])
        if isinstance(edge, str) and edge in edges
    ]
    dropped_edges = len(raw.get("emitted_edges", [])) - len(emitted_edges)
    covered = set()
    for edge_id in emitted_edges:
        edge = edges[edge_id]
        covered.add((edge["source"], edge["target"]))
    reachable = set(emitted_nodes)
    for edge_id in emitted_edges:
        edge = edges[edge_id]
        reachable.update((edge["source"], edge["target"]))
    tree_steps = []
    for node in reachable:
        tree_steps.extend(path_edges(parents, node))
    for step in dict.fromkeys(tree_steps):
        if step in covered:
            continue
        candidates = by_pair.get(step, [])
        if candidates and candidates[0] not in emitted_edges:
            emitted_edges.append(candidates[0])
            covered.add(step)
    emitted_edges = list(dict.fromkeys(emitted_edges))
    children: dict[str, list[str]] = {}
    for edge_id in emitted_edges:
        edge = edges[edge_id]
        children.setdefault(edge["source"], []).append(edge["target"])
    optimal_path = []
    stack = ["root"]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        optimal_path.append(node)
        for child in sorted(children.get(node, []), reverse=True):
            if child not in seen:
                stack.append(child)
    if any(node not in seen for node in emitted_nodes):
        return None, "emitted node unreachable from root"
    reason = f"dropped {dropped_edges} unknown edge ids" if dropped_edges else None
    return {
        "query": query,
        "kind": kind,
        "emitted_nodes": emitted_nodes,
        "emitted_edges": emitted_edges,
        "optimal_path": optimal_path,
    }, reason


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="*")
    args = parser.parse_args()

    records = json.loads(REPOS_PATH.read_text(encoding="utf-8"))
    repo_ids = args.repos or [
        record["id"] for record in records if (DRAFT_DIR / record["id"]).is_dir()
    ]
    tasks_by_split = {"train": [], "validation": [], "test": []}
    kind_counts: Counter = Counter()
    for repo_id in repo_ids:
        graph = json.loads((GRAPH_DIR / repo_id / "sherpa.json").read_text(encoding="utf-8"))
        nodes, edges = index_graph(graph)
        adjacency = outgoing(nodes, edges)
        parents, _ = bfs_parents(adjacency, "root")
        by_pair = edge_lookup(edges)
        repo_tasks = []
        kept = dropped = 0
        seen_queries: set[str] = set()
        seen_sets: set[tuple[str, frozenset]] = set()
        for draft_path in sorted((DRAFT_DIR / repo_id).glob("*.json")):
            drafts = json.loads(draft_path.read_text(encoding="utf-8"))["tasks"]
            for raw in drafts:
                task, reason = repair_task(raw, nodes, edges, parents, by_pair)
                if task is None:
                    dropped += 1
                    print(f"{repo_id} {draft_path.name}: dropped: {reason}")
                    continue
                if task["query"] in seen_queries:
                    dropped += 1
                    print(f"{repo_id} {draft_path.name}: dropped: duplicate query")
                    continue
                node_set = frozenset(task["emitted_nodes"])
                if (task["query"], node_set) in seen_sets:
                    dropped += 1
                    print(f"{repo_id} {draft_path.name}: dropped: duplicate emitted_nodes")
                    continue
                seen_queries.add(task["query"])
                seen_sets.add((task["query"], node_set))
                repo_tasks.append({
                    "id": f"sherpa_{repo_id}_{len(repo_tasks)}",
                    "graph_id": f"{repo_id}/sherpa",
                    "split": SPLITS[repo_id],
                    "query": task["query"],
                    "kind": task["kind"],
                    "start_node": "root",
                    "emitted_nodes": task["emitted_nodes"],
                    "emitted_edges": task["emitted_edges"],
                    "optimal_path": task["optimal_path"],
                })
                kind_counts[task["kind"]] += 1
                kept += 1
                if reason:
                    print(f"{repo_id} {draft_path.name}: repaired: {reason}")
        tasks_by_split[SPLITS[repo_id]].extend(repo_tasks)
        print(f"{repo_id}: kept {kept}, dropped {dropped}")

    for split, tasks in tasks_by_split.items():
        write_json(TASK_DIR / "sherpa" / f"{split}.json", tasks)
    print(f"per-kind counts: {dict(kind_counts)}")


if __name__ == "__main__":
    main()

