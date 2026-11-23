"""Convert model scenario records into sherpa draft batch files.

Reads target specs from data/sherpa/targets/<repo_id>.json (written by
sample_scenario_targets.py) and the matching scenario record for each spec
by name from the list in data/query_scenarios/<repo_id>.json, then writes
data/sherpa/drafts/<repo_id>/<batch>.json with one task per query form.
Target node ids are resolved from the exported graph; specs without a
scenario yet are recorded in the batch's "skipped" list.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT_DIR / "data" / "query_scenarios"
DRAFT_DIR = ROOT_DIR / "data" / "sherpa" / "drafts"
TARGET_DIR = ROOT_DIR / "data" / "sherpa" / "targets"
GRAPH_DIR = ROOT_DIR / "data" / "graphs"

FORMS = ["issue", "title", "how", "why", "what"]


def load_graph(repo_id: str) -> tuple[dict, dict, dict]:
    graph = json.loads((GRAPH_DIR / repo_id / "sherpa.json").read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for entry in graph["edges"]
        for edge_id, edge in entry.items()
    }
    parents = {
        edge["target"]: edge["source"]
        for edge in edges.values()
        if edge["relation"] == "contains"
    }
    return nodes, edges, parents


def resolve_target(repo_id: str, target: dict, nodes: dict) -> str:
    node_id = target.get("node_id")
    if node_id:
        if node_id not in nodes:
            raise SystemExit(f"{repo_id}: no node with id {node_id!r}")
        return node_id
    file_path = target["path"]
    name = target["name"]
    start_line = target["start_line"]
    matches = [
        candidate_id for candidate_id, node in nodes.items()
        if node.get("path") == file_path
        and node["name"] == name
        and node.get("start_line") == start_line
    ]
    if not matches:
        raise SystemExit(
            f"{repo_id}: no node for {file_path} {name} at line {start_line}"
        )
    if len(matches) > 1:
        raise SystemExit(
            f"{repo_id}: ambiguous target {file_path} {name} at line {start_line}: {matches}"
        )
    return matches[0]


def level2_ancestor(repo_id: str, node_id: str, nodes: dict, parents: dict) -> str:
    cursor = node_id
    while cursor in parents:
        cursor = parents[cursor]
        if nodes[cursor]["level"] == 2:
            return cursor
    raise SystemExit(f"{repo_id}: no level-2 ancestor found for {node_id}")


def build_drafts(repo_id: str, batch: int, scenario_dir: Path, out_dir: Path, model: str) -> None:
    specs = json.loads((TARGET_DIR / f"{repo_id}.json").read_text(encoding="utf-8"))
    nodes, edges, parents = load_graph(repo_id)
    scenario_path = scenario_dir / f"{repo_id}.json"
    records = {
        record["name"]: record
        for record in (json.loads(scenario_path.read_text(encoding="utf-8")) if scenario_path.exists() else [])
    }
    tasks = []
    skipped = []
    models = set()
    for spec in specs:
        emitted_nodes = [resolve_target(repo_id, target, nodes) for target in spec["targets"]]
        for edge_id in spec.get("edges", []):
            if edge_id not in edges:
                raise SystemExit(f"{repo_id}: spec {spec['id']} references unknown edge {edge_id!r}")
        record = records.get(spec["name"])
        if record is None:
            skipped.append({
                "emitted_nodes": emitted_nodes,
                "reason": f"missing scenario {spec['name']}",
                "raw": "",
            })
            continue
        models.add(record.get("model") or model)
        if record.get("skip"):
            skipped.append({
                "emitted_nodes": emitted_nodes,
                "reason": record.get("reason") or "skipped by writer",
                "raw": json.dumps(record),
            })
            continue
        community = level2_ancestor(repo_id, emitted_nodes[0], nodes, parents)
        if community != spec["community"]:
            raise SystemExit(
                f"{repo_id}: spec {spec['id']} community mismatch: "
                f"{spec['community']} != {community}"
            )
        for form in FORMS:
            tasks.append({
                "scenario_id": spec["id"],
                "form": form,
                "query": record[form],
                "kind": "behaviour",
                "scenario_kind": record["kind"],
                "emitted_nodes": emitted_nodes,
                "emitted_edges": list(spec.get("edges", [])),
                "uses_target_name": form in record.get("uses_target_name", []),
                "sampling": {
                    "relation": spec["relation"],
                    "community": community,
                },
                "scenario": record["scenario"],
            })

    out = out_dir / repo_id / f"{batch}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "repo_id": repo_id,
        "generator": {
            "model": ", ".join(sorted(models)) or model,
            "prompt_version": "kgcf-query-gen-v1",
            "created": datetime.now(timezone.utc).isoformat(),
        },
        "tasks": tasks,
        "skipped": skipped,
    }, indent=2), encoding="utf-8")
    missing = sum(1 for entry in skipped if entry["reason"].startswith("missing scenario"))
    print(f"wrote {out} ({len(tasks)} tasks, {len(skipped)} skipped, {missing} specs missing a scenario)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="*")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--scenarios-dir", type=Path, default=SCENARIO_DIR)
    parser.add_argument("--out", type=Path, default=DRAFT_DIR)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    repo_ids = args.repos or sorted(
        path.stem for path in TARGET_DIR.glob("*.json")
    )
    for repo_id in repo_ids:
        build_drafts(repo_id, args.batch, args.scenarios_dir, args.out, args.model)


if __name__ == "__main__":
    main()

