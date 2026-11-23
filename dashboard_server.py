import argparse
import json
import mimetypes
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from data import DATA_DIR, load_graph_data_by_id


TASKS_DIR = DATA_DIR / "tasks"
DIST_DIR = Path(__file__).resolve().parent / "dashboard" / "dist"


def index_graph(graph: dict) -> dict:
    nodes = {node["id"]: node["summary"] for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    }
    outgoing = {node_id: [] for node_id in nodes}
    for edge_id, edge in edges.items():
        outgoing.setdefault(edge["source"], []).append(edge_id)
    return {"nodes": nodes, "edges": edges, "outgoing": outgoing}


def path_edges(index: dict, path: list[str], emitted_edges: set[str]) -> list[str]:
    result = []
    for source, target in zip(path, path[1:]):
        candidates = [
            edge_id
            for edge_id in index["outgoing"].get(source, [])
            if index["edges"][edge_id]["target"] == target
        ]
        if not candidates:
            candidates = [
                edge_id
                for edge_id in index["outgoing"].get(target, [])
                if index["edges"][edge_id]["target"] == source
            ]
        preferred = [edge_id for edge_id in candidates if edge_id in emitted_edges]
        if preferred or candidates:
            result.append((preferred or candidates)[0])
    return result


def task_subgraph(task: dict, index: dict, context: int, full_threshold: int) -> dict:
    start_nodes = task.get("start_nodes") or [task["start_node"]]
    emitted_edges = set(task["emitted_edges"])
    gold_edges = path_edges(index, task["optimal_path"], emitted_edges)

    core = set(task["optimal_path"]) | set(start_nodes) | set(task["emitted_nodes"])
    for edge_id in emitted_edges | set(gold_edges):
        edge = index["edges"].get(edge_id)
        if edge:
            core.update((edge["source"], edge["target"]))

    if len(index["nodes"]) <= full_threshold:
        edge_ids = set(index["edges"])
        hidden = {}
    else:
        edge_ids = set(gold_edges) | (emitted_edges & set(index["edges"]))
        hidden = {}
        for node_id in core:
            outgoing = index["outgoing"].get(node_id, [])
            internal = [e for e in outgoing if index["edges"][e]["target"] in core]
            external = [e for e in outgoing if index["edges"][e]["target"] not in core]
            edge_ids.update(internal)
            edge_ids.update(external[:context])
            if len(external) > context:
                hidden[node_id] = len(external) - context

    node_ids = set(core)
    for edge_id in edge_ids:
        edge = index["edges"][edge_id]
        node_ids.update((edge["source"], edge["target"]))

    return {
        "nodes": [
            {
                "id": node_id,
                "summary": index["nodes"].get(node_id, "<missing>"),
                "degree": len(index["outgoing"].get(node_id, [])),
                "hidden": hidden.get(node_id, 0),
            }
            for node_id in sorted(node_ids)
        ],
        "edges": [
            {"id": edge_id, **index["edges"][edge_id]}
            for edge_id in sorted(edge_ids)
        ],
        "gold_edges": gold_edges,
        "start_nodes": start_nodes,
        "graph_size": [len(index["nodes"]), len(index["edges"])],
    }


@lru_cache(maxsize=16)
def graph_index(graph_id: str) -> dict:
    index = index_graph(load_graph_data_by_id(graph_id))
    index["incoming"] = {}
    for edge_id, edge in index["edges"].items():
        index["incoming"].setdefault(edge["target"], []).append(edge_id)
    return index


@lru_cache(maxsize=64)
def load_tasks(name: str) -> list[dict]:
    path = (TASKS_DIR / name).resolve()
    if not path.is_relative_to(TASKS_DIR.resolve()) or path.suffix != ".json":
        raise FileNotFoundError(name)
    return json.loads(path.read_text(encoding="utf-8"))


def list_datasets() -> list[dict]:
    datasets = []
    for path in sorted(TASKS_DIR.rglob("*.json")):
        name = path.relative_to(TASKS_DIR).as_posix()
        tasks = load_tasks(name)
        datasets.append({
            "name": name,
            "count": len(tasks),
            "hops": [len(task["optimal_path"]) - 1 for task in tasks],
        })
    return datasets


def list_tasks(name: str) -> list[dict]:
    return [
        {
            "id": task["id"],
            "query": task["query"],
            "graph_id": task["graph_id"],
            "hops": len(task["optimal_path"]) - 1,
            "emitted": len(task["emitted_nodes"]) + len(task["emitted_edges"]),
            "type": task.get("type"),
        }
        for task in load_tasks(name)
    ]


def get_task(name: str, task_id: str, context: int, full_threshold: int) -> dict:
    task = next(task for task in load_tasks(name) if task["id"] == task_id)
    return {"task": task, **task_subgraph(task, graph_index(task["graph_id"]), context, full_threshold)}


def get_neighbors(graph_id: str, node_id: str, limit: int) -> dict:
    index = graph_index(graph_id)
    outgoing = index["outgoing"].get(node_id, [])
    incoming = index["incoming"].get(node_id, [])
    edge_ids = outgoing[:limit] + incoming[:limit]
    node_ids = {node_id}
    for edge_id in edge_ids:
        edge = index["edges"][edge_id]
        node_ids.update((edge["source"], edge["target"]))
    return {
        "nodes": [
            {
                "id": neighbor_id,
                "summary": index["nodes"].get(neighbor_id, "<missing>"),
                "degree": len(index["outgoing"].get(neighbor_id, [])),
                "hidden": 0,
            }
            for neighbor_id in sorted(node_ids)
        ],
        "edges": [{"id": edge_id, **index["edges"][edge_id]} for edge_id in edge_ids],
        "out_degree": len(outgoing),
        "in_degree": len(incoming),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        params = {key: values[0] for key, values in parse_qs(url.query).items()}
        try:
            if url.path == "/api/datasets":
                return self.send_json(list_datasets())
            if url.path == "/api/tasks":
                return self.send_json(list_tasks(params["dataset"]))
            if url.path == "/api/task":
                return self.send_json(get_task(
                    params["dataset"],
                    params["id"],
                    int(params.get("context", 8)),
                    int(params.get("full_threshold", 150)),
                ))
            if url.path == "/api/neighbors":
                return self.send_json(get_neighbors(
                    params["graph_id"], params["node"], int(params.get("limit", 25))
                ))
        except (KeyError, StopIteration, FileNotFoundError, ValueError) as error:
            return self.send_json({"error": repr(error)}, status=404)
        self.send_static(url.path)

    def send_json(self, payload, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_static(self, path: str):
        target = (DIST_DIR / path.lstrip("/")).resolve()
        if not target.is_relative_to(DIST_DIR) or not target.is_file():
            target = DIST_DIR / "index.html"
        if not target.is_file():
            return self.send_json({"error": "dashboard not built; run npm run build in dashboard/"}, status=404)
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the task dashboard and its API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
