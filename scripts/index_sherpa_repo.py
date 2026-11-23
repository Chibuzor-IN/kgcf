import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SHERPA_DIR = Path(os.environ.get("SHERPA_DIR", Path.home() / "Desktop" / "sherpa"))
MANIFEST_PATH = ROOT_DIR / "data" / "sherpa" / "repos.json"
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
ROOT_NODE_ID = "root"
LANGUAGE_TYPES = {"python": "py", "javascript": "js", "typescript": "ts", "go": "go"}


def setup_django():
    os.environ.setdefault("SHERPA_ENVIRONMENT", "local")
    os.environ.setdefault("SHERPA_SECRET_KEY", "local")
    os.environ["VIRTUAL_ENV"] = str(Path(sys.executable).parents[1])
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    sys.path.insert(0, str(SHERPA_DIR))

    from webserver.environment import SETTINGS_MODULE

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", SETTINGS_MODULE)

    import django

    django.setup()


def load_repo_record(repo_id: str) -> dict:
    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return next(record for record in records if record["id"] == repo_id)


async def build_project(project) -> None:
    from indexer.models import Entity, FileMetadata

    project.init_reference_finder()
    Entity.objects.bulk_create(project.parse_folder(""))
    FileMetadata.generate_metadata_for_project(project)
    await project.summarise_level_zero_entities()
    print(f"{project.name}: level-0 entities summarised", flush=True)
    await project.generate_references()
    print(f"{project.name}: references generated", flush=True)
    project.reference_finder.cleanup()
    level = 0
    while await project.rollup_graph(level):
        level += 1
    await project.create_root_node(level)
    print(f"{project.name}: rolled up to level {level}", flush=True)


def index_project(record: dict, reindex: bool):
    from indexer.models import Entity, Project, default_ignore_list_callable

    existing = Project.objects.filter(name=record["id"])
    project = existing.first()
    if project and (reindex or not Entity.objects.filter(project=project, type="root").exists()):
        existing.delete()
        project = None

    if project is None:
        project = Project.objects.create(
            name=record["id"],
            root_dir=str((ROOT_DIR / record["local_path"]).resolve()),
            language_type=LANGUAGE_TYPES[record["languages"][0]],
            ignore_list=default_ignore_list_callable() + record.get("ignore_list", []),
        )
        asyncio.run(build_project(project))
    return project


def entity_node_id(entity) -> str:
    if entity.type == "root":
        return ROOT_NODE_ID
    if entity.level == 0:
        return f"{entity.file_path}::{entity.type}::{entity.name}::{entity.start_line}"
    return f"component::{entity.level}::{entity.pk}"


def entity_summary(entity) -> str:
    description = entity.description or ""
    if entity.type == "root":
        return description or f"Project {entity.name}, the root of the repository."
    if entity.level == 0:
        location = f"{entity.file_path}:{entity.start_line}-{entity.end_line}"
        return f"{entity.type} {entity.name} in {location}. {description}".strip()
    if entity.type == "file":
        return f"File {entity.name}. {description}".strip()
    if entity.type == "folder":
        return description or f"Folder {entity.name}"
    return f"Component {entity.name} (level {entity.level}). {description}".strip()


def reference_summary(reference) -> str:
    from indexer.constants import ReferenceTypeChoices

    if reference.type == ReferenceTypeChoices.FILE_MEMBERSHIP:
        return f"{reference.from_entity.name} defines {reference.to_entity.name}"
    if reference.type == ReferenceTypeChoices.FOLDER_MEMBERSHIP:
        return f"The folder {reference.from_entity.name} contains {reference.to_entity.name}"
    relation = reference.type.replace("_", " ")
    return (
        reference.description
        or f"{reference.from_entity.name} {relation} {reference.to_entity.name}"
    )


def export_graph(project, repo_id: str, language: str) -> dict:
    from indexer.models import Entity, Reference

    entities = list(
        Entity.objects.filter(project=project)
        .prefetch_related("child_entities")
        .order_by("level", "pk")
    )
    node_ids = {}
    nodes = {}
    for entity in entities:
        node_id = entity_node_id(entity)
        if node_id in nodes:
            raise SystemExit(
                f"{repo_id}: duplicate node id {node_id!r} "
                f"(entity {entity.pk}, type {entity.type})"
            )
        node_ids[entity.pk] = node_id
        nodes[node_id] = {
            "id": node_id,
            "summary": entity_summary(entity),
            "kind": entity.type,
            "name": entity.name,
            "level": entity.level,
            "description": entity.description,
            "path": entity.file_path,
            "start_line": entity.start_line,
            "end_line": entity.end_line,
            "edges": [],
        }
    edges = []

    def add_edge(source: str, target: str, relation: str, summary: str, key: str, **metadata):
        digest = hashlib.sha256(f"{source}|{target}|{relation}|{key}".encode()).hexdigest()[:16]
        edge_id = f"edge::{digest}"
        edges.append({
            edge_id: {
                "source": source,
                "target": target,
                "relation": relation,
                "summary": summary,
                **metadata,
            }
        })
        nodes[source]["edges"].append(edge_id)

    for parent in entities:
        for child in parent.child_entities.all():
            if child.pk == parent.pk or child.pk not in node_ids:
                continue
            add_edge(
                node_ids[parent.pk],
                node_ids[child.pk],
                "contains",
                f"{parent.name} contains {child.name}",
                f"contains:{child.pk}",
            )

    references = Reference.objects.filter(from_entity__project=project).select_related(
        "from_entity", "to_entity"
    )
    for reference in references.order_by("pk"):
        if (
            reference.from_entity_id not in node_ids
            or reference.to_entity_id not in node_ids
        ):
            continue
        add_edge(
            node_ids[reference.from_entity_id],
            node_ids[reference.to_entity_id],
            reference.type,
            reference_summary(reference),
            str(reference.pk),
            path=reference.file_path,
            start_line=reference.start_line,
            weight=reference.weight,
        )

    return {
        "id": f"{repo_id}/sherpa",
        "repo_id": repo_id,
        "generator": "sherpa",
        "language": language,
        "nodes": sorted(nodes.values(), key=lambda node: node["id"]),
        "edges": sorted(edges, key=lambda edge: next(iter(edge))),
    }


def write_graph(repo_id: str, graph: dict) -> Path:
    output_dir = GRAPH_DIR / repo_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sherpa.json"
    output_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    return output_path


def verify_graph(repo_id: str, graph: dict) -> None:
    nodes = {node["id"]: node for node in graph["nodes"]}
    roots = [node_id for node_id in nodes if node_id == ROOT_NODE_ID]
    if len(roots) != 1:
        raise SystemExit(f"{repo_id}: expected exactly one root node, found {len(roots)}")
    edge_ids = [next(iter(edge_entry)) for edge_entry in graph["edges"]]
    if len(edge_ids) != len(set(edge_ids)):
        raise SystemExit(f"{repo_id}: {len(edge_ids) - len(set(edge_ids))} duplicate edge ids")
    root_level = nodes[ROOT_NODE_ID]["level"]
    above = [node_id for node_id, node in nodes.items() if node["level"] > root_level]
    if above:
        raise SystemExit(f"{repo_id}: {len(above)} nodes above root level, e.g. {above[:3]}")
    adjacency = {node_id: [] for node_id in nodes}
    for edge_entry in graph["edges"]:
        edge = next(iter(edge_entry.values()))
        if edge["source"] in adjacency:
            adjacency[edge["source"]].append(edge["target"])
    seen = {ROOT_NODE_ID}
    queue = [ROOT_NODE_ID]
    while queue:
        for neighbor in adjacency[queue.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    unreachable = sorted(set(nodes) - seen)
    if unreachable:
        raise SystemExit(f"{repo_id}: {len(unreachable)} nodes unreachable from root, e.g. {unreachable[:3]}")


def export_repo(repo_id: str, project_id: int) -> None:
    from indexer.models import Project

    try:
        language = load_repo_record(repo_id)["languages"][0]
    except StopIteration:
        language = "python"
    project = Project.objects.get(pk=project_id)
    graph = export_graph(project, repo_id, language)
    verify_graph(repo_id, graph)
    output_path = write_graph(repo_id, graph)
    print(
        f"{repo_id}: wrote {len(graph['nodes'])} nodes and {len(graph['edges'])} edges "
        f"to {output_path}"
    )


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    export_parser = subparsers.add_parser("export", help="export a graph without indexing")
    export_parser.add_argument("repo_id")
    export_parser.add_argument("--project-id", type=int, required=True)

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("repo_ids", nargs="*")
    index_parser.add_argument("--reindex", action="store_true")

    args = parser.parse_args()
    setup_django()

    if args.command == "export":
        export_repo(args.repo_id, args.project_id)
        return

    repo_ids = args.repo_ids or [
        record["id"] for record in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ]
    for repo_id in repo_ids:
        record = load_repo_record(repo_id)
        project = index_project(record, args.reindex)
        graph = export_graph(project, repo_id, record["languages"][0])
        verify_graph(repo_id, graph)
        output_path = write_graph(repo_id, graph)
        print(
            f"Wrote {len(graph['nodes'])} nodes and {len(graph['edges'])} edges "
            f"to {output_path}"
        )


if __name__ == "__main__":
    main()
