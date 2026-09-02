import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import jedi

from dependency_graph import construct_dependency_graph
from dependency_graph.graph_generator import GraphGeneratorType
from dependency_graph.models.language import Language
from dependency_graph.models.repository import Repository


ROOT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT_DIR / "data" / "crosscodeeval" / "repos.json"
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
LANGUAGES = {
    "python": Language.Python,
    "java": Language.Java,
    "typescript": Language.TypeScript,
    "csharp": Language.CSharp,
}


def load_repo_record(repo_id: str) -> dict:
    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return next(record for record in records if record["id"] == repo_id)


def relation_summary(relation: str) -> str:
    words = []
    current = ""
    for character in relation:
        if character.isupper() and current:
            words.append(current)
            current = character.lower()
        else:
            current += character.lower()
    words.append(current)
    return " ".join(words)


def convert_graph(raw_graph, repo_id: str, repo_root: Path, language: str) -> dict:
    nodes = {}
    edges = []
    edge_id_counts = {}

    def add_node(node_id: str, summary: str, **metadata):
        nodes[node_id] = {"id": node_id, "summary": summary, **metadata}

    def add_edge(source: str, target: str, relation: str, **metadata):
        edge_data = {
            "source": source,
            "target": target,
            "relation": relation,
            "summary": relation_summary(relation),
            **metadata,
        }
        signature = json.dumps(edge_data, sort_keys=True)
        digest = hashlib.sha256(signature.encode()).hexdigest()[:16]
        count = edge_id_counts.get(digest, 0)
        edge_id_counts[digest] = count + 1
        edge_id = f"edge::{digest}" if count == 0 else f"edge::{digest}:{count}"
        edges.append({edge_id: edge_data})

    def relative_path(file_path) -> Path | None:
        if file_path is None or str(file_path) == "None":
            return None
        path = Path(file_path).resolve()
        if not path.is_relative_to(repo_root):
            return None
        return path.relative_to(repo_root)

    def symbol_id(node, path: Path) -> str:
        location = node.location
        return (
            f"symbol::{path.as_posix()}::{node.type.value}::{node.name}::"
            f"{location.start_line}:{location.start_column}"
        )

    source_files = {
        path.relative_to(repo_root)
        for path in Repository(repo_root, LANGUAGES[language]).files
    }
    tracked_files = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    files = sorted(
        Path(path)
        for path in tracked_files.split("\0")
        if path and (repo_root / path).is_file()
    )
    folders = {Path(".")}
    for file_path in files:
        folders.update([file_path.parent, *file_path.parents])

    for folder in sorted(folders, key=lambda path: path.as_posix()):
        folder_path = folder.as_posix()
        add_node(
            f"folder::{folder_path}",
            f"Folder {folder_path} in repository {repo_id}.",
            kind="folder",
            path=folder_path,
        )

    for folder in sorted(folders, key=lambda path: path.as_posix()):
        if folder == Path("."):
            continue
        parent = folder.parent
        add_edge(f"folder::{parent.as_posix()}", f"folder::{folder.as_posix()}", "Contains")
        add_edge(f"folder::{folder.as_posix()}", f"folder::{parent.as_posix()}", "ContainedBy")

    for file_path in files:
        path_string = file_path.as_posix()
        file_id = f"file::{path_string}"
        folder_id = f"folder::{file_path.parent.as_posix()}"
        file_type = f"{language} source file" if file_path in source_files else "file"
        add_node(
            file_id,
            f"{file_type.capitalize()} {path_string}.",
            kind="file",
            path=path_string,
        )
        add_edge(folder_id, file_id, "Contains")
        add_edge(file_id, folder_id, "ContainedBy")

    raw_nodes = {}
    for node in raw_graph.get_nodes():
        path = relative_path(node.location.file_path)
        if path is None:
            continue
        node_id = symbol_id(node, path)
        source = node.get_text()
        summary = f"{node.type.value} {node.name} in {path.as_posix()}."
        if source:
            summary += f"\n\n{source}"
        add_node(
            node_id,
            summary,
            kind=node.type.value,
            name=node.name,
            path=path.as_posix(),
            start_line=node.location.start_line,
            start_column=node.location.start_column,
            end_line=node.location.end_line,
            end_column=node.location.end_column,
        )
        raw_nodes[node] = node_id

    for node, node_id in raw_nodes.items():
        file_id = f"file::{relative_path(node.location.file_path).as_posix()}"
        add_edge(file_id, node_id, "Defines")
        add_edge(node_id, file_id, "DefinedBy")

    for source, target, edge in raw_graph.get_edges():
        if source not in raw_nodes or target not in raw_nodes:
            continue
        metadata = {}
        if edge.location:
            edge_path = relative_path(edge.location.file_path)
            if edge_path is not None:
                metadata = {
                    "path": edge_path.as_posix(),
                    "start_line": edge.location.start_line,
                    "end_line": edge.location.end_line,
                }
        add_edge(raw_nodes[source], raw_nodes[target], edge.relation.name, **metadata)

    return {
        "id": f"{repo_id}/repofuse",
        "repo_id": repo_id,
        "generator": "repofuse",
        "language": language,
        "nodes": sorted(nodes.values(), key=lambda node: node["id"]),
        "edges": sorted(edges, key=lambda edge: next(iter(edge))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    args = parser.parse_args()

    record = load_repo_record(args.repo_id)
    language = record["languages"][0]
    repo_root = (ROOT_DIR / record["local_path"]).resolve()
    output_dir = GRAPH_DIR / args.repo_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "repofuse.json"

    jedi.settings.cache_directory = str(Path(tempfile.gettempdir()) / "kgcf-jedi-cache")
    repository = Repository(repo_root, LANGUAGES[language])
    generator = (
        GraphGeneratorType.JEDI
        if language == "python"
        else GraphGeneratorType.TREE_SITTER
    )
    raw_graph = construct_dependency_graph(repository, generator)
    graph = convert_graph(raw_graph, args.repo_id, repo_root, language)
    output_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(graph['nodes'])} nodes and {len(graph['edges'])} edges "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()
