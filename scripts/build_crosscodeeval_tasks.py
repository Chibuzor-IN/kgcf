import argparse
import json
import re
import tarfile
from collections import deque
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from curriculum import add_curriculum_variants


ROOT_DIR = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = ROOT_DIR / "data" / "crosscodeeval" / "crosscodeeval_data.tar.xz"
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
TASK_DIR = ROOT_DIR / "data" / "tasks"
TASK_MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
task_tokenizer = AutoTokenizer.from_pretrained(TASK_MODEL_ID)
task_model = AutoModelForCausalLM.from_pretrained(
    TASK_MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto",
)
FALLBACK_QUERIES = {
    "project_cc_python/3985": (
        "What hnswlib index is created for the brute-force baseline in the recall "
        "test, and how is it configured?"
    ),
}
QUERY_SYSTEM_PROMPT = (
    "Write one short, direct natural-language question about the codebase whose "
    "answer is the missing code. Ask what or how the code behaves; do not mention "
    "a completion, missing code, repository context, or the reference answer. Do "
    "not reveal or repeat any forbidden term. The missing code must directly "
    "answer the question. Return only valid JSON with a query field."
)
GOLD_CONTEXT_SYSTEM_PROMPT = (
    "Select the minimal repository context needed to answer the query. "
    "Return only valid JSON with node_ids and edge_ids arrays. Use only IDs "
    "from the supplied candidates."
)


def generate_with_task_model(
    prompt: str,
    system_prompt: str,
    max_new_tokens: int,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    inputs = task_tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(task_model.device)
    with torch.inference_mode():
        outputs = task_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
    completion = outputs[0, inputs["input_ids"].shape[-1] :]
    return task_tokenizer.decode(completion, skip_special_tokens=True)


def load_dataset_tasks(repo_id: str, language: str) -> list[dict]:
    tasks = []
    with tarfile.open(ARCHIVE_PATH, "r:xz") as archive:
        task_file = archive.extractfile(f"{language}/line_completion.jsonl")
        for line in task_file:
            task = json.loads(line)
            if task["metadata"]["repository"] == repo_id:
                tasks.append(task)
    return tasks


def shortest_path_nodes(graph: dict, start: str, target: str) -> list[str]:
    outgoing = {}
    for edge_entry in graph["edges"]:
        edge_id, edge = next(iter(edge_entry.items()))
        outgoing.setdefault(edge["source"], []).append((edge["target"], edge_id))

    queue = deque([start])
    previous = {start: None}
    while queue:
        node = queue.popleft()
        if node == target:
            break
        for neighbor, _ in sorted(outgoing.get(node, [])):
            if neighbor in previous:
                continue
            previous[neighbor] = node
            queue.append(neighbor)

    path = [target]
    node = target
    while previous[node] is not None:
        node = previous[node]
        path.append(node)
    return list(reversed(path))


def answer_nodes(
    graph: dict,
    file_path: str,
    start_line: int,
    start_column: int,
    end_line: int,
    end_column: int,
) -> list[str]:
    candidates = []
    for node in graph["nodes"]:
        if node.get("path") != file_path or node.get("start_line") is None:
            continue
        starts_before_answer = node["start_line"] < start_line or (
            node["start_line"] == start_line
            and node["start_column"] <= start_column
        )
        ends_after_answer = node["end_line"] > end_line or (
            node["end_line"] == end_line
            and node["end_column"] >= end_column
        )
        if starts_before_answer and ends_after_answer:
            candidates.append(node)

    smallest_span = min(
        (
            node["end_line"] - node["start_line"],
            node["end_column"] - node["start_column"],
        )
        for node in candidates
    )
    return sorted(
        node["id"]
        for node in candidates
        if (
            node["end_line"] - node["start_line"],
            node["end_column"] - node["start_column"],
        )
        == smallest_span
    )


def answer_edges(
    graph: dict,
    target_nodes: list[str],
    file_path: str,
    start_line: int,
    end_line: int,
) -> list[str]:
    targets = set(target_nodes)
    edges = []
    for edge_entry in graph["edges"]:
        edge_id, edge = next(iter(edge_entry.items()))
        if edge.get("path") != file_path or edge.get("start_line") is None:
            continue
        overlaps_answer = edge["start_line"] <= end_line and edge["end_line"] >= start_line
        touches_target = edge["source"] in targets or edge["target"] in targets
        if overlaps_answer and touches_target:
            edges.append(edge_id)
    return edges


def select_gold_context(
    query: str,
    answer: str,
    graph: dict,
    candidate_node_ids: list[str],
    candidate_edge_ids: list[str],
) -> tuple[list[str], list[str]]:
    nodes_by_id = {node["id"]: node for node in graph["nodes"]}
    edges_by_id = {
        edge_id: edge
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    }
    model_input = {
        "query": query,
        "reference_answer": answer,
        "candidate_nodes": [nodes_by_id[node_id] for node_id in candidate_node_ids],
        "candidate_edges": [
            {"id": edge_id, **edges_by_id[edge_id]}
            for edge_id in candidate_edge_ids
        ],
    }
    response = generate_with_task_model(
        json.dumps(model_input),
        system_prompt=GOLD_CONTEXT_SYSTEM_PROMPT,
        max_new_tokens=512,
    )
    selection = json.loads(response)
    assert set(selection["node_ids"]) <= set(candidate_node_ids)
    assert set(selection["edge_ids"]) <= set(candidate_edge_ids)
    return selection["node_ids"], selection["edge_ids"]


def generate_query(dataset_task: dict) -> str:
    surrounding_code = dataset_task["prompt"] + dataset_task["right_context"]
    answer_terms = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", dataset_task["groundtruth"]))
    forbidden_terms = sorted(
        term
        for term in answer_terms
        if re.search(rf"\b{re.escape(term)}\b", surrounding_code) is None
    )
    code_before = "\n".join(dataset_task["prompt"].splitlines()[-4:])
    model_input = {
        "target_file": dataset_task["metadata"]["file"],
        "code_before": code_before,
        "missing_code": dataset_task["groundtruth"],
        "forbidden_terms": forbidden_terms,
    }
    response = generate_with_task_model(
        json.dumps(model_input),
        system_prompt=QUERY_SYSTEM_PROMPT,
        max_new_tokens=256,
    )
    query = json.loads(response)["query"]
    assert all(term.lower() not in query.lower() for term in forbidden_terms)
    return query


def build_tasks(repo_id: str, use_llm: bool = True) -> list[dict]:
    assert use_llm
    graph_path = GRAPH_DIR / repo_id / "repofuse.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    dataset_tasks = load_dataset_tasks(repo_id, graph["language"])
    tasks = []

    for dataset_task in dataset_tasks:
        metadata = dataset_task["metadata"]
        start_line = metadata["groundtruth_start_lineno"] + 1
        prompt_last_line = dataset_task["prompt"].rsplit("\n", maxsplit=1)[-1]
        start_column = len(prompt_last_line) + 1
        answer_lines = dataset_task["groundtruth"].split("\n")
        end_line = start_line + len(answer_lines) - 1
        end_column = (
            start_column + len(answer_lines[-1])
            if len(answer_lines) == 1
            else len(answer_lines[-1]) + 1
        )
        targets = answer_nodes(
            graph,
            metadata["file"],
            start_line,
            start_column,
            end_line,
            end_column,
        )

        query = generate_query(dataset_task)
        candidate_edges = answer_edges(
            graph,
            targets,
            metadata["file"],
            start_line,
            end_line,
        )
        gold_nodes, gold_edges = (
            select_gold_context(
                query,
                dataset_task["groundtruth"],
                graph,
                targets,
                candidate_edges,
            )
            if use_llm
            else (targets, candidate_edges)
        )

        optimal_path = []
        for target in gold_nodes:
            for node_id in shortest_path_nodes(graph, "folder::.", target):
                if node_id not in optimal_path:
                    optimal_path.append(node_id)

        tasks.append(
            {
                "id": metadata["task_id"].replace("/", "_"),
                "graph_id": graph["id"],
                "query": query,
                "start_node": "folder::.",
                "optimal_path": optimal_path,
                "emitted_nodes": gold_nodes,
                "emitted_edges": gold_edges,
            }
        )

    # Curriculum: keep every long-path task and add 1-hop and 2-hop variants
    # that start partway along the optimal path.
    return add_curriculum_variants(tasks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    tasks = build_tasks(args.repo_id, use_llm=not args.skip_llm)
    output_dir = TASK_DIR / args.repo_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "repofuse.json"
    output_path.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} tasks to {output_path}")


if __name__ == "__main__":
    main()
