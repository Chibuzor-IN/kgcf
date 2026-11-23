"""Convert StaRK-Prime into validation graph and task JSON files.

Expects the snap-stanford/stark Prime knowledge base unzipped under
data/stark_raw/skb/prime/processed and the QA files under data/stark_raw/qa.
The pickles are loaded with an unpickler that refuses every class, and the
tensors with weights_only, so the downloaded files cannot run code.

StaRK gives answer nodes but no start entity or gold path, so the start
entities are the knowledge-base nodes whose names appear in the query and
that lie within max_hops of an answer, and the gold paths are the shortest
paths from them. PrimeKG relations are symmetric and stored in both
directions, so each pair is kept once and both edges share its label. Tasks
come from StaRK's validation split and only feed our validation split.
"""

import argparse
import csv
import json
import pickle
import random
import re
from pathlib import Path

import torch

from triple_tasks import GRAPH_DIR, TASK_DIR, build_adjacency, build_graph_and_tasks, nearest_paths, write_json

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "stark_raw"
KB_DIR = RAW_DIR / "skb" / "prime" / "processed"
WORD_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
MAX_ANSWERS = 8
MAX_NAME_WORDS = 8
MIN_NAME_LENGTH = 4


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_pickle(name: str):
    with (KB_DIR / name).open("rb") as handle:
        return DataOnlyUnpickler(handle).load()


def node_key(index: int) -> str:
    return f"p{index}"


def load_knowledge_base() -> tuple[list[tuple[str, str, str]], dict[str, str], dict[str, list[str]]]:
    node_info = load_pickle("node_info.pkl")
    relation_names = load_pickle("edge_type_dict.pkl")
    edge_index = torch.load(KB_DIR / "edge_index.pt", weights_only=True)
    edge_types = torch.load(KB_DIR / "edge_types.pt", weights_only=True)

    summaries = {}
    names = {}
    for index, info in node_info.items():
        summaries[node_key(index)] = f"{info['name']} ({info['type']})"
        name = " ".join(WORD_PATTERN.findall(str(info["name"]).lower()))
        if len(name) >= MIN_NAME_LENGTH:
            names.setdefault(name, []).append(node_key(index))

    keep = edge_index[0] < edge_index[1]
    triples = [
        (node_key(source), relation_names[relation], node_key(target))
        for source, target, relation in zip(
            edge_index[0][keep].tolist(), edge_index[1][keep].tolist(), edge_types[keep].tolist()
        )
    ]
    return triples, summaries, names


def mentioned_nodes(query: str, names: dict[str, list[str]]) -> list[str]:
    words = WORD_PATTERN.findall(query.lower())
    found = []
    for length in range(min(MAX_NAME_WORDS, len(words)), 0, -1):
        for start in range(len(words) - length + 1):
            found.extend(names.get(" ".join(words[start:start + length]), []))
    return list(dict.fromkeys(found))


def load_questions(split: str) -> list[dict]:
    indices = {
        int(line) for line in (RAW_DIR / "qa" / "prime" / "split" / f"{split}.index").read_text().split()
    }
    with (RAW_DIR / "qa" / "prime" / "stark_qa" / "stark_qa.csv").open(encoding="utf-8") as handle:
        return [
            {"source_id": int(row["id"]), "query": row["query"], "answers": [node_key(i) for i in json.loads(row["answer_ids"])]}
            for row in csv.DictReader(handle)
            if int(row["id"]) in indices
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--distractors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    triples, summaries, names = load_knowledge_base()
    adjacency = build_adjacency(triples)
    print(f"knowledge graph: {len(triples)} triples, {len(adjacency)} entities")

    rows = [row for row in load_questions("val") if len(row["answers"]) <= MAX_ANSWERS]
    rng.shuffle(rows)
    questions = []
    for row in rows:
        if len(questions) >= args.count:
            break
        answers = set(row["answers"])
        starts = [
            node for node in mentioned_nodes(row["query"], names)
            if node not in answers and nearest_paths(adjacency, [node], answers, args.max_hops)
        ]
        if not starts or len(nearest_paths(adjacency, starts, answers, args.max_hops)) < len(answers):
            continue
        questions.append({
            "id": f"stark_prime_validation_{len(questions):04d}",
            "split": "validation",
            "query": row["query"],
            "start_nodes": starts,
            "answers": row["answers"],
            "source_id": row["source_id"],
        })
    print(f"stark_prime validation: kept {len(questions)} of {len(rows)} candidate questions")

    graph_id = "stark_prime/validation"
    graph, tasks = build_graph_and_tasks(
        graph_id, triples, questions, args.max_hops, args.distractors, rng,
        node_summaries=summaries, adjacency=adjacency, symmetric=True,
    )
    for task, question in zip(tasks, questions, strict=True):
        task["source_id"] = question["source_id"]
    write_json(GRAPH_DIR / f"{graph_id}.json", graph)
    write_json(TASK_DIR / "stark_prime" / "validation.json", tasks)
    print(f"Wrote {len(tasks)} tasks and a graph with {len(graph['nodes'])} nodes and {len(graph['edges'])} edges")


if __name__ == "__main__":
    main()
