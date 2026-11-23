"""Convert 2WikiMultiHopQA into graph and task JSON files.

Expects the xanhho/2WikiMultihopQA train.parquet and dev.parquet under
data/2wiki_raw. The knowledge graph is the union of the evidence triples of
every train and dev question, so distractor neighbors are real facts from
other questions. Only compositional and inference questions are kept: they
follow one evidence chain from a start entity to an answer entity, which
becomes the gold path. Train tasks come from the train split; validation and
test tasks are disjoint halves of the dev split. Each split gets its own
pruned graph (graph id 2wiki/<split>).
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from triple_tasks import GRAPH_DIR, TASK_DIR, build_adjacency, build_graph_and_tasks, write_json

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "2wiki_raw"
SPLIT_SAMPLE_COUNTS = {"train": 500, "validation": 100, "test": 100}
QUESTION_TYPES = {"compositional", "inference"}


def load_rows(name: str) -> list[dict]:
    rows = pq.read_table(RAW_DIR / f"{name}.parquet", columns=["_id", "type", "question", "evidences", "answer"]).to_pylist()
    for row in rows:
        row["evidences"] = [evidence for evidence in json.loads(row["evidences"]) if len(evidence) == 3]
    return rows


def chain(row: dict) -> list[tuple[str, str, str]] | None:
    evidences = [tuple(evidence) for evidence in row["evidences"]]
    if len(evidences) < 2 or evidences[-1][2] != row["answer"]:
        return None
    if any(previous[2] != current[0] for previous, current in zip(evidences, evidences[1:])):
        return None
    if len({evidence[0] for evidence in evidences} | {evidences[-1][2]}) != len(evidences) + 1:
        return None
    return evidences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distractors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    rows = {"train": load_rows("train"), "dev": load_rows("dev")}
    triple_index = {}
    for split_rows in rows.values():
        for row in split_rows:
            for evidence in row["evidences"]:
                triple_index.setdefault(tuple(evidence), len(triple_index))
    triples = list(triple_index)
    adjacency = build_adjacency(triples)
    print(f"knowledge graph: {len(triples)} triples, {len(adjacency)} entities")

    candidates = {}
    for name, split_rows in rows.items():
        kept = [row for row in split_rows if row["type"] in QUESTION_TYPES and chain(row)]
        rng.shuffle(kept)
        candidates[name] = kept
    sources = {
        "train": candidates["train"],
        "validation": candidates["dev"][: len(candidates["dev"]) // 2],
        "test": candidates["dev"][len(candidates["dev"]) // 2:],
    }

    for split, count in SPLIT_SAMPLE_COUNTS.items():
        questions = []
        for row in sources[split][:count]:
            evidences = chain(row)
            questions.append({
                "id": f"2wiki_{split}_{len(questions):04d}",
                "split": split,
                "query": row["question"],
                "type": row["type"],
                "start_nodes": [evidences[0][0]],
                "answers": [row["answer"]],
                "gold_path": [(evidence[2], triple_index[evidence], True) for evidence in evidences],
            })
        graph_id = f"2wiki/{split}"
        graph, tasks = build_graph_and_tasks(
            graph_id, triples, questions, 0, args.distractors, rng, adjacency=adjacency,
        )
        write_json(GRAPH_DIR / f"{graph_id}.json", graph)
        write_json(TASK_DIR / "2wiki" / f"{split}.json", tasks)
        print(
            f"2wiki {split}: {len(tasks)} tasks, graph with {len(graph['nodes'])} nodes "
            f"and {len(graph['edges'])} edges"
        )


if __name__ == "__main__":
    main()
