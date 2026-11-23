"""Convert RoG-CWQ and RoG-WebQSP into graph and task JSON files.

Expects the rmanluo/RoG-cwq and rmanluo/RoG-webqsp parquet shards under
data/rog_<dataset>_raw/data. Every question ships its own Freebase subgraph,
so every task gets its own graph (graph id rog_<dataset>/<split>/<index>).
Gold paths are the shortest paths from the question entities to each answer.
"""

import argparse
import random
from pathlib import Path

import pyarrow.parquet as pq

from triple_tasks import GRAPH_DIR, TASK_DIR, build_graph_and_tasks, write_json

ROOT_DIR = Path(__file__).resolve().parents[1]
SPLIT_SAMPLE_COUNTS = {"train": 500, "validation": 100, "test": 100}
NOISE_DOMAINS = {"common", "freebase", "type", "kg"}
MAX_ANSWERS = 8


def relation_label(relation: str) -> str:
    return " ".join(relation.split(".")[-2:])


def load_rows(dataset: str, split: str) -> list[dict]:
    raw_dir = ROOT_DIR / "data" / f"rog_{dataset}_raw" / "data"
    return [
        row
        for path in sorted(raw_dir.glob(f"{split}-*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def build_split(dataset: str, split: str, count: int, max_hops: int, distractors: int, rng: random.Random) -> list[dict]:
    rows = [
        row for row in load_rows(dataset, split)
        if row["q_entity"] and 0 < len(row["a_entity"]) <= MAX_ANSWERS
    ]
    rng.shuffle(rows)
    tasks = []
    for row in rows:
        if len(tasks) >= count:
            break
        triples = [
            (subject, relation_label(relation), obj)
            for subject, relation, obj in row["graph"]
            if relation.split(".")[0] not in NOISE_DOMAINS
        ]
        graph_id = f"rog_{dataset}/{split}/{len(tasks):04d}"
        graph, built = build_graph_and_tasks(
            graph_id,
            triples,
            [{
                "id": f"rog_{dataset}_{split}_{len(tasks):04d}",
                "split": split,
                "query": row["question"],
                "start_nodes": row["q_entity"],
                "answers": row["a_entity"],
            }],
            max_hops,
            distractors,
            rng,
        )
        if not built:
            continue
        built[0]["source_id"] = row["id"]
        write_json(GRAPH_DIR / f"{graph_id}.json", graph)
        tasks.append(built[0])
    print(f"rog_{dataset} {split}: kept {len(tasks)} of {len(rows)} candidate questions")
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cwq", "webqsp"])
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--distractors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for dataset in args.datasets:
        rng = random.Random(args.seed)
        for split, count in SPLIT_SAMPLE_COUNTS.items():
            write_json(
                TASK_DIR / f"rog_{dataset}" / f"{split}.json",
                build_split(dataset, split, count, args.max_hops, args.distractors, rng),
            )


if __name__ == "__main__":
    main()
