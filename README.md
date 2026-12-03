# KGCF: Knowledge Graph Context Finder

KGCF finds the context a query needs inside a semantic knowledge graph by crawling it, instead of embedding every node up front. It starts at a given node, scores every neighbor's relevance to the query with a small decision model, and runs a best-first search over the most promising nodes. Nodes and edges that score above a cutoff are emitted as context.

It is deliberately generic: the same harness has run on movie trivia (MetaQA), Freebase (RoG-CWQ, RoG-WebQSP), Wikipedia (2WikiMultiHopQA), a biomedical graph (StaRK-Prime), personal memory graphs and code graphs indexed by Sherpa.

## How it works

- **Decision model ([Kev](https://github.com/jaredpalmer/kev)):** a fine-tuned Qwen3.5-0.8B classifier. Given the query, the current node and its neighbors, it returns a relevance score for each neighbor in one forward pass (~7 ms per step on an RTX 5090), instead of generating text.
- **Priority queue:** each neighbor is queued with its relevance score combined with its parent's, kept in log space so long paths don't underflow. Memory use grows with the queue, not with the size of the graph.
- **Two cutoffs:** a *traverse* cutoff decides which neighbors are worth exploring, and an *emit* cutoff decides which are returned. A neighbor above the emit cutoff is emitted along with the edge to it.
- **Query rewriter (experimental):** `rewriter_rl.py` trains Qwen3-1.7B with GRPO to rewrite raw issue text into 1–6 crawl queries. It isn't wired into the crawler yet.

## Running

KGCF talks to a Kev server over HTTP (default `http://127.0.0.1:8009`). From the [kev repo](https://github.com/jaredpalmer/kev):

```bash
python -m kev.serve --run <path to a Kev checkpoint> --port 8009
```

Then, from this repo:

```bash
uv sync

# Full crawls on 100 test tasks, emit cutoff 0.5, traverse cutoff 0.1
uv run python evaluate.py --dataset rog_cwq --split test --limit 100 \
  --emit-relevance-threshold 0.5 --traverse-threshold 0.1 --out outputs/eval/cwq.json

# Per-question decision quality
uv run python decision_eval.py --data outputs/kev_data/<set>/test.jsonl

# Rebuild Kev training data
uv run python kev_data.py --out outputs/kev_data/<name>
```

The raw datasets and the generated KG graphs are gitignored. Rebuild them with the `scripts/build_*_tasks.py` builders.

## Training data

Each row is one crawl step: the query, the current node and one yes/no question per neighbor shown (the gold neighbors plus a capped sample of distractors). A 1 means the neighbor is on a gold path. The knowledge graph set is 7,757 rows with ~53k neighbor questions, drawn from MetaQA, RoG-CWQ, RoG-WebQSP, 2WikiMultiHopQA and 20 hand-built synthetic graphs. Code rows come from 6 Sherpa-indexed Python repos, with synthetic issues and questions, capped at 50 queries per repo.

## Results

Precision / recall on full crawls (emit 0.5, traverse 0.1, up to 100 held-out tasks per dataset), for the best model:

| Dataset | Precision / recall |
|---|---|
| Synthetic | 0.55 / 0.95 |
| MetaQA | 0.52 / 0.67 |
| WebQSP | 0.63 / 0.67 |
| CWQ | 0.47 / 0.60 |
| 2Wiki | 0.65 / 0.86 |
| StaRK-Prime (never trained on) | 0.30 / 0.61 |
| Django, ContextBench (file level, rewritten queries) | 0.19 / 0.69 |

The Django result is on 10 tasks, so differences under about ±0.08 are noise.
