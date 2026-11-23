# KEV decision dataset

Training data for the KEV decision model, which runs the per-step decisions of the kgcf crawler. Each row is one crawler step: the crawler is on a node of a knowledge graph and has to decide:

- whether to emit that node,
- which neighbors to explore,
- which edges to emit.

The files are produced by `kev_data.py` from the task graphs in `data/`:

```bash
uv run python kev_data.py
```

## Files

| file | rows | steps by source |
|---|---|---|
| `train.jsonl` | 14,811 | 909 synthetic, 3,667 metaqa, 3,599 rog_cwq, 3,384 rog_webqsp, 2,906 2wiki |
| `validation.jsonl` | 3,731 | 102 synthetic, 764 metaqa, 716 rog_cwq, 770 rog_webqsp, 549 2wiki, 773 stark_prime |
| `test.jsonl` | 2,837 | 151 synthetic, 617 metaqa, 722 rog_cwq, 768 rog_webqsp, 552 2wiki |

A step with more than 32 questions is split into several rows that share the same state.

How each source is split:

- **synthetic:** split by graph. Graphs 01–15 are train, 16–17 validation and 18–20 test.
- **metaqa:** tasks are clustered by the entities they share, and whole clusters go to one split, in the ratio 2/3 train, 1/6 validation, 1/6 test.
- **rog_cwq, rog_webqsp, 2wiki, stark_prime:** each uses its own `data/tasks/<dataset>/<split>.json`. stark_prime only appears in validation.

`sherpa` is registered as a source, but it currently has no task files.

## Row format

```json
{
  "state": {
    "query": "What does the entity that Harbor garden buys seasonal crops from do?",
    "still_needed": "What does the entity that Harbor garden buys seasonal crops from do?",
    "current_node": "Harbor garden offers shared plots to residents.",
    "neighbors": "- n10 via e6: Harbor garden buys seasonal crops from Xenia food cooperative. | Xenia food cooperative coordinates weekly produce subscriptions.\n- ..."
  },
  "questions": {
    "emit_node": {"type": "noul", "instructions": "Is the current node's own data related to the query or what is still needed?", "label": false, "src": "synthetic_emit_node"},
    "relevance:n10": {"type": "noul", "instructions": "Should the crawler explore neighbor n10 to find what is still needed?", "label": true, "src": "synthetic_relevance"},
    "emit_edge:e6": {"type": "noul", "instructions": "Is the relation in edge e6 related to the query?", "label": true, "src": "synthetic_emit_edge"}
  }
}
```

Each field of `state`:

- `query`: the user's question.
- `still_needed`: what the crawler still has to find. For the synthetic data it is the episode's rewritten value; for the task datasets it is the query itself.
- `current_node`: the summary of the node the crawler is on.
- `neighbors`: one line per outgoing edge, in the form `- <node_id> via <edge_id>: <relation> | <neighbor summary>`.

The question wording is defined in `decisions.py`. `label` is the target, and `src` is `<source>_<question>`, used to break down eval results.

## Questions and labels

Labels come from each task's gold tree: the gold `emitted_edges`, walked outward from the start node.

| question | asked | yes when | yes rate (train) |
|---|---|---|---|
| `emit_node` | once per step | the node is an answer, or an intermediate node on the gold tree. The start node is yes only if it is itself an answer. | 36% |
| `relevance:<node>` | once per neighbor | the neighbor is a child of the current node in the gold tree, i.e. exploring it leads toward the answer | 9% |
| `emit_edge:<edge>` | once per neighbor | the edge is on the gold tree | 7% |

The start node (an anchor entity, or a generic root such as a project or user node) is labelled no on purpose. It is only a way into the graph, so the crawler should not have to emit it every time.

### Negative steps

The gold tree only covers nodes the crawler should visit, so every one of those steps has emit_node yes except the start. To teach the model when not to emit, each task also gets steps on off-tree nodes: neighbors of tree nodes that are not themselves on the tree. These represent the crawler taking a wrong turn.

- There is about one such step per tree node, sampled with a fixed seed per task.
- `emit_node` and every `emit_edge` question are labelled no.
- `relevance` is yes only for neighbors that are answer nodes.
- `still_needed` is copied from the tree node the step branched off.

### Synthetic episodes

Synthetic episodes follow the same rules, but the path comes from the recorded episode steps rather than from walking gold edges:

- The first step keeps the episode's own `emit_node` label, and every later step is yes.
- `relevance` is yes for any node the episode visits later.
- `emit_edge` uses each step's recorded `emitted_edges`.

## Query styles

The queries are direct factual questions about named entities, in three main shapes:

1. **Single-hop lookup:** "where is wellsville missouri"
2. **Relation chain:** "What is the place of birth of the director of film Effie Gray (Film)?"
3. **Constraint or intersection:** "What country that uses the Lao Kip currency borders China?"

There are no statements or open-ended "what is relevant" queries. If those need to work, they have to be added to the data or rewritten into one of the shapes above before they reach the crawler.

## Training notes

- `kev.train` drops rows whose state is longer than `--max_state` tokens (1,536 in current runs). Very large nodes, such as roots with many children, may therefore never be trained on.
- Recent models are trained with `--init_from jaredpalmer/kev-0.8b --epochs 2 --shared_prefix 1`. The data from before the label changes is backed up outside the repo and is not covered here.
