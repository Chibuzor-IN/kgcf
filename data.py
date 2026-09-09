import json
from pathlib import Path

from datasets import Dataset, DatasetDict


DATA_DIR = Path(__file__).resolve().parent / "data"
CROSSCODEEVAL_DIR = DATA_DIR / "crosscodeeval"
SUPPORTED_REPO_IDS = tuple(
    json.loads((CROSSCODEEVAL_DIR / "supported_repos.json").read_text(encoding="utf-8"))
)
TRAIN_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(1, 16))
VAL_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(16, 18))
TEST_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(18, 21))
DUMMY_RL_GRAPH_IDS = tuple(
    path.stem for path in sorted((DATA_DIR / "tasks").glob("graph_*.json"))
)
SYSTEM_PROMPT = (
    "Navigate the knowledge graph one step at a time. Score the available "
    "neighbors, set emit_node to true only when the current node's own summary "
    "is needed to answer the query, emit edge IDs only when their relation is "
    "needed, update what is still needed, and decide whether to stop. Return "
    "scores as a JSON array of objects with node_id and score fields. Every "
    "score node_id must be copied verbatim from a neighbor node_id, and every "
    "emitted edge ID must be copied verbatim from a neighbor via_edge; never "
    "invent, modify, or combine IDs. Score only the nodes listed in neighbors; "
    "never score the current node itself, and when the neighbors list is empty "
    "return an empty scores array. still_needed is strictly for tracking what information is "
    "still required to answer the query. Respond only with valid JSON."
)

def load_graph_data_by_id(graph_id: str) -> dict:
    """Load the JSON data for one graph."""
    graph_path = DATA_DIR / "graphs" / f"{graph_id}.json"
    return json.loads(graph_path.read_text(encoding="utf-8"))


def load_sft_examples_by_graph(
    graph: dict,
    episodes: list[dict],
) -> list[dict]:
    """Create one three-message training example for every episode step."""
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    }

    examples = []
    for episode in episodes:
        for step in episode["steps"]:
            current_node = nodes[step["current_node"]]
            neighbors = []
            for edge_id in current_node["edges"]:
                edge = edges[edge_id]
                target = nodes[edge["target"]]
                neighbors.append({
                    "node_id": target["id"],
                    "via_edge": edge_id,
                    "summary": target["summary"],
                    "relation": edge["summary"],
                })

            user_content = json.dumps({
                "query": episode["query"],
                "still_needed": step["still_needed"],
                "current": current_node["summary"],
                "neighbors": neighbors,
            })
            assistant_content = json.dumps({
                "reasoning": step["reasoning"],
                "scores": step["scores"],
                "emit_node": step["emit_node"],
                "emitted_edges": step["emitted_edges"],
                "still_needed": step["next_still_needed"],
                "stop": step["stop"],
            })
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ]
                }
            )

    return examples


def load_sft_examples_by_graph_id(graph_id: str) -> list[dict]:
    """Return the training examples for a graph with a given ID."""
    graph = load_graph_data_by_id(graph_id)
    episodes_path = DATA_DIR / "episodes" / f"{graph_id}.json"
    episode_file = json.loads(episodes_path.read_text(encoding="utf-8"))
    return load_sft_examples_by_graph(graph, episode_file["episodes"])


def load_sft_examples_by_graph_ids(graph_ids: tuple[str, ...]) -> list[dict]:
    """Return the combined examples for a sequence of graph IDs."""
    return [
        example
        for graph_id in graph_ids
        for example in load_sft_examples_by_graph_id(graph_id)
    ]

def load_rl_tasks_by_graph_id(graph_id: str) -> list[dict]:
    """Load the reinforcement-learning tasks for one graph."""
    task_path = DATA_DIR / "tasks" / f"{graph_id}.json"
    return json.loads(task_path.read_text(encoding="utf-8"))

def load_rl_tasks_by_graph_ids(graph_ids: tuple[str, ...]) -> list[dict]:
    """Return the combined RL tasks for a sequence of graph IDs."""
    return [
        task
        for graph_id in graph_ids
        for task in load_rl_tasks_by_graph_id(graph_id)
    ]


def supported_crosscodeeval_graph_ids() -> tuple[str, ...]:
    """Return every indexed graph for the supported CrossCodeEval repositories."""
    graph_ids = []
    for repo_id in SUPPORTED_REPO_IDS:
        for graph_path in sorted((DATA_DIR / "graphs" / repo_id).glob("*.json")):
            graph_ids.append(f"{repo_id}/{graph_path.stem}")
    return tuple(graph_ids)


METAQA_GRAPH_IDS = tuple(
    f"metaqa/{path.stem}"
    for path in sorted((DATA_DIR / "graphs" / "metaqa").glob("*.json"))
)


def supported_metaqa_graph_ids() -> tuple[str, ...]:
    """Return every indexed MetaQA graph."""
    return METAQA_GRAPH_IDS


def _rollout_example(task: dict) -> dict:
    """Convert one RL task into a rollout training example."""
    repo_id = task["graph_id"].split("/", maxsplit=1)[0]
    rollout_prompt = {
        "task_id": task["id"],
        "repo_id": repo_id,
        "graph_id": task["graph_id"],
        "query": task["query"],
        "start_node": task["start_node"],
    }
    return {
        "prompt": json.dumps(rollout_prompt),
        "task_id": task["id"],
        "repo_id": repo_id,
        "graph_id": task["graph_id"],
        "target_nodes": task["emitted_nodes"],
        "target_edges": task["emitted_edges"],
        "optimal_path": task["optimal_path"],
    }


def _build_rl_examples(graph_ids: tuple[str, ...]) -> list[dict]:
    return [
        _rollout_example(task)
        for task in load_rl_tasks_by_graph_ids(graph_ids)
    ]

train_sft_examples = load_sft_examples_by_graph_ids(TRAIN_GRAPH_IDS)
val_sft_examples = load_sft_examples_by_graph_ids(VAL_GRAPH_IDS)
test_sft_examples = load_sft_examples_by_graph_ids(TEST_GRAPH_IDS)


def build_sft_dataset() -> DatasetDict:
    """Build the SFT dataset from the preloaded split examples."""
    return DatasetDict(
        {
            "train": Dataset.from_list(train_sft_examples),
            "validation": Dataset.from_list(val_sft_examples),
            "test": Dataset.from_list(test_sft_examples),
        }
    )


def build_rl_dataset() -> DatasetDict:
    return build_metaqa_rl_dataset()
    """Train on CrossCodeEval and evaluate on the default dummy graphs."""
    return DatasetDict(
        {
            "train": Dataset.from_list(
                _build_rl_examples(supported_crosscodeeval_graph_ids())
            ),
            "validation": Dataset.from_list(_build_rl_examples(DUMMY_RL_GRAPH_IDS)),
            "test": Dataset.from_list(_build_rl_examples(DUMMY_RL_GRAPH_IDS)),
        }
    )


def build_metaqa_rl_dataset() -> DatasetDict:
    """Build the RL dataset from the MetaQA tasks, split by their split field."""
    examples = {"train": [], "validation": [], "test": []}
    split_names = {"train": "train", "dev": "validation", "test": "test"}
    for task in load_rl_tasks_by_graph_ids(supported_metaqa_graph_ids()):
        examples[split_names[task["split"]]].append(_rollout_example(task))
    return DatasetDict(
        {split: Dataset.from_list(split_examples) for split, split_examples in examples.items()}
    )
