import json
from pathlib import Path

from datasets import Dataset, DatasetDict


DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(1, 16))
VAL_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(16, 18))
TEST_GRAPH_IDS = tuple(f"graph_{number:02d}" for number in range(18, 21))
SYSTEM_PROMPT = (
    "Navigate the knowledge graph one step at a time. Score the available "
    "neighbors, emit any nodes needed to answer the query, update what is still "
    "needed, and decide whether to stop."
)


def _load_json_files(directory: Path) -> list[dict]:
    """Load every JSON file in a directory in filename order."""
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]


def load_graphs() -> list[dict]:
    """Return the JSON objects stored in ``data/graphs``."""
    return _load_json_files(DATA_DIR / "graphs")


def load_episodes() -> list[dict]:
    """Return the JSON objects stored in ``data/episodes``."""
    return _load_json_files(DATA_DIR / "episodes")


def load_examples_by_graph(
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
                neighbors.append(
                    f'{target["id"]}: {target["summary"]}; '
                    f'relation: {edge["summary"]}'
                )

            scores = [
                f"{node_id}: {score}" for node_id, score in step["scores"].items()
            ]
            user_content = "\n\n".join(
                [
                    f'<query>\n{episode["query"]}\n</query>',
                    f'<still_needed>\n{step["still_needed"]}\n</still_needed>',
                    f'<current>\n{current_node["summary"]}\n</current>',
                    f'<neighbors>\n{"\n".join(neighbors)}\n</neighbors>',
                ]
            )
            assistant_content = "\n\n".join(
                [
                    f'<reasoning>\n{step["reasoning"]}\n</reasoning>',
                    f'<scores>\n{"\n".join(scores)}\n</scores>',
                    f'<emit>\n{json.dumps(step["emit"])}\n</emit>',
                    (
                        f'<still_needed>\n{step["next_still_needed"]}'
                        "\n</still_needed>"
                    ),
                    f'<stop>{str(step["stop"]).lower()}</stop>',
                ]
            )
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


def load_examples_by_graph_id(graph_id: str) -> list[dict]:
    """Return the training examples for a graph with a given ID."""
    if not graph_id or Path(graph_id).name != graph_id:
        raise ValueError(f"Invalid graph ID: {graph_id!r}")

    graph_path = DATA_DIR / "graphs" / f"{graph_id}.json"
    episodes_path = DATA_DIR / "episodes" / f"{graph_id}.json"
    if not graph_path.is_file() or not episodes_path.is_file():
        raise ValueError(f"Unknown graph ID: {graph_id!r}")

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    episode_file = json.loads(episodes_path.read_text(encoding="utf-8"))
    if episode_file.get("graph_id") != graph_id:
        raise ValueError(
            f"Episode file for {graph_id!r} belongs to "
            f"{episode_file.get('graph_id')!r}"
        )

    return load_examples_by_graph(graph, episode_file["episodes"])


def load_examples_by_graph_ids(graph_ids: tuple[str, ...]) -> list[dict]:
    """Return the combined examples for a sequence of graph IDs."""
    return [
        example
        for graph_id in graph_ids
        for example in load_examples_by_graph_id(graph_id)
    ]


train_examples = load_examples_by_graph_ids(TRAIN_GRAPH_IDS)
val_examples = load_examples_by_graph_ids(VAL_GRAPH_IDS)
test_examples = load_examples_by_graph_ids(TEST_GRAPH_IDS)

dataset = DatasetDict(
    {
        "train": Dataset.from_list(train_examples),
        "validation": Dataset.from_list(val_examples),
        "test": Dataset.from_list(test_examples),
    }
)
