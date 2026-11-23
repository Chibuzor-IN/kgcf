import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
METAQA_GRAPH_IDS = tuple(
    f"metaqa/{path.stem}"
    for path in sorted((DATA_DIR / "graphs" / "metaqa").glob("*.json"))
)


def load_graph_data_by_id(graph_id: str) -> dict:
    """Load the JSON data for one graph."""
    graph_path = DATA_DIR / "graphs" / f"{graph_id}.json"
    return json.loads(graph_path.read_text(encoding="utf-8"))


def load_rl_tasks_by_graph_id(graph_id: str) -> list[dict]:
    """Load the reinforcement-learning tasks for one graph."""
    task_path = DATA_DIR / "tasks" / f"{graph_id}.json"
    return json.loads(task_path.read_text(encoding="utf-8"))
