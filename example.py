import json
from pathlib import Path

from sft import checkpoint_model
from harness import Edge, Graph, Node, SemanticGraphCrawler


def load_graph(path: str | Path) -> Graph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    nodes = [
        Node(id=node["id"], summary=node["summary"])
        for node in data["nodes"]
    ]

    edges = [
        Edge(
            id=edge_id,
            source=edge["source"],
            target=edge["target"],
            summary=edge["summary"],
        )
        for edge_entry in data["edges"]
        for edge_id, edge in edge_entry.items()
    ]

    return Graph(nodes=nodes, edges=edges)


graph = load_graph("data/graphs/graph_01.json")
crawler = SemanticGraphCrawler(checkpoint_model, graph)

generation_kwargs = {
    "return_dict_in_generate": True,
    "output_scores": True,
}

result = crawler.crawl(
    query="What does the entity that Harbor garden buys seasonal crops from do?",
    start_node_id="n5",
    generation_kwargs=generation_kwargs
)

# print(result)