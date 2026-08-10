from dataclasses import dataclass

@dataclass
class Node:
    id: str
    summary: str

@dataclass
class Edge:
    source: str
    target: str
    summary: str

class Graph:
    def __init__(self, nodes: list[Node], edges: list[Edge]):
        self.nodes = {node.id: node for node in nodes}

        self.outgoing = {node.id: [] for node in nodes}

        for edge in edges:
            self.outgoing[edge.source].append(edge)

    def get_node(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def neighbors(self, node_id: str) -> list[tuple[Node, Edge]]:
        return [
            (self.nodes[edge.target], edge)
            for edge in self.outgoing[node_id]
        ]
    
class SemanticGraphCrawler:
    _visited_nodes = set()
    _emitted_nodes = set()
    _priority_queue = []
    _current_node = None

    def __init__(self, graph: Graph, start_node: Node):
        self.graph = graph
        self._current_node = start_node