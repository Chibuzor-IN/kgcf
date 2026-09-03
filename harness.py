import heapq
import json

from dataclasses import dataclass
from typing import Annotated, Dict, List, Optional, Set

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from base import generate
from data import SYSTEM_PROMPT, load_graph_data_by_id

INVALID_JSON_REASON = "invalid_json"
INVALID_SCHEMA_REASON = "invalid_response_schema"
HALLUCINATED_NODE_REASON = "hallucinated_node_id"
LOG_DATA = True


class NeighborScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: StrictStr
    score: Annotated[StrictInt | StrictFloat, Field(ge=0, le=1)]


class TurnResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasoning: StrictStr
    scores: list[NeighborScore]
    emit_node: StrictBool
    emitted_edges: list[StrictStr]
    still_needed: StrictStr
    stop: StrictBool


@dataclass
class Node:
    id: str
    summary: str

@dataclass
class Edge:
    id: str
    source: str
    target: str
    summary: str


@dataclass
class Step:
    prompt_ids: list[int]
    completion_ids: list[int]
    logprobs: list[float]
    response: dict
    valid: bool = True
    error: Optional[str] = None


class InvalidTurnError(Exception):
    """Carry a malformed generation back to the crawl loop."""

    def __init__(self, generation: dict, error: Exception, reason: str):
        super().__init__(str(error))
        self.generation = generation
        self.reason = reason


class InvalidNeighborError(ValueError):
    """Raised when a turn scores a node that was not an available neighbor."""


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


def load_graph_by_id(graph_id: str) -> Graph:
    """Construct a crawler graph from its validated graph JSON file."""
    graph = load_graph_data_by_id(graph_id)
    nodes = [Node(id=node["id"], summary=node["summary"]) for node in graph["nodes"]]
    edges = [
        Edge(
            id=edge_id,
            source=edge["source"],
            target=edge["target"],
            summary=edge["summary"],
        )
        for edge_entry in graph["edges"]
        for edge_id, edge in edge_entry.items()
    ]
    return Graph(nodes=nodes, edges=edges)


class SemanticGraphCrawler:
    _visited_nodes: Set[str] = set()
    _emitted_nodes: Set[str] = set()
    _emitted_edges: Set[str] = set()
    _priority_queue: List[tuple[float, str]] = []
    _seen_nodes: Set[str] = set()
    _model = None

    def __init__(self, model, graph: Graph):
        self._model = model
        self.graph = graph

    def reset(self):
        self._visited_nodes = set()
        self._emitted_nodes = set()
        self._emitted_edges = set()
        self._seen_nodes = set()
        self._priority_queue = []

    def dequeue_next_node(self) -> Optional[tuple[float, Node]]:
        if not self._priority_queue:
            return None

        priority, next_node_id = heapq.heappop(self._priority_queue)
        score = -priority
        return score, self.graph.get_node(next_node_id)

    def enqueue_nodes(
        self,
        node_id_score_pairs: list[tuple[str, float]],
        parent_node_score: float,
        valid_node_ids: set[str],
    ):
        invalid_node_ids = {
            node_id
            for node_id, _ in node_id_score_pairs
            if node_id not in valid_node_ids
        }
        if invalid_node_ids:
            raise InvalidNeighborError(
                f"Turn scored unavailable neighbor IDs: {sorted(invalid_node_ids)}"
            )

        for node_id, score in node_id_score_pairs:
            if node_id in self._visited_nodes or node_id in self._seen_nodes:
                continue
            cum_score = score * parent_node_score
            priority = -cum_score
            heapq.heappush(self._priority_queue, (priority, node_id))
            self._seen_nodes.add(node_id)

    def format_neighbor(self, neighbor: Node, edge: Edge) -> Dict[str, str]:
        return {
            "id": neighbor.id,
            "edge_id": edge.id,
            "summary": neighbor.summary,
            "relation": edge.summary,
        }
    
    def crawl(
        self,
        query: str,
        start_node_id: str,
        generation_kwargs: Optional[dict] = None,
    ):
        self.reset()
        steps = []
        still_needed = query
        start_node = self.graph.get_node(start_node_id)
        current = start_node
        current_node_score = 1
        neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(start_node.id)]
        stop = False
        has_explored_all_nodes = False
        self._visited_nodes.add(start_node.id)

        while not (stop or has_explored_all_nodes):
            try:
                step = self.turn(
                    query,
                    still_needed,
                    current,
                    neighbors,
                    generation_kwargs=generation_kwargs,
                )
            except InvalidTurnError as error:
                generation = error.generation
                if LOG_DATA:
                    print(
                        f"Crawl error at node {current.id} ({error.reason}): {error}\n"
                        f"Model response: {generation['text']}"
                    )
                steps.append(
                    Step(
                        prompt_ids=generation["prompt_ids"],
                        completion_ids=generation["completion_ids"],
                        logprobs=generation["logprobs"],
                        response={
                            "reasoning": "Invalid model response.",
                            "scores": [],
                            "emit_node": False,
                            "emitted_edges": [],
                            "still_needed": still_needed,
                            "stop": True,
                        },
                        valid=False,
                        error=str(error),
                    )
                )
                self._visited_nodes.add(current.id)
                return {
                    "steps": steps,
                    "valid": False,
                    "invalid_reason": error.reason,
                    "error": str(error),
                    "emitted_nodes": self._emitted_nodes,
                    "emitted_edges": self._emitted_edges,
                    "visited_nodes": self._visited_nodes,
                    "still_needed": still_needed,
                }

            steps.append(step)
            response_data = step.response
            if LOG_DATA:
                print(f"Crawling: {current.id}: {current.summary},\n"
                      f"Still Needed: {response_data['still_needed']},\n"
                      f"Reasoning: {response_data['reasoning']},\n"
                      f"Scores: {response_data['scores']},\n"
                      f"Emit Node: {response_data['emit_node']},\n"
                      f"Emitted Edges: {response_data['emitted_edges']},\n"
                      f"Stop: {response_data['stop']}\n")
            scores = response_data['scores']
            still_needed = response_data['still_needed']
            emit_node = response_data['emit_node']
            emitted_edges = response_data['emitted_edges']
            stop = response_data['stop']

            if scores:
                try:
                    self.enqueue_nodes(
                        [
                            (score_entry["id"], score_entry["score"])
                            for score_entry in scores
                        ],
                        current_node_score,
                        {neighbor["id"] for neighbor in neighbors},
                    )
                except InvalidNeighborError as error:
                    if LOG_DATA:
                        print(
                            f"Crawl error at node {current.id} "
                            f"({HALLUCINATED_NODE_REASON}): {error}\n"
                            f"Model response: {json.dumps(response_data)}"
                        )
                    step.valid = False
                    step.error = str(error)
                    return {
                        "steps": steps,
                        "valid": False,
                        "invalid_reason": HALLUCINATED_NODE_REASON,
                        "error": str(error),
                        "emitted_nodes": self._emitted_nodes,
                        "emitted_edges": self._emitted_edges,
                        "visited_nodes": self._visited_nodes,
                        "still_needed": still_needed,
                    }

            if emit_node:
                self._emitted_nodes.add(current.id)
            if emitted_edges:
                self._emitted_edges.update(emitted_edges)

            next_node_data = self.dequeue_next_node()
            has_explored_all_nodes = next_node_data is None

            if not has_explored_all_nodes:
                current_node_score, current = next_node_data
                neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(current.id)]

        return {
            "steps": steps,
            "valid": True,
            "invalid_reason": None,
            "error": None,
            "emitted_nodes": self._emitted_nodes,
            "emitted_edges": self._emitted_edges,
            "visited_nodes": self._visited_nodes,
            "still_needed": still_needed,
        }

    def turn(
        self,
        query: str,
        still_needed: str,
        current_node: Node,
        neighbors: list[Dict[str, str]],
        generation_kwargs: Optional[dict] = None,
    ) -> Step:
        model_input = {
            "query": query,
            "still_needed": still_needed,
            "current": current_node.summary,
            "neighbors": neighbors,
        }
        generation = generate(
            self._model,
            prompt=json.dumps(model_input),
            system_prompt=SYSTEM_PROMPT,
            **(generation_kwargs or {}),
        )
        try:
            response_data = json.loads(generation["text"])
        except json.JSONDecodeError as error:
            raise InvalidTurnError(generation, error, INVALID_JSON_REASON) from error

        try:
            response_data = TurnResponse.model_validate(response_data).model_dump()
        except ValidationError as error:
            raise InvalidTurnError(generation, error, INVALID_SCHEMA_REASON) from error

        self._visited_nodes.add(current_node.id)

        return Step(
            prompt_ids=generation["prompt_ids"],
            completion_ids=generation["completion_ids"],
            logprobs=generation["logprobs"],
            response=response_data,
        )
