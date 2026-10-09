import heapq
import json
import math

from dataclasses import dataclass, field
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

from vllm import LLM, SamplingParams

from base import generate
from data import SYSTEM_PROMPT, load_graph_data_by_id

INVALID_JSON_REASON = "invalid_json"
INVALID_SCHEMA_REASON = "invalid_response_schema"
LOG_DATA = True


class NeighborScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: StrictStr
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
    hallucinated_node_ids: list[str] = field(default_factory=list)


class InvalidTurnError(Exception):
    """Carry a malformed generation back to the crawl loop."""

    def __init__(self, generation: dict, error: Exception, reason: str):
        super().__init__(str(error))
        self.generation = generation
        self.reason = reason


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
    _priority_queue: List[tuple[float, str, int]] = []
    _seen_nodes: Set[str] = set()
    _hallucinated_node_ids: List[str] = []
    _model = None

    def __init__(self, model, graph: Graph):
        self._model = model
        self.graph = graph

    def reset(self):
        self._visited_nodes = set()
        self._emitted_nodes = set()
        self._emitted_edges = set()
        self._seen_nodes = set()
        self._hallucinated_node_ids = []
        self._priority_queue = []
        self._dirty = False
        self._steps = []
        self._query = None
        self._still_needed = None
        self._max_turns = None

    def dequeue_next_node(self) -> Optional[tuple[float, int, Node]]:
        if not self._priority_queue:
            return None

        priority, next_node_id, level = heapq.heappop(self._priority_queue)
        score = -priority
        return score, level, self.graph.get_node(next_node_id)

    def enqueue_nodes(
        self,
        node_id_score_pairs: list[tuple[str, float]],
        parent_log_score: float,
        parent_level: int,
        valid_node_ids: set[str],
    ) -> list[str]:
        invalid_node_ids = [
            node_id
            for node_id, _ in node_id_score_pairs
            if node_id not in valid_node_ids
        ]
        for node_id, score in node_id_score_pairs:
            if node_id not in valid_node_ids:
                continue
            if node_id in self._visited_nodes or node_id in self._seen_nodes:
                continue
            node_level = parent_level + 1
            full_parent_score = parent_log_score * (max(parent_level, 1))
            score = max(score, 1e-10)  # Avoid log(0) by ensuring score is positive
            log_score = (math.log(score) + full_parent_score) / node_level
            priority = -log_score
            heapq.heappush(
                self._priority_queue, (priority, node_id, parent_level + 1)
            )
            self._seen_nodes.add(node_id)

        return invalid_node_ids

    def format_neighbor(self, neighbor: Node, edge: Edge) -> Dict[str, str]:
        return {
            "node_id": neighbor.id,
            "via_edge": edge.id,
            "summary": neighbor.summary,
            "relation": edge.summary,
        }

    def prepare_request(self, *, query=None, start_node_id=None, max_turns=20, still_needed=None):
        current_node = None
        has_explored_all_nodes = False
        current_node_score = 0
        current_level = 0

        if not self._dirty:
            assert query is not None, "Query must be provided"
            assert start_node_id is not None, "Start node ID must be provided"
            assert still_needed is None, "still_needed must be None for initial request"
            self._query = query
            self._still_needed = query
            self._max_turns = max_turns
            self._dirty = True
            self._start_node_id = start_node_id
            current_node = self.graph.get_node(start_node_id)
        else:
            assert still_needed is not None, "still_needed must be provided for subsequent requests"
            self._still_needed = still_needed
            next_node_data = self.dequeue_next_node()
            has_explored_all_nodes = next_node_data is None

            if not has_explored_all_nodes:
                current_node_score, current_level, current_node = next_node_data
        
        neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(current_node.id)] if current_node else []
        
        query_data = {
            "query": self._query,
            "still_needed": self._still_needed,
            "current": current_node.summary if current_node else None,
            "neighbors": neighbors,
        }

        if current_node:
            self._visited_nodes.add(current_node.id)

        return {
            "current_node_score": current_node_score,
            "current_level": current_level,
            "query_data": query_data,
            "has_explored_all_nodes": has_explored_all_nodes,
            "current_node": current_node,
        }

    def postprocess_request(self, step, current_node_score, current_level, current_node):
        self._steps.append(step)
        response_data = step.response
        if LOG_DATA:
            print(f"Crawling: {current_node.id}: {current_node.summary},\n"
                    f"Still Needed: {response_data['still_needed']},\n"
                    f"Reasoning: {response_data['reasoning']},\n"
                    f"Scores: {response_data['scores']},\n"
                    f"Emit Node: {response_data['emit_node']},\n"
                    f"Emitted Edges: {response_data['emitted_edges']},\n"
                    f"Stop: {response_data['stop']}\n")
        scores = response_data['scores']
        self._still_needed = response_data['still_needed']
        emit_node = response_data['emit_node']
        emitted_edges = response_data['emitted_edges']
        stop = response_data['stop']
        hallucinated = []

        if emit_node:
            self._emitted_nodes.add(current_node.id)
        if emitted_edges:
            self._emitted_edges.update(emitted_edges)

        neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(current_node.id)]

        if scores:
            hallucinated = self.enqueue_nodes(
                [
                    (score_entry["node_id"], score_entry["score"])
                    for score_entry in scores
                ],
                current_node_score,
                current_level,
                {neighbor["node_id"] for neighbor in neighbors},
            )

            if hallucinated:
                if LOG_DATA:
                    print(
                        f"Skipped unavailable neighbor IDs at node {current_node.id}: "
                        f"{hallucinated}"
                    )
                self._hallucinated_node_ids.extend(hallucinated)
        
        return {
            "astep": step,
            "stop": stop,
            "new_hallucinated_node_ids": hallucinated
        }

    def crawl(
        self,
        query: str,
        start_node_id: str,
        generation_kwargs: Optional[dict] = None,
        max_turns: int = 20,
    ):
        self.reset()
        steps = []
        still_needed = query
        start_node = self.graph.get_node(start_node_id)
        current = start_node
        current_node_score = 0
        current_level = 0
        neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(start_node.id)]
        stop = False
        has_explored_all_nodes = False
        self._visited_nodes.add(start_node.id)

        while not (stop or has_explored_all_nodes) and len(steps) < max_turns:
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
                return self._result(
                    steps,
                    valid=False,
                    invalid_reason=error.reason,
                    error=str(error),
                    still_needed=still_needed,
                )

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

            if emit_node:
                self._emitted_nodes.add(current.id)
            if emitted_edges:
                self._emitted_edges.update(emitted_edges)

            if scores:
                hallucinated = self.enqueue_nodes(
                    [
                        (score_entry["node_id"], score_entry["score"])
                        for score_entry in scores
                    ],
                    current_node_score,
                    current_level,
                    {neighbor["node_id"] for neighbor in neighbors},
                )

                if hallucinated:
                    if LOG_DATA:
                        print(
                            f"Skipped unavailable neighbor IDs at node {current.id}: "
                            f"{hallucinated}"
                        )
                    step.hallucinated_node_ids = hallucinated
                    self._hallucinated_node_ids.extend(hallucinated)

            next_node_data = self.dequeue_next_node()
            has_explored_all_nodes = next_node_data is None

            if not has_explored_all_nodes:
                current_node_score, current_level, current = next_node_data
                neighbors = [self.format_neighbor(neighbor, edge) for neighbor, edge in self.graph.neighbors(current.id)]

        return self._result(steps, valid=True, still_needed=still_needed)

    def _result(
        self,
        steps: list[Step],
        *,
        valid: bool,
        still_needed: str,
        invalid_reason: Optional[str] = None,
        error: Optional[str] = None,
    ) -> dict:
        return {
            "steps": steps,
            "valid": valid,
            "invalid_reason": invalid_reason,
            "error": error,
            "emitted_nodes": self._emitted_nodes,
            "emitted_edges": self._emitted_edges,
            "visited_nodes": self._visited_nodes,
            "hallucinated_node_ids": list(self._hallucinated_node_ids),
            "hallucinated_node_count": len(self._hallucinated_node_ids),
            "still_needed": still_needed,
        }

    def postprocess_turn(
        self,
        generation
    ) -> Step:
        try:
            response_data = json.loads(generation["text"])
        except json.JSONDecodeError as error:
            raise InvalidTurnError(generation, error, INVALID_JSON_REASON) from error

        try:
            response_data = TurnResponse.model_validate(response_data).model_dump()
        except ValidationError as error:
            raise InvalidTurnError(generation, error, INVALID_SCHEMA_REASON) from error

        return Step(
            prompt_ids=generation["prompt_ids"],
            completion_ids=generation["completion_ids"],
            logprobs=generation["logprobs"],
            response=response_data,
        )

    def prepare_turn_data(self, query, still_needed, current_node, neighbors):
        return {
            "query": query,
            "still_needed": still_needed,
            "current": current_node.summary,
            "neighbors": neighbors,
        }

    def turn(
        self,
        query: str,
        still_needed: str,
        current_node: Node,
        neighbors: list[Dict[str, str]],
        generation_kwargs: Optional[dict] = None,
    ) -> Step:
        model_input = self.prepare_turn_data(query, still_needed, current_node, neighbors)
        generation = generate(
            self._model,
            prompt=json.dumps(model_input),
            system_prompt=SYSTEM_PROMPT,
            **(generation_kwargs or {}),
        )
        step = self.postprocess_turn(generation)
        self._visited_nodes.add(current_node.id)
        return step

class BatchedCrawlerManager:
    def __init__(self, model):
        self.llm = LLM(model=model)

    def generate_batch(self, requests, sampling_params=None) -> list[dict]:
        messages = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(request["query_data"])},
            ]
            for request in requests
        ]
        sampling_params = sampling_params or SamplingParams(max_tokens=2048, temperature=0, logprobs=0)
        outputs = self.llm.chat(messages, sampling_params)
        generations = []
        for output in outputs:
            completion = output.outputs[0]
            generations.append({
                "text": completion.text,
                "prompt_ids": list(output.prompt_token_ids),
                "completion_ids": list(completion.token_ids),
                "logprobs": [lp[tid].logprob for lp, tid in zip(completion.logprobs, completion.token_ids)],
            })
        return generations

    def crawl_batch(self, tasks, sampling_params=None, max_turns=20) -> list[dict]:
        crawlers = []
        requests = {}
        for index, (graph, query, start_node_id) in enumerate(tasks):
            crawler = SemanticGraphCrawler(None, graph)
            crawler.reset()
            crawlers.append(crawler)
            requests[index] = crawler.prepare_request(
                query=query, start_node_id=start_node_id, max_turns=max_turns
            )

        results = [None] * len(tasks)

        while requests:
            active = list(requests.keys())
            generations = self.generate_batch(
                [requests[index] for index in active], sampling_params
            )

            for index, generation in zip(active, generations):
                crawler = crawlers[index]
                request = requests.pop(index)
                current_node = request["current_node"]

                try:
                    step = crawler.postprocess_turn(generation)
                except InvalidTurnError as error:
                    if LOG_DATA:
                        print(
                            f"Crawl error at node {current_node.id} ({error.reason}): {error}\n"
                            f"Model response: {generation['text']}"
                        )
                    crawler._steps.append(
                        Step(
                            prompt_ids=generation["prompt_ids"],
                            completion_ids=generation["completion_ids"],
                            logprobs=generation["logprobs"],
                            response={
                                "reasoning": "Invalid model response.",
                                "scores": [],
                                "emit_node": False,
                                "emitted_edges": [],
                                "still_needed": crawler._still_needed,
                                "stop": True,
                            },
                            valid=False,
                            error=str(error),
                        )
                    )
                    results[index] = crawler._result(
                        crawler._steps,
                        valid=False,
                        invalid_reason=error.reason,
                        error=str(error),
                        still_needed=crawler._still_needed,
                    )
                    continue

                output = crawler.postprocess_request(
                    step,
                    request["current_node_score"],
                    request["current_level"],
                    current_node,
                )
                step.hallucinated_node_ids = output["new_hallucinated_node_ids"]

                if output["stop"] or len(crawler._steps) >= max_turns:
                    results[index] = crawler._result(
                        crawler._steps, valid=True, still_needed=crawler._still_needed
                    )
                    continue

                next_request = crawler.prepare_request(still_needed=crawler._still_needed)
                if next_request["has_explored_all_nodes"]:
                    results[index] = crawler._result(
                        crawler._steps, valid=True, still_needed=crawler._still_needed
                    )
                    continue

                requests[index] = next_request

        return results

