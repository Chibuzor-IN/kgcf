import heapq
import json
import math
import urllib.request

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from vllm import LLM, SamplingParams

from data import load_graph_data_by_id
from decisions import EMIT_EDGE_PREFIX, EMIT_NODE_KEY, RELEVANCE_PREFIX, build_request

LOG_DATA = False
KEV_URL = "http://127.0.0.1:8009"
STILL_NEEDED_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DECISION_TYPES = ("relevance", "emit_node", "emit_edge")
NOTHING_NEEDED = "NONE"
STILL_NEEDED_SYSTEM_PROMPT = (
    "You track what information is still required to answer a query while "
    "crawling a knowledge graph. You are given the query, what was still "
    "needed, and facts that were just gathered. Rewrite what is still needed "
    "so it only describes information the gathered facts do not provide, "
    "resolving references using the facts. If the facts fully answer what was "
    f"still needed, respond with exactly {NOTHING_NEEDED}. Respond only with "
    "the rewritten text."
)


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
    node_id: str
    still_needed: str
    relevance: dict[str, float]
    emit_node_probability: float
    emit_edge_probabilities: dict[str, float]
    emit_node: bool
    emitted_edges: list[str]
    next_still_needed: Optional[str] = None


class Graph:
    def __init__(self, nodes: list[Node], edges: list[Edge]):
        self.nodes = {node.id: node for node in nodes}
        self.edges = {edge.id: edge for edge in edges}

        self.outgoing = {node.id: [] for node in nodes}

        for edge in edges:
            self.outgoing[edge.source].append(edge)

    def get_node(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def get_edge(self, edge_id: str) -> Edge:
        return self.edges[edge_id]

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


class KevClient:
    def __init__(self, base_url: str, model: str = "kev-latest", timeout: float = 120):
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.model = model
        self.timeout = timeout

    def ask(self, state: dict, questions: dict) -> dict[str, float]:
        body = json.dumps({"state": state, "model": self.model, "questions": questions})
        request = urllib.request.Request(
            self.url,
            data=body.encode("utf-8"),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            answers = json.loads(response.read())["answers"]
        return {key: answer["noul"] for key, answer in answers.items()}


def decision_type(question_key: str) -> str:
    if question_key == EMIT_NODE_KEY:
        return "emit_node"
    if question_key.startswith(RELEVANCE_PREFIX):
        return "relevance"
    if question_key.startswith(EMIT_EDGE_PREFIX):
        return "emit_edge"
    raise ValueError(f"Unknown question key: {question_key}")


class DecisionModels:
    def __init__(self, clients: KevClient | dict[str, KevClient], max_workers: int = 64):
        if isinstance(clients, KevClient):
            clients = {name: clients for name in DECISION_TYPES}
        assert set(clients) == set(DECISION_TYPES), f"Clients must cover {DECISION_TYPES}"
        self.clients = clients
        self.max_workers = max_workers

    def _calls(self, request: dict) -> list[tuple[KevClient, dict]]:
        grouped = {}
        for key, question in request["questions"].items():
            client = self.clients[decision_type(key)]
            grouped.setdefault(id(client), (client, {}))[1][key] = question
        return list(grouped.values())

    def decide_batch(self, requests: list[dict]) -> list[dict[str, float]]:
        calls = [
            (index, client, request["state"], questions)
            for index, request in enumerate(requests)
            for client, questions in self._calls(request)
        ]
        answers = [{} for _ in requests]
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = executor.map(
                lambda call: call[1].ask(call[2], call[3]),
                calls,
            )
            for (index, _, _, _), result in zip(calls, results):
                answers[index].update(result)
        return answers


class StillNeededWriter:
    def __init__(self, llm, sampling_params: Optional[SamplingParams] = None):
        self.llm = llm
        self.sampling_params = sampling_params or SamplingParams(max_tokens=256, temperature=0)

    def write_batch(self, requests: list[dict]) -> list[str]:
        messages = [
            [
                {"role": "system", "content": STILL_NEEDED_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(request)},
            ]
            for request in requests
        ]
        outputs = self.llm.chat(messages, self.sampling_params)
        still_needed = []
        for output in outputs:
            text = output.outputs[0].text.strip()
            still_needed.append("" if text == NOTHING_NEEDED else text)
        return still_needed


class SemanticGraphCrawler:
    def __init__(
        self,
        graph: Graph,
        emit_node_threshold: float = 0.5,
        emit_edge_threshold: float = 0.5,
        emit_relevance_threshold: Optional[float] = None,
        traverse_threshold: Optional[float] = None,
    ):
        self.graph = graph
        self.emit_node_threshold = emit_node_threshold
        self.emit_edge_threshold = emit_edge_threshold
        self.emit_relevance_threshold = emit_relevance_threshold
        self.traverse_threshold = emit_relevance_threshold if traverse_threshold is None else traverse_threshold
        self.reset()

    def reset(self):
        self._visited_nodes: Set[str] = set()
        self._emitted_nodes: Set[str] = set()
        self._emitted_edges: Set[str] = set()
        self._seen_nodes: Set[str] = set()
        self._best_priority: Dict[str, float] = {}
        self._priority_queue: List[tuple[float, str, int]] = []
        self._steps: List[Step] = []
        self._query = None
        self._still_needed = None
        self._current_node = None
        self._current_node_score = 0
        self._current_level = 0
        self._neighbors = []
        self._final_targets: List[str] = []
        self._finalizing = False

    def dequeue_next_node(self) -> Optional[tuple[float, int, Node]]:
        while self._priority_queue:
            priority, next_node_id, level = heapq.heappop(self._priority_queue)
            if next_node_id in self._visited_nodes:
                continue
            if priority != self._best_priority.get(next_node_id, priority):
                continue
            return -priority, level, self.graph.get_node(next_node_id)
        return None

    def enqueue_nodes(
        self,
        node_id_score_pairs: list[tuple[str, float]],
        parent_log_score: float,
        parent_level: int,
    ):
        for node_id, score in node_id_score_pairs:
            if node_id in self._visited_nodes:
                continue
            if self.emit_relevance_threshold is not None and (
                score < self.traverse_threshold or not self.graph.outgoing[node_id]
            ):
                continue
            node_level = parent_level + 1
            full_parent_score = parent_log_score * (max(parent_level, 1))
            score = max(score, 1e-10)
            log_score = (math.log(score) + full_parent_score) / node_level
            priority = -log_score
            if node_id in self._seen_nodes and priority >= self._best_priority.get(node_id, float("inf")):
                continue
            self._best_priority[node_id] = priority
            heapq.heappush(
                self._priority_queue, (priority, node_id, node_level)
            )
            self._seen_nodes.add(node_id)

    def format_neighbor(self, neighbor: Node, edge: Edge) -> Dict[str, str]:
        return {
            "node_id": neighbor.id,
            "via_edge": edge.id,
            "summary": neighbor.summary,
            "relation": edge.summary,
        }

    def _visit(self, node: Node, score: float, level: int):
        self._current_node = node
        self._current_node_score = score
        self._current_level = level
        self._neighbors = [
            self.format_neighbor(neighbor, edge)
            for neighbor, edge in self.graph.neighbors(node.id)
        ]
        self._visited_nodes.add(node.id)

    def start(self, query: str, start_node_ids: str | list[str]):
        self.reset()
        self._query = query
        self._still_needed = query
        if isinstance(start_node_ids, str):
            start_node_ids = [start_node_ids]
        for node_id in start_node_ids[1:]:
            if node_id not in self._seen_nodes:
                heapq.heappush(self._priority_queue, (0.0, node_id, 0))
                self._seen_nodes.add(node_id)
        self._visit(self.graph.get_node(start_node_ids[0]), 0, 0)

    def advance(self) -> bool:
        next_node_data = self.dequeue_next_node()
        if next_node_data is None:
            return False
        score, level, node = next_node_data
        self._visit(node, score, level)
        return True

    def decision_request(self) -> dict:
        return build_request(
            self._query,
            self._still_needed,
            self._current_node.summary,
            self._neighbors,
            relevance_only=self.emit_relevance_threshold is not None,
        )

    def apply_decisions(self, answers: dict[str, float]) -> Step:
        relevance = {
            neighbor["node_id"]: answers[f"{RELEVANCE_PREFIX}{neighbor['node_id']}"]
            for neighbor in self._neighbors
        }
        if self.emit_relevance_threshold is None:
            emit_edge_probabilities = {
                neighbor["via_edge"]: answers[f"{EMIT_EDGE_PREFIX}{neighbor['via_edge']}"]
                for neighbor in self._neighbors
            }
            emit_node_probability = answers[EMIT_NODE_KEY]
            emit_node = emit_node_probability >= self.emit_node_threshold
            edge_threshold = self.emit_edge_threshold
        else:
            emit_edge_probabilities = {
                neighbor["via_edge"]: relevance[neighbor["node_id"]]
                for neighbor in self._neighbors
            }
            emit_node_probability = float("nan")
            emit_node = self._current_node.id in self._emitted_nodes
            edge_threshold = self.emit_relevance_threshold
        emitted_edges = [
            edge_id
            for edge_id, probability in emit_edge_probabilities.items()
            if probability >= edge_threshold
        ] if not self._finalizing else []

        if emit_node:
            self._emitted_nodes.add(self._current_node.id)
        self._emitted_edges.update(emitted_edges)
        if self.emit_relevance_threshold is not None:
            self._emitted_nodes.update(self.graph.get_edge(edge_id).target for edge_id in emitted_edges)

        if not self._finalizing:
            self.enqueue_nodes(
                list(relevance.items()),
                self._current_node_score,
                self._current_level,
            )

        step = Step(
            node_id=self._current_node.id,
            still_needed=self._still_needed,
            relevance=relevance,
            emit_node_probability=emit_node_probability,
            emit_edge_probabilities=emit_edge_probabilities,
            emit_node=emit_node,
            emitted_edges=emitted_edges,
        )
        self._steps.append(step)

        if LOG_DATA:
            print(f"Crawling: {self._current_node.id}: {self._current_node.summary},\n"
                  f"Still Needed: {self._still_needed},\n"
                  f"Relevance: {relevance},\n"
                  f"Emit Node: {emit_node} ({emit_node_probability:.3f}),\n"
                  f"Emitted Edges: {emitted_edges}\n")
        return step

    def edge_fact(self, edge: Edge) -> str:
        return (
            f"{self.graph.get_node(edge.source).summary} | {edge.summary} | "
            f"{self.graph.get_node(edge.target).summary}"
        )

    def still_needed_request(self, step: Step) -> Optional[dict]:
        if self._finalizing or not (step.emit_node or step.emitted_edges):
            return None
        facts = []
        if step.emit_node:
            facts.append(self.graph.get_node(step.node_id).summary)
        facts.extend(self.edge_fact(self.graph.get_edge(edge_id)) for edge_id in step.emitted_edges)
        return {
            "query": self._query,
            "still_needed": self._still_needed,
            "gathered_facts": facts,
        }

    def update_still_needed(self, step: Step, still_needed: str):
        step.next_still_needed = still_needed
        self._still_needed = still_needed
        if self.is_satisfied() and self.emit_relevance_threshold is None:
            self._final_targets = [
                target
                for target in dict.fromkeys(self.graph.get_edge(edge_id).target for edge_id in step.emitted_edges)
                if target not in self._visited_nodes
            ]
        if LOG_DATA:
            print(f"Updated Still Needed: {still_needed!r}\n")

    def is_satisfied(self) -> bool:
        return not self._still_needed.strip()

    def advance_final(self) -> bool:
        if not self._final_targets:
            return False
        self._finalizing = True
        self._visit(self.graph.get_node(self._final_targets.pop(0)), self._current_node_score, self._current_level + 1)
        return True

    def result(self) -> dict:
        return {
            "steps": self._steps,
            "emitted_nodes": self._emitted_nodes,
            "emitted_edges": self._emitted_edges,
            "visited_nodes": self._visited_nodes,
            "still_needed": self._still_needed,
        }


class BatchedCrawlerManager:
    def __init__(
        self,
        decision_models: DecisionModels,
        still_needed_writer: StillNeededWriter,
        emit_node_threshold: float = 0.5,
        emit_edge_threshold: float = 0.5,
        emit_relevance_threshold: Optional[float] = None,
        traverse_threshold: Optional[float] = None,
    ):
        self.decision_models = decision_models
        self.still_needed_writer = still_needed_writer
        self.emit_node_threshold = emit_node_threshold
        self.emit_edge_threshold = emit_edge_threshold
        self.emit_relevance_threshold = emit_relevance_threshold
        self.traverse_threshold = traverse_threshold

    def crawl_batch(self, tasks, max_turns=20) -> list[dict]:
        crawlers = []
        for graph, query, start_node_ids in tasks:
            crawler = SemanticGraphCrawler(
                graph,
                emit_node_threshold=self.emit_node_threshold,
                emit_edge_threshold=self.emit_edge_threshold,
                emit_relevance_threshold=self.emit_relevance_threshold,
                traverse_threshold=self.traverse_threshold,
            )
            crawler.start(query, start_node_ids)
            crawlers.append(crawler)

        results = [None] * len(tasks)
        active = list(range(len(tasks)))

        while active:
            answers = self.decision_models.decide_batch(
                [crawlers[index].decision_request() for index in active]
            )
            steps = {
                index: crawlers[index].apply_decisions(answer)
                for index, answer in zip(active, answers)
            }

            pending = {
                index: request
                for index in active
                if (request := crawlers[index].still_needed_request(steps[index])) is not None
            }
            if pending:
                still_needed = self.still_needed_writer.write_batch(list(pending.values()))
                for index, text in zip(pending, still_needed):
                    crawlers[index].update_still_needed(steps[index], text)

            next_active = []
            for index in active:
                crawler = crawlers[index]
                if crawler.is_satisfied():
                    if crawler.advance_final():
                        next_active.append(index)
                        continue
                    results[index] = crawler.result()
                    continue
                if len(crawler._steps) >= max_turns or not crawler.advance():
                    results[index] = crawler.result()
                    continue
                next_active.append(index)
            active = next_active

        return results


def build_manager(
    kev_url: str = KEV_URL,
    decision_urls: Optional[dict[str, str]] = None,
    still_needed_model_id: str = STILL_NEEDED_MODEL_ID,
    gpu_memory_utilization: float = 0.5,
    max_model_len: int = 8192,
    emit_node_threshold: float = 0.5,
    emit_edge_threshold: float = 0.5,
    emit_relevance_threshold: Optional[float] = None,
    traverse_threshold: Optional[float] = None,
) -> BatchedCrawlerManager:
    clients = {}
    shared_clients = {}
    for name in DECISION_TYPES:
        url = (decision_urls or {}).get(name) or kev_url
        clients[name] = shared_clients.setdefault(url, KevClient(url))
    llm = LLM(
        still_needed_model_id,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )
    return BatchedCrawlerManager(
        DecisionModels(clients),
        StillNeededWriter(llm),
        emit_node_threshold=emit_node_threshold,
        emit_edge_threshold=emit_edge_threshold,
        emit_relevance_threshold=emit_relevance_threshold,
        traverse_threshold=traverse_threshold,
    )
