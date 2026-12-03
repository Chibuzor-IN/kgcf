import argparse
import glob
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from data import load_graph_data_by_id
from decisions import RELEVANCE_PREFIX, build_request
from harness import BatchedCrawlerManager, DecisionModels, KevClient, load_graph_by_id

ROOT = Path(__file__).resolve().parent
TRAIN_REPOS = {
    "Chibuzor-IN-sherpa-a8ec5db",
    "healthchecks-healthchecks-ac59dec",
    "mealie-recipes-mealie-083a040",
    "tobymao-sqlglot-089891f",
}
VAL_REPOS = {"paramiko-paramiko-0e9ccb9"}
MAX_QUERIES = 6

REWRITE_PROMPT = """\
You write search queries for a crawler that finds the code in a repository's knowledge graph
(functions, classes and groups of them, each with a short summary) that relates to an issue report.
Each query is crawled separately and the code found by all of them is returned together.

Write between 1 and 6 queries. Write only the numbered queries, one per line, as plain text:
1. ...
2. ..."""


def load_rl_tasks(split):
    repos = TRAIN_REPOS if split == "train" else VAL_REPOS
    issues = set()
    for path in glob.glob(str(ROOT / "data/query_scenarios/*.json")):
        for record in json.loads(Path(path).read_text()):
            if record.get("issue") and not record.get("skip"):
                issues.add(record["issue"].strip())
    tasks = []
    for name in ("train", "validation"):
        for task in json.loads((ROOT / f"data/tasks/sherpa/{name}.json").read_text()):
            if task["graph_id"].split("/")[0] in repos and task["query"].strip() in issues:
                tasks.append({"id": task["id"], "graph_id": task["graph_id"], "issue": task["query"], "gold": task["emitted_nodes"]})
    return tasks


def rewrite_messages(issue):
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Issue:\n{issue}"},
    ]


def parse_queries(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"') for line in text.splitlines()]
    lines = [line for line in lines if line]
    return lines if 1 <= len(lines) <= MAX_QUERIES else None


class FixedStillNeededWriter:
    def write_batch(self, requests):
        return [request["still_needed"] for request in requests]


@lru_cache(maxsize=None)
def graph_for(graph_id):
    return load_graph_by_id(graph_id)


@lru_cache(maxsize=None)
def code_nodes(graph_id):
    return frozenset(n["id"] for n in load_graph_data_by_id(graph_id)["nodes"] if n["level"] == 0)


def f_beta(p, r, beta):
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0


class CrawlReward:
    def __init__(self, tasks, kev_url="http://127.0.0.1:8009", emit=0.5, traverse=0.1, max_turns=20, beta=2.0):
        self.tasks = {t["id"]: t for t in tasks}
        self.max_turns = max_turns
        self.beta = beta
        self.__name__ = f"f{beta:g}"
        self.manager = BatchedCrawlerManager(
            DecisionModels(KevClient(kev_url, timeout=600)),
            FixedStillNeededWriter(),
            emit_relevance_threshold=emit,
            traverse_threshold=traverse,
        )

    def crawl(self, items):
        crawls, owners = [], []
        for i, (task, queries) in enumerate(items):
            for query in queries or []:
                crawls.append((graph_for(task["graph_id"]), query, ["root"]))
                owners.append(i)
        results = self.manager.crawl_batch(crawls, max_turns=self.max_turns) if crawls else []
        per_item = [[] for _ in items]
        for owner, result in zip(owners, results):
            per_item[owner].append(result)
        return per_item

    def score(self, items):
        emitted = [set().union(*(r["emitted_nodes"] for r in results)) for results in self.crawl(items)]
        out = []
        for (task, queries), nodes in zip(items, emitted):
            code = nodes & code_nodes(task["graph_id"])
            gold = set(task["gold"])
            hit = len(code & gold)
            p = hit / len(code) if code else 0.0
            r = hit / len(gold) if gold else 0.0
            out.append({"reward": f_beta(p, r, self.beta) if queries else 0.0, "p": p, "r": r, "emitted": len(code), "valid": float(queries is not None), "queries": float(len(queries or []))})
        return out

    def __call__(self, completions, task_id, log_metric=None, **kwargs):
        items = [(self.tasks[t], parse_queries(c[0]["content"])) for c, t in zip(completions, task_id)]
        scores = self.score(items)
        if log_metric:
            for key in ("p", "r", "emitted", "valid", "queries"):
                log_metric(key, sum(s[key] for s in scores) / len(scores))
        return [s["reward"] for s in scores]


@lru_cache(maxsize=None)
def contains_parents(graph_id):
    parents = {}
    for entry in load_graph_data_by_id(graph_id)["edges"]:
        for edge in entry.values():
            if edge["relation"] == "contains":
                parents.setdefault(edge["target"], edge["source"])
    return parents


def gold_chain(graph_id, node_id):
    parents = contains_parents(graph_id)
    chain = [node_id]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    return chain[::-1]


def neighbor_request(graph, query, node_id):
    neighbors = [
        {"node_id": n.id, "via_edge": e.id, "summary": n.summary, "relation": e.summary}
        for n, e in graph.neighbors(node_id)
    ]
    return build_request(query, query, graph.get_node(node_id).summary, neighbors, relevance_only=True)


class PathReward:
    def __init__(self, tasks, kev_url="http://127.0.0.1:8009", emit=0.5, traverse=0.1, beta=2.0, noise_weight=0.0):
        self.tasks = {t["id"]: t for t in tasks}
        self.emit = emit
        self.traverse = traverse
        self.beta = beta
        self.noise_weight = noise_weight
        self.__name__ = "path"
        self.decisions = DecisionModels(KevClient(kev_url, timeout=600))

    def score(self, items):
        keys = {}
        for task, queries in items:
            for query in queries or []:
                for gold in task["gold"]:
                    for node_id in gold_chain(task["graph_id"], gold)[:-1]:
                        keys.setdefault((task["graph_id"], query, node_id), len(keys))
        requests = [neighbor_request(graph_for(g), q, n) for g, q, n in keys]
        answers = self.decisions.decide_batch(requests) if requests else []
        relevance = {
            key: {k[len(RELEVANCE_PREFIX):]: v for k, v in answers[i].items() if k.startswith(RELEVANCE_PREFIX)}
            for key, i in keys.items()
        }
        return [self._score_one(task, queries, relevance) for task, queries in items]

    def _score_one(self, task, queries, relevance):
        if not queries:
            return {"reward": 0.0, "pull": 0.0, "pulls": [], "soft_p": 0.0, "soft_fp": 0.0, "noise": 0.0, "valid": 0.0}
        graph_id = task["graph_id"]
        chains = [gold_chain(graph_id, g) for g in task["gold"]]
        on_chain = {n for c in chains for n in c}
        last_parents = {c[-2] for c in chains if len(c) > 1}
        code = code_nodes(graph_id)
        pull = []
        for chain in chains:
            best = 0.0
            for query in queries:
                logs = [math.log(max(relevance[(graph_id, query, a)].get(b, 0.0), 1e-6)) for a, b in zip(chain, chain[1:])]
                best = max(best, math.exp(sum(logs) / len(logs)) if logs else 0.0)
            pull.append(best)
        fp, noise = {}, []
        for parent in {n for c in chains for n in c[:-1]}:
            for query in queries:
                siblings = {k: v for k, v in relevance[(graph_id, query, parent)].items() if k not in on_chain}
                if not siblings:
                    continue
                if parent in last_parents:
                    for k, v in siblings.items():
                        if k in code:
                            fp[k] = max(fp.get(k, 0.0), min(max((v - self.emit) / (1 - self.emit), 0.0), 1.0))
                noise.append(sum(min(max((v - self.traverse) / (1 - self.traverse), 0.0), 1.0) for v in siblings.values()) / len(siblings))
        recall = sum(pull) / len(pull)
        tp = sum(pull)
        soft_fp = sum(fp.values())
        precision = tp / (tp + soft_fp) if tp + soft_fp else 0.0
        mean_noise = sum(noise) / len(noise) if noise else 0.0
        reward = f_beta(precision, recall, self.beta) - self.noise_weight * mean_noise
        return {"reward": reward, "pull": recall, "pulls": pull, "soft_p": precision, "soft_fp": soft_fp, "noise": mean_noise, "valid": 1.0}

    def __call__(self, completions, task_id, log_metric=None, **kwargs):
        items = [(self.tasks[t], parse_queries(c[0]["content"])) for c, t in zip(completions, task_id)]
        scores = self.score(items)
        if log_metric:
            for key in ("pull", "soft_p", "soft_fp", "noise", "valid"):
                log_metric(key, sum(s[key] for s in scores) / len(scores))
        return [s["reward"] for s in scores]


@lru_cache(maxsize=None)
def edge_targets(graph_id):
    return {k: e["target"] for entry in load_graph_data_by_id(graph_id)["edges"] for k, e in entry.items()}


class HybridReward:
    def __init__(self, tasks, kev_url="http://127.0.0.1:8009", emit=0.5, traverse=0.1, max_turns=20, beta=2.0, turn_weight=0.0):
        self.tasks = {t["id"]: t for t in tasks}
        self.traverse = traverse
        self.max_turns = max_turns
        self.beta = beta
        self.turn_weight = turn_weight
        self.__name__ = "hybrid"
        self.crawler = CrawlReward(tasks, kev_url=kev_url, emit=emit, traverse=traverse, max_turns=max_turns, beta=beta)
        self.path = PathReward(tasks, kev_url=kev_url, emit=emit, traverse=traverse, beta=beta)

    def score(self, items):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(2) as pool:
            crawl_future = pool.submit(self.crawler.crawl, items)
            path_future = pool.submit(self.path.score, items)
            crawls, paths = crawl_future.result(), path_future.result()
        return [self._score_one(task, queries, results, path) for (task, queries), results, path in zip(items, crawls, paths)]

    def _score_one(self, task, queries, results, path):
        if not queries:
            return {"reward": 0.0, "recall": 0.0, "soft_p": 0.0, "soft_fp": 0.0, "wrong_turns": 0.0, "crawl_f2": 0.0, "valid": 0.0, "queries": 0.0}
        graph_id = task["graph_id"]
        code = code_nodes(graph_id)
        targets = edge_targets(graph_id)
        gold = task["gold"]
        on_chain = {n for g in gold for n in gold_chain(graph_id, g)}
        emitted = set().union(*(r["emitted_nodes"] for r in results)) & code
        recall_per_gold = [1.0 if g in emitted else p for g, p in zip(gold, path["pulls"])]
        fp_score = {}
        turns = 0.0
        for result in results:
            seen = {}
            for step in result["steps"]:
                for node_id, score in step.relevance.items():
                    seen[node_id] = max(seen.get(node_id, 0.0), score)
                for edge_id in step.emitted_edges:
                    target = targets[edge_id]
                    if target in code and target not in gold:
                        fp_score[target] = max(fp_score.get(target, 0.0), step.emit_edge_probabilities[edge_id])
            for step in result["steps"]:
                if step.node_id not in on_chain:
                    turns += min(max((seen.get(step.node_id, 0.0) - self.traverse) / (1 - self.traverse), 0.0), 1.0)
        tp = sum(recall_per_gold)
        soft_fp = sum(fp_score.values())
        recall = tp / len(gold)
        precision = tp / (tp + soft_fp) if tp + soft_fp else 0.0
        wrong_turns = turns / (len(queries) * self.max_turns)
        hit = len(emitted & set(gold))
        crawl_p = hit / len(emitted) if emitted else 0.0
        crawl_f2 = f_beta(crawl_p, hit / len(gold), self.beta)
        reward = f_beta(precision, recall, self.beta) - self.turn_weight * wrong_turns
        return {"reward": reward, "recall": recall, "soft_p": precision, "soft_fp": soft_fp, "wrong_turns": wrong_turns, "crawl_f2": crawl_f2, "valid": 1.0, "queries": float(len(queries))}

    def __call__(self, completions, task_id, log_metric=None, **kwargs):
        items = [(self.tasks[t], parse_queries(c[0]["content"])) for c, t in zip(completions, task_id)]
        scores = self.score(items)
        if log_metric:
            for key in ("recall", "soft_p", "soft_fp", "wrong_turns", "crawl_f2", "valid", "queries"):
                log_metric(key, sum(s[key] for s in scores) / len(scores))
        return [s["reward"] for s in scores]


def to_dataset(tasks):
    from datasets import Dataset

    return Dataset.from_list([{"prompt": rewrite_messages(t["issue"]), "task_id": t["id"]} for t in tasks])


class SplitReward:
    def __init__(self, train_reward, eval_reward):
        self.train_reward = train_reward
        self.eval_reward = eval_reward
        self.evaluating = False
        self.__name__ = "reward"

    def __call__(self, *args, **kwargs):
        return (self.eval_reward if self.evaluating else self.train_reward)(*args, **kwargs)


def train(args):
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    class Trainer(GRPOTrainer):
        def evaluate(self, *a, **kw):
            reward.evaluating = True
            try:
                return super().evaluate(*a, **kw)
            finally:
                reward.evaluating = False

    train_tasks, val_tasks = load_rl_tasks("train"), load_rl_tasks("validation")
    tasks = train_tasks + val_tasks
    reward = SplitReward(
        HybridReward(tasks, kev_url=args.kev_url, beta=args.beta),
        CrawlReward(tasks, kev_url=args.kev_url, beta=args.beta),
    )
    config = GRPOConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.issues_per_step * args.num_generations // args.micro_batch,
        per_device_eval_batch_size=len(val_tasks) * args.num_generations_eval,
        generation_batch_size=args.issues_per_step * args.num_generations,
        num_generations=args.num_generations,
        num_generations_eval=args.num_generations_eval,
        max_completion_length=768,
        temperature=1.0,
        learning_rate=args.lr,
        beta=args.kl,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        eval_on_start=True,
        save_strategy="steps",
        save_steps=args.eval_steps,
        metric_for_best_model="eval_reward",
        greater_is_better=True,
        load_best_model_at_end=True,
        save_total_limit=2,
        log_completions=True,
        report_to=[],
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=3072,
        chat_template_kwargs={"enable_thinking": False},
        seed=0,
    )
    trainer = Trainer(
        model=args.model,
        reward_funcs=reward,
        args=config,
        train_dataset=to_dataset(train_tasks),
        eval_dataset=to_dataset(val_tasks),
        peft_config=LoraConfig(r=args.lora, lora_alpha=2 * args.lora, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(Path(args.out) / "best"))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", default="Qwen/Qwen3-1.7B")
    t.add_argument("--out", default=str(ROOT / "outputs/rl/rewriter-1.7b-hybrid"))
    t.add_argument("--kev-url", default="http://127.0.0.1:8009")
    t.add_argument("--beta", type=float, default=2.0)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--issues-per-step", type=int, default=8)
    t.add_argument("--num-generations", type=int, default=8)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--num-generations-eval", type=int, default=2)
    t.add_argument("--eval-steps", type=int, default=6)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--kl", type=float, default=0.02)
    t.add_argument("--lora", type=int, default=16)
    t.add_argument("--vllm-mem", type=float, default=0.25)
    args = parser.parse_args()
    if args.command == "train":
        train(args)


if __name__ == "__main__":
    main()
