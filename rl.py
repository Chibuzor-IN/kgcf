import json

from datasets import load_dataset
from trl import GRPOTrainer
from peft import PeftModel

from harness import SemanticGraphCrawler, load_graph_by_id

def reward_func():
    pass

def rollout_func(prompts: list[str], trainer: GRPOTrainer):
    for prompt in prompts:
        task_data = json.loads(prompt)
        graph_id = task_data["graph_id"]
        graph = load_graph_by_id(graph_id)
        crawler = SemanticGraphCrawler(trainer.model, graph)
        result = crawler.crawl(task_data['query'], task_data['start_node'])

if __name__ == "__main__":
    pass
