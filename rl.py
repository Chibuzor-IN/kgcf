import json

from datasets import load_dataset
from trl import GRPOTrainer
from peft import PeftModel

from harness import SemanticGraphCrawler, load_graph_by_id

def reward_func():
    pass

def rollout_func(prompt: list[str], trainer: GRPOTrainer):
    all_prompts = json.loads(prompt)
    for prompt_data in all_prompts:
        task_data = prompt_data["task"]
        graph_id = task_data["graph_id"]
        graph = load_graph_by_id(graph_id)
        crawler = SemanticGraphCrawler(trainer.model, graph)
        result = crawler.crawl(task_data['query'], task_data['start_node'])

if __name__ == "__main__":
    pass
