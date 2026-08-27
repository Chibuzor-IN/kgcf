from datasets import load_dataset
from trl import GRPOTrainer
from peft import PeftModel

from harness import SemanticGraphCrawler
from base import model

class SemanticGraphCrawlerEnvironment:
    def reset(self, **kwargs):
        pass

    def get_reward(self):
        pass

    def crawl_step():
        pass
