import json
import random

import torch

from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer
from trl.models import unwrap_model_for_generation

from base import model, tokenizer
from data import build_rl_dataset
from harness import SemanticGraphCrawler, load_graph_by_id


def reward_func(trajectories, target_nodes, target_edges, **kwargs) -> list[float]:
    print(f"Calculating rewards for trajectories... {kwargs}")
    return [random.random() for _ in trajectories]


def rollout_func(prompts: list[str], trainer: GRPOTrainer):
    prompt_ids = []
    completion_ids = []
    logprobs = []
    trajectories = []
    with unwrap_model_for_generation(
        trainer.model_wrapped,
        trainer.accelerator,
        gather_deepspeed3_params=trainer.args.ds3_gather_for_generation,
        generation_kwargs=trainer.generation_kwargs,
    ) as rollout_model:
        for prompt in prompts:
            task_data = json.loads(prompt)
            graph_id = task_data["graph_id"]
            graph = load_graph_by_id(graph_id)
            crawler = SemanticGraphCrawler(rollout_model, graph)
            generation_kwargs = {
                "max_new_tokens": 4096,
                "num_beams": 1,
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
            result = crawler.crawl(task_data['query'], task_data['start_node'], generation_kwargs=generation_kwargs)

            steps = result["steps"]
            prompt_ids.append(steps[0].prompt_ids)
            completion_ids.append([
                token
                for step in steps
                for token in step.completion_ids
            ])
            logprobs.append([
                logprob
                for step in steps
                for logprob in step.logprobs
            ])
            trajectories.append(result)

    return {
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "logprobs": logprobs,
        "trajectories": trajectories,
    }


def build_trainer() -> GRPOTrainer:
    dataset = build_rl_dataset()
    policy = PeftModel.from_pretrained(
        model,
        "outputs/sft/adapter",
        is_trainable=True,
    )
    args = GRPOConfig(
        output_dir="outputs/grpo-smoke-test",
        max_steps=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,
        steps_per_generation=1,
        num_iterations=1,
        learning_rate=1e-6,
        max_completion_length=4096,
        beta=0.0,
        bf16=torch.cuda.is_available(),
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    return GRPOTrainer(
        model=policy,
        reward_funcs=reward_func,
        args=args,
        train_dataset=dataset["train"],
        processing_class=tokenizer,
        rollout_func=rollout_func,
    )


if __name__ == "__main__":
    trainer = build_trainer()
    trainer.train()
