import json
from pathlib import Path

import torch

from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer
from trl.models import unwrap_model_for_generation

from base import model, tokenizer
from data import build_rl_dataset
from harness import (
    NO_VALID_NEIGHBORS_REASON,
    INVALID_JSON_REASON,
    INVALID_SCHEMA_REASON,
    SemanticGraphCrawler,
    load_graph_by_id,
)


RECALL_WEIGHT = 0.60
PRECISION_WEIGHT = 0.25
PATH_COVERAGE_WEIGHT = 0.15
# Each hallucinated (unavailable) neighbor ID scored in a trajectory scales the
# reward down by this fraction, applied to valid and invalid trajectories alike.
HALLUCINATION_PENALTY = 0.10
MAX_PENALISED_HALLUCINATIONS = 5
# Invalid trajectories (bad JSON/schema, or a turn with no valid neighbors)
# keep credit for the progress made before failing, but are scaled down and
# clipped so they can never outscore a clean trajectory with the same progress.
INVALID_TRAJECTORY_SCALE = 0.5
INVALID_TRAJECTORY_REWARD_CAP = 0.5
METRICS_LOG_PATH = Path(__file__).resolve().parent / "outputs" / "grpo" / "metrics.json"
ENABLE_PERF_METRICS = False


def log_metric(metrics: dict) -> None:
    """Append one reward-batch metric record to the JSON metrics log."""
    METRICS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if METRICS_LOG_PATH.exists():
        logs = json.loads(METRICS_LOG_PATH.read_text(encoding="utf-8"))
    else:
        logs = []

    logs.append(metrics)
    temporary_path = METRICS_LOG_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(logs, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(METRICS_LOG_PATH)


def reward_func(
    trajectories,
    target_nodes,
    target_edges,
    optimal_path,
    **_,
) -> list[float]:
    trajectory_count = len(trajectories)
    invalid_json_count = sum(
        trajectory.get("invalid_reason") == INVALID_JSON_REASON
        for trajectory in trajectories
    )
    invalid_schema_count = sum(
        trajectory.get("invalid_reason") == INVALID_SCHEMA_REASON
        for trajectory in trajectories
    )
    no_valid_neighbors_count = sum(
        trajectory.get("invalid_reason") == NO_VALID_NEIGHBORS_REASON
        for trajectory in trajectories
    )
    hallucinated_node_count = sum(
        trajectory.get("hallucinated_node_count", 0) for trajectory in trajectories
    )
    trajectories_with_hallucinations = sum(
        trajectory.get("hallucinated_node_count", 0) > 0 for trajectory in trajectories
    )
    invalid_count = sum(not trajectory.get("valid", True) for trajectory in trajectories)

    if trajectory_count:
        log_metric({
            "trajectories/count": trajectory_count,
            "trajectories/invalid_count": invalid_count,
            "trajectories/invalid_rate": invalid_count / trajectory_count,
            "trajectories/invalid_json_count": invalid_json_count,
            "trajectories/invalid_json_rate": invalid_json_count / trajectory_count,
            "trajectories/invalid_schema_count": invalid_schema_count,
            "trajectories/invalid_schema_rate": invalid_schema_count / trajectory_count,
            "trajectories/no_valid_neighbors_count": no_valid_neighbors_count,
            "trajectories/no_valid_neighbors_rate": (
                no_valid_neighbors_count / trajectory_count
            ),
            "trajectories/hallucinated_node_count": hallucinated_node_count,
            "trajectories/hallucinated_nodes_per_trajectory": (
                hallucinated_node_count / trajectory_count
            ),
            "trajectories/with_hallucination_rate": (
                trajectories_with_hallucinations / trajectory_count
            ),
        })

    rewards = []
    for trajectory, nodes, edges, path in zip(
        trajectories,
        target_nodes,
        target_edges,
        optimal_path,
        strict=True,
    ):
        seen = {
            *(("node", node_id) for node_id in trajectory["emitted_nodes"]),
            *(("edge", edge_id) for edge_id in trajectory["emitted_edges"]),
        }
        standard = {
            *(("node", node_id) for node_id in nodes),
            *(("edge", edge_id) for edge_id in edges),
        }

        path_nodes = set(path[1:])
        path_coverage = (
            len(trajectory["visited_nodes"] & path_nodes) / len(path_nodes)
            if path_nodes
            else 1.0
        )
        true_positives = len(seen & standard)
        if standard:
            recall = true_positives / len(standard)
        else:
            recall = path_coverage

        if seen:
            precision = true_positives / len(seen)
        else:
            precision = 1.0 if not standard else 0.0

        reward = (
            RECALL_WEIGHT * recall
            + PRECISION_WEIGHT * precision
            + PATH_COVERAGE_WEIGHT * path_coverage
        )

        hallucinations = min(
            trajectory.get("hallucinated_node_count", 0),
            MAX_PENALISED_HALLUCINATIONS,
        )
        reward *= max(0.0, 1.0 - HALLUCINATION_PENALTY * hallucinations)

        if not trajectory.get("valid", True):
            reward = min(reward * INVALID_TRAJECTORY_SCALE, INVALID_TRAJECTORY_REWARD_CAP)

        rewards.append(reward)

    return rewards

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
                "max_new_tokens": 2048,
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

class CrawlerGRPOTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        output["trajectories"] = [item["trajectories"] for item in inputs]
        return output

    def _inner_compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("return_outputs=True is not supported in CrawlerGRPOTrainer.compute_loss")

        steps = inputs['steps']
        advantages = inputs['advantages']

        step_losses = []

        for step, advantage in zip(steps, advantages, strict=True):
            # Shape: (1, prompt_length P)
            prompt_ids = torch.tensor(step.prompt_ids, device=self.accelerator.device).unsqueeze(0)
            # Shape: (1, completion_length C)
            completion_ids = torch.tensor(step.completion_ids, device=self.accelerator.device).unsqueeze(0)

            # We want to get logprobs for the completion tokens conditioned
            # on the prompt tokens
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.ones_like(input_ids, device=self.accelerator.device)

            # This now gives us only the logprobs for the completion tokens
            # by specifying logits_to_keep
            new_logprobs, _, _ = self._get_per_token_logps_and_entropies(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=completion_ids.size(1),
                batch_size=1,
            ) # (1, C)
            if ENABLE_PERF_METRICS:
                print(
                    "MEMORY USED : "
                    f"{torch.cuda.memory_allocated(device=self.accelerator.device) / 1e9:.2f} GB\n"
                    "PEAK MEMORY: "
                    f"{torch.cuda.max_memory_allocated(device=self.accelerator.device) / 1e9:.2f} GB"
                )
            new_logprobs = new_logprobs.squeeze(0) # (C,)

            old_logprobs = torch.tensor(step.logprobs, device=self.accelerator.device) # (C,)

            ratio = torch.exp(new_logprobs - old_logprobs)
            clipped_ratio = torch.clamp(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high)

            unclipped_objective = ratio * advantage
            clipped_objective = clipped_ratio * advantage

            token_losses = -torch.min(unclipped_objective, clipped_objective)
            step_losses.append(token_losses.mean())

        loss = torch.stack(step_losses).mean()
        if model.training:
            loss /= self.current_gradient_accumulation_steps

        return loss

    def compute_loss(self, *args, **kwargs) -> torch.Tensor:
        if not ENABLE_PERF_METRICS:
            return self._inner_compute_loss(*args, **kwargs)

        try:
            with torch.profiler.profile(profile_memory=True, record_shapes=True) as prof:
                loss = self._inner_compute_loss(*args, **kwargs)
            return loss
        except Exception as e:
            print(f"Error during loss computation: {e}")
            print(prof.key_averages().table(sort_by="self_cuda_memory_usage"))
            raise

    def _chunk_inputs(self, inputs, chunk_size):
        chunks = []

        step_advantages = [
            (step, advantage)
            for trajectory, advantage in zip(
                inputs['trajectories'], inputs['advantages'], strict=True
            )
            for step in trajectory['steps']
        ]
        for i in range(0, len(step_advantages), chunk_size):
            chunk = step_advantages[i:i + chunk_size]
            input_chunk = {
                'steps': [step for step, _ in chunk],
                'advantages': [advantage for _, advantage in chunk],
            }
            chunks.append(input_chunk)
        return chunks

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)

        total_loss = 0
        step_count = sum(len(trajectory['steps']) for trajectory in inputs['trajectories'])

        with self.compute_loss_context_manager():
            for chunk in self._chunk_inputs(inputs, 10):
                chunk_loss = self.compute_loss(model, chunk, num_items_in_batch=num_items_in_batch)
                scaled_chunk_loss = chunk_loss / step_count
                self.accelerator.backward(scaled_chunk_loss)

                total_loss += chunk_loss.detach()

        return total_loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        inputs = self._prepare_inputs(inputs)

        total_loss = 0
        step_count = sum(len(trajectory['steps']) for trajectory in inputs['trajectories'])

        with torch.no_grad(), self.compute_loss_context_manager():
            for chunk in self._chunk_inputs(inputs, 10):
                chunk_loss = self.compute_loss(model, chunk)
                total_loss += chunk_loss.detach() * len(chunk['steps'])

        loss = (total_loss / step_count) if step_count else total_loss
        return loss, None, None


def build_trainer() -> GRPOTrainer:
    dataset = build_rl_dataset()
    policy = PeftModel.from_pretrained(
        model,
        "outputs/sft/adapter",
        is_trainable=True,
    )
    args = GRPOConfig(
        output_dir="outputs/grpo",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=4,
        num_generations_eval=1,
        steps_per_generation=1,
        num_iterations=1,
        learning_rate=2e-6,
        warmup_steps=2,
        max_grad_norm=0.5,
        max_completion_length=2048,
        beta=0.0,
        bf16=torch.cuda.is_available(),
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
    )
    return CrawlerGRPOTrainer(
        model=policy,
        reward_funcs=reward_func,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        rollout_func=rollout_func,
    )


if __name__ == "__main__":
    trainer = build_trainer()
    trainer.train()
