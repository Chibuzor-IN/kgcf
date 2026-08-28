import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")

def generate(model, prompt: str, system_prompt: str = None, **generation_kwargs) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        kwargs = {
            "max_new_tokens": 2048,
            "num_beams": 1,
            "do_sample": False,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if generation_kwargs:
            kwargs.update(generation_kwargs)
        outputs = model.generate(
            **inputs,
            **kwargs
        )

    prompt_ids = inputs["input_ids"][0]
    new_tokens = outputs.sequences[0, prompt_ids.shape[-1]:]
    scores = torch.stack(outputs.scores, dim=0)[:, 0, :]
    logprobs = scores.float().log_softmax(dim=-1)
    selected_logprobs = logprobs.gather(
        dim=-1,
        index=new_tokens.unsqueeze(-1),
    ).squeeze(-1)
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return {
        "text": response,
        "prompt_ids": prompt_ids.tolist(),
        "completion_ids": new_tokens.tolist(),
        "logprobs": selected_logprobs.tolist(),
    }

if __name__ == "__main__":
    print(model)
    messages = [
        {
            "role": "user",
            "content": "Briefly explain what a directed graph is.",
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=1,
            do_sample=False
        )

    new_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(response)
