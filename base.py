import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")

def generate(model, prompt: str, system_prompt: str = None, **generation_kwargs) -> str:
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
        }
        if generation_kwargs:
            kwargs.update(generation_kwargs)
        outputs = model.generate(
            **inputs,
            **kwargs
        )

    new_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return response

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