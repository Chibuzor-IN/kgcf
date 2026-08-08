from datasets import Dataset

examples = [
    {
        "messages": [
            {
                "role": "system",
                "content": "Follow the instruction and answer concisely.",
            },
            {
                "role": "user",
                "content": "What is the capital of France?",
            },
            {
                "role": "assistant",
                "content": "Paris.",
            },
        ]
    }
]

dataset = Dataset.from_list(examples)
