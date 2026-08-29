from base import model, tokenizer
from data import build_sft_dataset

from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from trl import SFTConfig, SFTTrainer

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

checkpoint_model = PeftModel.from_pretrained(model, "outputs/sft/adapter")

if __name__ == "__main__":
    peft_model = get_peft_model(model, lora_config)

    training_args = SFTConfig(
        output_dir="outputs/test",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="epoch",
        bf16=True,
        max_length=512,
        report_to="none",
        assistant_only_loss=True
    )

    dataset = build_sft_dataset()
    trainer = SFTTrainer(
        model=peft_model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer
)
    trainer.train()
    peft_model.save_pretrained("outputs/sft/adapter")
    tokenizer.save_pretrained("outputs/sft/adapter")
