"""SFT warm start on the SFT half (adapted from Go-Browse webexp/train/sft_policy.py).

    torchrun --nproc_per_node 2 webarena/train/sft.py

Environment: SFT_DATA (Go-Browse JSONL), MODEL_PATH, OUTPUT_DIR.
"""

import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.import_utils import is_torch_bf16_gpu_available
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

dataset_path = os.environ.get("SFT_DATA", "data/webarena/sft_train.jsonl")
model_id = os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")
output_dir = os.environ.get("OUTPUT_DIR", "checkpoints/webarena_sft")
bf16 = is_torch_bf16_gpu_available()

config = SFTConfig(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=int(os.environ.get("GRAD_ACCUM", "2")),  # 2 GPUs x 2 = batch 4
    warmup_steps=100,
    num_train_epochs=2,
    learning_rate=2e-5,
    fp16=not bf16,
    bf16=bf16,
    logging_steps=1,
    optim="paged_adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir=output_dir,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=1,
    dataset_text_field="text",
    max_seq_length=24000,
    packing=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataset_num_proc=8,
    report_to=os.environ.get("REPORT_TO", "none"),
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
collator = DataCollatorForCompletionOnlyLM(response_template="<|im_start|>assistant\n", tokenizer=tokenizer)


def to_text(batch):
    return {"text": [
        tokenizer.apply_chat_template(p + c, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        for p, c in zip(batch["prompt"], batch["completion"])
    ]}


dataset = load_dataset("json", data_files=dataset_path)["train"]
dataset = dataset.filter(lambda x: x["traj_reward"] > 0).map(lambda x: x["step_data"])
dataset = dataset.filter(lambda x: x["prompt"] and x["completion"])
dataset = dataset.map(to_text, batched=True, remove_columns=dataset.column_names)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    attn_implementation="flash_attention_2",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if bf16 else torch.float16,
)
model.config.use_cache = False

trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, data_collator=collator, args=config)
trainer.train()
trainer.save_model(os.path.join(output_dir, "final_checkpoint"))
tokenizer.save_pretrained(os.path.join(output_dir, "final_checkpoint"))
