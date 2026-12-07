
"""
Qwen2.5-0.5B QLoRA fine-tuning for Zaitoon & Charcoal Bistro.

Uses:
- Qwen-native prompt/completion SFT examples
- Completion-only loss
- 2048-token context
- Separate v2 train and validation datasets

This script trains only when explicitly executed.
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTTrainer, SFTConfig


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_name",
        default="Qwen/Qwen2.5-0.5B-Instruct"
    )
    parser.add_argument(
        "--output_dir",
        default=str(WEIGHTS_DIR / "lora-receptionist-v2-no-amp")
    )
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--use_4bit", action="store_true", default=True)

    return parser.parse_args()


def validate_dataset(dataset, split):
    required_columns = {"prompt", "completion"}
    missing = required_columns - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"{split} dataset is missing columns: {sorted(missing)}"
        )

    if len(dataset) == 0:
        raise ValueError(f"{split} dataset is empty.")

    for index in range(len(dataset)):
        row = dataset[index]

        if not row["prompt"].endswith("<|im_start|>assistant\n"):
            raise ValueError(
                f"{split} example {index}: invalid Qwen prompt ending."
            )

        if not row["completion"].endswith("<|im_end|>"):
            raise ValueError(
                f"{split} example {index}: missing Qwen EOS token."
            )

    print(f"{split} dataset validation: PASS ({len(dataset)} examples)")


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for this configured QLoRA run."
        )

    if not args.use_4bit:
        raise RuntimeError(
            "This v2 training configuration expects 4-bit QLoRA."
        )

    output_dir = Path(args.output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new output directory to protect existing weights."
        )

    if args.max_seq_length < 1772:
        raise ValueError(
            "max_seq_length must be at least 1772 for the audited dataset."
        )

    torch.manual_seed(args.seed)

    print("=" * 75)
    print("ZAITOON QWEN V2 QLORA TRAINING")
    print("=" * 75)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", args.model_name)
    print("Max sequence length:", args.max_seq_length)
    print("Batch size:", args.batch_size)
    print("Gradient accumulation:", args.grad_accum)
    print("Effective batch size:", args.batch_size * args.grad_accum)
    print("Epochs:", args.num_epochs)
    print("Learning rate:", args.lr)
    print("Warmup steps:", args.warmup_steps)

    # Tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True
    )

    if tokenizer.eos_token != "<|im_end|>":
        raise ValueError("Unexpected Qwen EOS token.")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # QLoRA configuration.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load only v2 prompt/completion data.
    train_path = DATA_DIR / "sft_v2_train.jsonl"
    val_path = DATA_DIR / "sft_v2_val.jsonl"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Required v2 SFT files are missing.")

    train_ds = load_dataset(
        "json",
        data_files=str(train_path),
        split="train"
    )

    val_ds = load_dataset(
        "json",
        data_files=str(val_path),
        split="train"
    )

    validate_dataset(train_ds, "Train")
    validate_dataset(val_ds, "Validation")

    # Keep only the prompt and completion fields.
    train_ds = train_ds.select_columns(["prompt", "completion"])
    val_ds = val_ds.select_columns(["prompt", "completion"])

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=2,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        fp16=False,
        bf16=False,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        max_length=args.max_seq_length,
        truncation_mode="keep_start",
        packing=False,
        completion_only_loss=True,
        assistant_only_loss=False,
        gradient_checkpointing=True,
        dataset_num_proc=1,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    print("\nStarting training...")
    result = trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    config_record = vars(args)
    config_record["dataset_version"] = "v2"
    config_record["completion_only_loss"] = True
    config_record["assistant_only_loss"] = False
    config_record["effective_batch_size"] = (
        args.batch_size * args.grad_accum
    )

    with (output_dir / "train_config.json").open("w") as f:
        json.dump(config_record, f, indent=2)

    print("\nTraining completed.")
    print("Adapter saved to:", output_dir)
    print("Training metrics:", result.metrics)


if __name__ == "__main__":
    main()
