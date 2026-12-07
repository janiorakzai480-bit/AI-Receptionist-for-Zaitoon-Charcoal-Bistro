
"""
Qwen-native SFT converter for Zaitoon & Charcoal Bistro.

Reads dialogues_v2_{train,val,test}.jsonl.
Writes sft_v2_{train,val,test}.jsonl.

Uses the actual runtime system_prompt.build_messages().
Creates prompt-completion examples so TRL can apply
completion_only_loss=True.
"""

import json
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer
from src.app import system_prompt

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if not tokenizer.chat_template:
        raise RuntimeError("Tokenizer has no native chat template.")

    if not tokenizer.eos_token:
        raise RuntimeError("Tokenizer EOS token is missing.")

    return tokenizer


def serialize_tool_call(turn):
    calls = turn.get("tool_calls") or []

    if len(calls) != 1:
        raise ValueError(
            f"Expected exactly one tool call, found {len(calls)}"
        )

    call = calls[0]

    if isinstance(call, dict):
        completion = json.dumps(call, ensure_ascii=False)
    elif isinstance(call, str):
        completion = call
    else:
        raise TypeError(f"Unsupported tool call type: {type(call)}")

    parsed = json.loads(completion)

    if not isinstance(parsed, dict):
        raise ValueError("Tool call must be a JSON object.")

    if not parsed.get("name") or not isinstance(
        parsed.get("arguments"), dict
    ):
        raise ValueError("Tool call must contain name and arguments.")

    return completion


def build_prompt(history, tokenizer):
    messages = system_prompt.build_messages(history)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    if not prompt.endswith("<|im_start|>assistant\n"):
        raise ValueError(
            "Qwen prompt does not end with assistant generation prefix."
        )

    return prompt


def verify_boundary(prompt, completion, tokenizer):
    prompt_ids = tokenizer(
        prompt, add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        prompt + completion, add_special_tokens=False
    )["input_ids"]

    common = 0

    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        common += 1

    if common != len(prompt_ids):
        raise ValueError(
            "Prompt/completion token boundary mismatch."
        )


def turns_to_examples(dialogue, tokenizer):
    examples = []
    history = []

    for turn_index, turn in enumerate(dialogue["turns"]):
        role = turn.get("role")

        if role == "assistant":
            if turn.get("tool_calls"):
                raw_completion = serialize_tool_call(turn)
                example_type = "tool_call"
            elif turn.get("content"):
                raw_completion = str(turn["content"])
                example_type = "response"
            else:
                history.append(turn)
                continue

            prompt = build_prompt(history, tokenizer)
            completion = raw_completion + tokenizer.eos_token

            verify_boundary(prompt, completion, tokenizer)

            examples.append({
                "example_id": f"{dialogue['id']}_turn_{turn_index}",
                "dialogue_id": dialogue["id"],
                "scenario_family": dialogue.get("scenario_family"),
                "template_family_id": dialogue.get("template_family_id"),
                "split": dialogue.get("split"),
                "type": example_type,
                "handoff": bool(turn.get("handoff", False)),
                "prompt": prompt,
                "completion": completion,
                "text": prompt + completion,
            })

        # Preserve original runtime turn structure.
        # build_messages() will convert tool results into
        # trusted application context, not assistant output.
        history.append(turn)

    return examples


def convert_split(split, tokenizer):
    source = DATA_DIR / f"dialogues_v2_{split}.jsonl"
    destination = DATA_DIR / f"sft_v2_{split}.jsonl"

    if not source.exists():
        raise FileNotFoundError(source)

    if destination.exists():
        raise FileExistsError(destination)

    examples = []

    with source.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            dialogue = json.loads(line)

            if dialogue.get("split") != split:
                raise ValueError(
                    f"Split mismatch in {source.name}, line {line_number}"
                )

            examples.extend(
                turns_to_examples(dialogue, tokenizer)
            )

    if not examples:
        raise ValueError(f"No SFT examples generated for {split}")

    # Write exclusively. Never overwrite an existing output.
    with destination.open("x", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    types = Counter(e["type"] for e in examples)

    print(f"\n{split.upper()}")
    print("Source dialogues:", sum(
        1 for line in source.open(encoding="utf-8") if line.strip()
    ))
    print("SFT examples:", len(examples))
    print("Tool calls:", types["tool_call"])
    print("Assistant responses:", types["response"])
    print("Output:", destination)

    return examples


def main():
    tokenizer = load_tokenizer()

    all_examples = {}

    for split in ["train", "val", "test"]:
        all_examples[split] = convert_split(split, tokenizer)

    print("\nV2 SFT CONVERSION COMPLETED")
    print("Model:", MODEL_ID)
    print("Native Qwen template: YES")
    print("Runtime message builder: YES")
    print("Trusted tool-result context: YES")
    print("Completion EOS token:", tokenizer.eos_token)


if __name__ == "__main__":
    main()
