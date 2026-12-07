# Model Card — Zaitoon & Charcoal Bistro AI Receptionist

## Overview

This project is an educational restaurant-receptionist prototype using fictional restaurant information.

The current Gradio dashboard uses a rule-based baseline. The experimental fine-tuned language model is not integrated into the dashboard.

## Current deployed assistant

- Type: Rule-based baseline
- Knowledge source: data/knowledge.json
- Interface: Gradio
- Tools: Restaurant information and reservation operations
- Safety behavior: Human handoff for unsupported or designated safety-sensitive requests

## Experimental fine-tuned model

- Base model: Qwen/Qwen2.5-0.5B-Instruct
- Fine-tuning method: 4-bit QLoRA with LoRA
- LoRA rank: 16
- LoRA alpha: 32
- Epochs: 2
- Learning rate: 0.0002
- V2 training examples: 210
- V2 validation examples: 42
- V2 test examples: 42

The adapter is experimental. Independent evaluation has not been completed, so it is not designated as a validated production model or as the best-performing adapter.

## Baseline evaluation

The following results belong only to the rule-based baseline, evaluated on 83 held-out dialogues:

| Metric | Result |
|---|---:|
| Correct handoff rate | 0.98795 (82/83) |
| Hallucination rate | 0.00 |
| Tool-call accuracy | 0.52778 (38/72) |
| Booking success rate | 0.25926 (7/27) |

These results must not be interpreted as fine-tuned model performance.
Source: reports/baseline_metrics.json.

## Training data

The project contains synthetic restaurant-receptionist dialogue datasets.
Original dialogue split: 385 train, 82 validation, and 83 test conversations.
Original SFT split: 975 train, 199 validation, and 216 test examples.
The separate V2 dataset contains 120 train, 24 validation, and 24 test conversations.
See DATA_SOURCES.md for dataset details.

## Intended use

- Educational demonstrations of restaurant-receptionist workflows.
- Experimentation with dialogue systems, tool use, and human handoff.
- Local testing with fictional restaurant information.

## Limitations and safety

- This is not a production-ready restaurant service.
- The baseline uses rules and patterns and may fail on unexpected wording.
- Synthetic data may not represent real customer conversations.
- An empty documented allergen list does not prove that a dish is allergen-free.
- Cross-contamination status is unverified.
- The assistant must not guarantee allergen safety.
- Unsupported requests require human assistance.
- Reservation functionality should be tested with an isolated database before demonstrations.

## Distribution

Model weights are excluded from the project Git repository by default.
Check the base model, dataset, and dependency licenses before redistributing any model artifacts.
