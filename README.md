# Zaitoon & Charcoal Bistro — AI Receptionist

A text-based AI receptionist prototype for a fictional restaurant.

**Current dashboard:** Rule-based baseline. The experimental fine-tuned model is not integrated into the dashboard.

## Project status

| Component | Status |
|---|---|
| Knowledge base | Implemented |
| Original synthetic dialogues | 550 |
| Original SFT examples | 975 train |
| Rule-based baseline | Implemented and evaluated |
| Reservation tools | Implemented |
| Human handoff | Implemented and runtime-tested |
| Gradio dashboard | Implemented |
| LoRA/QLoRA training | Experimental V2 run completed |
| Fine-tuned evaluation | Not yet completed |
| Fine-tuned dashboard integration | Not completed |

## Quick start

```bash
pip install -r requirements.txt
PYTHONPATH=. python -m src.app.demo
```

Open http://localhost:7860.

## Original dialogue dataset

| Split | Conversations |
|---|---:|
| Train | 385 |
| Validation | 82 |
| Test | 83 |
| Total | 550 |

## Original SFT dataset

| Split | Examples |
|---|---:|
| Train | 975 |
| Validation | 199 |
| Test | 216 |

## Separate V2 dataset

| Split | Dialogues | SFT examples |
|---|---:|---:|
| Train | 120 | 210 |
| Validation | 24 | 42 |
| Test | 24 | 42 |

All dialogue data is synthetic. See DATA_SOURCES.md.

## Baseline evaluation

Saved baseline results on 83 held-out dialogues:

| Metric | Result |
|---|---:|
| Correct handoff rate | 0.98795 (82/83) |
| Hallucination rate | 0.00 |
| Tool-call accuracy | 0.52778 (38/72) |
| Booking success rate | 0.25926 (7/27) |

These results describe the rule-based baseline only, not the fine-tuned model.
Source: reports/baseline_metrics.json.

## Experimental fine-tuning

- Base model: Qwen/Qwen2.5-0.5B-Instruct
- Method: 4-bit QLoRA with LoRA
- Rank: 16
- Alpha: 32
- Epochs: 2
- Learning rate: 0.0002
- Training data: 210 V2 SFT examples

The fine-tuned adapter has not completed independent evaluation and is not used by the current dashboard.
Model weights are excluded from Git by default.

## Safety and limitations

- Restaurant facts come from the local knowledge file.
- An empty documented allergen list does not prove food is allergen-free.
- Cross-contamination status is unverified.
- The assistant must not guarantee allergen safety.
- Unsupported delivery requests and designated safety-sensitive requests require human handoff.
- The baseline is keyword/pattern driven.
- This is an educational prototype using fictional restaurant data, not a production service.

## License and project information

Educational prototype. Check the licenses of the base model and third-party dependencies before redistributing related artifacts.
