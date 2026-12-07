# Technical Report — Zaitoon & Charcoal Bistro AI Receptionist

## 1. Project overview

This project is an educational prototype of a restaurant AI receptionist.
It combines a local restaurant knowledge base, rule-based conversation handling, reservation tools, and a Gradio interface.

## 2. Current application architecture

- Interface: Gradio
- Current assistant: Rule-based baseline
- Knowledge source: data/knowledge.json
- Reservation storage: SQLite
- Application entry point: src/app/demo.py
- Reservation tools: src/tools/bookings.py

The current dashboard initializes the receptionist with use_baseline=True.
The experimental fine-tuned adapter is not integrated into the current dashboard.

## 3. Dataset

Original synthetic dialogue dataset: 550 conversations (385 train, 82 validation, 83 test).
Original SFT dataset: 1,390 examples (975 train, 199 validation, 216 test).
Separate V2 dialogue dataset: 168 conversations (120 train, 24 validation, 24 test).
Separate V2 SFT dataset: 294 examples (210 train, 42 validation, 42 test).

All dialogue data is synthetic. See DATA_SOURCES.md.

## 4. Baseline evaluation

The saved baseline evaluation covers 83 held-out dialogues.

| Metric | Result |
|---|---:|
| Correct handoff rate | 0.98795 (82/83) |
| Hallucination rate | 0.00 |
| Tool-call accuracy | 0.52778 (38/72) |
| Booking success rate | 0.25926 (7/27) |

These measurements describe the rule-based baseline only.
They are not results for the fine-tuned model.
Source: reports/baseline_metrics.json.

## 5. Experimental fine-tuning

The project includes an experimental QLoRA/LoRA fine-tuning run using Qwen/Qwen2.5-0.5B-Instruct.
The V2 SFT training split contains 210 examples.
The adapter has not completed independent evaluation and is not used by the dashboard.

## 6. Safety and limitations

- The restaurant and its operational information are fictional.
- Synthetic data does not establish real-world reliability.
- The rule-based baseline may fail on unexpected wording.
- Allergen information is limited to documented knowledge.
- An empty documented allergen list is not proof that a dish is allergen-free.
- Cross-contamination status is unverified.
- The assistant must not guarantee allergen safety.
- Unsupported requests require human handoff.
- This prototype is not a production-ready restaurant service.

## 7. Reproducibility

Install dependencies using requirements.txt.
Run the application from the project root with:

```bash
PYTHONPATH=. python -m src.app.demo
```

Model weights and runtime database files are excluded from Git by default.
