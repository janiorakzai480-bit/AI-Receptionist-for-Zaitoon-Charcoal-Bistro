# Data Sources — Zaitoon & Charcoal Bistro

## Data overview

This project uses synthetic restaurant-receptionist data created for educational experimentation.
No real customer conversation dataset is claimed.

## 1. Original dialogue dataset

The original dialogue dataset contains 550 synthetic conversations.

| Split | Conversations |
|---|---:|
| Train | 385 |
| Validation | 82 |
| Test | 83 |
| Total | 550 |

## 2. Original supervised fine-tuning dataset

The original SFT dataset contains 1,390 examples.

| Split | Examples |
|---|---:|
| Train | 975 |
| Validation | 199 |
| Test | 216 |
| Total | 1,390 |

## 3. Separate V2 dialogue dataset

V2 is a separate synthetic dialogue dataset and must not be added to the original 550-dialogue count.

| Split | Conversations |
|---|---:|
| Train | 120 |
| Validation | 24 |
| Test | 24 |
| Total | 168 |

## 4. V2 supervised fine-tuning dataset

| Split | Examples |
|---|---:|
| Train | 210 |
| Validation | 42 |
| Test | 42 |
| Total | 294 |

The experimental V2 adapter was trained using the V2 SFT dataset.

## 5. Restaurant knowledge base

The file data/knowledge.json contains fictional restaurant information, menu descriptions, opening hours, documented allergen information, and operational policies.
It is the local source of truth used by the application.

## 6. Runtime reservation data

The SQLite database under data/ stores reservation records for local testing.
It is runtime data, not a training dataset, and is excluded from Git by the project ignore rules.

## 7. Synthetic data and limitations

- Dialogue and SFT examples are synthetic.
- Synthetic examples may contain simplifications and may not represent real restaurant operations.
- Dataset counts describe separate versions and splits; do not combine them without a documented reason.
- The fine-tuned model has not completed independent evaluation.

## 8. Third-party model

Experimental fine-tuning uses Qwen/Qwen2.5-0.5B-Instruct as its base model.
Refer to the upstream model repository for its license and usage conditions.
