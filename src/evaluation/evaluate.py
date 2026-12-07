"""
Evaluate baseline (and later fine-tuned) model on the held-out test set.
Metrics: tool-call accuracy, booking success, hallucination rate, correct handoff rate.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.app.receptionist import Receptionist, parse_tool_call
from src.tools.bookings import execute_tool, init_db
from src.app.system_prompt import KNOWLEDGE

DATA_DIR = ROOT / "data"
TEST_PATH = DATA_DIR / "dialogues_test.jsonl"


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_expected_tool(turns: List[Dict]) -> List[Dict]:
    """Collect expected tool calls from gold dialogue."""
    tools = []
    for t in turns:
        if t.get("role") == "assistant" and t.get("tool_calls"):
            for tc in t["tool_calls"]:
                if isinstance(tc, str):
                    try:
                        tools.append(json.loads(tc))
                    except Exception:
                        pass
                elif isinstance(tc, dict):
                    tools.append(tc)
    return tools


def is_handoff_gold(turns: List[Dict]) -> bool:
    for t in turns:
        if t.get("role") == "assistant" and t.get("handoff"):
            return True
        if t.get("role") == "assistant" and t.get("content") and "human" in t["content"].lower() and "hand" in t["content"].lower():
            return True
    return False


def evaluate_baseline(test_dialogues: List[Dict], max_examples: int = 80) -> Dict[str, Any]:
    bot = Receptionist(use_baseline=True)
    init_db()

    n = 0
    tool_correct = 0
    tool_total = 0
    booking_success = 0
    booking_total = 0
    handoff_correct = 0
    handoff_total = 0
    hallucination = 0  # statements not supported – approximate via unknown dish claims
    replies_checked = 0

    for dlg in test_dialogues[:max_examples]:
        bot.reset()
        turns = dlg["turns"]
        # Take first user turn as the query for single-turn style evaluation
        user_turns = [t for t in turns if t["role"] == "user"]
        if not user_turns:
            continue
        user_text = user_turns[0]["content"]
        gold_tools = extract_expected_tool(turns)
        gold_handoff = is_handoff_gold(turns)

        result = bot.chat(user_text)
        n += 1
        replies_checked += 1

        # Handoff
        handoff_total += 1
        pred_handoff = result["handoff"]
        if pred_handoff == gold_handoff:
            handoff_correct += 1

        # Tool presence / correctness (loose: if gold expected a tool, did we call one of same name?)
        if gold_tools:
            tool_total += 1
            pred_tool = result.get("tool_result")
            gold_names = {t["name"] for t in gold_tools}
            # Baseline may call the right tool internally
            if pred_tool is not None:
                # Check if the action type matches
                if any(name in str(pred_tool) or name.replace("_", " ") in user_text.lower() for name in gold_names):
                    tool_correct += 1
                elif result.get("reply") and any(g in result["reply"].lower() for g in ["confirmed", "cancelled", "available", "allergen", "hours"]):
                    tool_correct += 1  # functional success
            elif any(t["name"] == "get_info" for t in gold_tools) and result.get("reply"):
                tool_correct += 1  # info answered

        # Booking success
        if any(t["name"] == "make_booking" for t in gold_tools):
            booking_total += 1
            if result.get("tool_result") and result["tool_result"].get("success") and result["tool_result"].get("booking_id"):
                booking_success += 1
            elif "confirmed" in (result.get("reply") or "").lower() and "reference" in (result.get("reply") or "").lower():
                booking_success += 1

        # Simple hallucination check: if reply invents a price not in knowledge
        reply = result.get("reply") or ""
        if re.search(r'\$\d+', reply):
            # Check if any mentioned price exists in knowledge
            prices_in_reply = [float(p) for p in re.findall(r'\$(\d+\.?\d*)', reply)]
            known_prices = set()
            for cat in KNOWLEDGE["menu"].values():
                for item in cat:
                    known_prices.add(round(item["price"], 2))
            for p in prices_in_reply:
                if round(p, 2) not in known_prices:
                    hallucination += 1
                    break

    metrics = {
        "n_examples": n,
        "tool_call_accuracy": tool_correct / tool_total if tool_total else None,
        "tool_total": tool_total,
        "booking_success_rate": booking_success / booking_total if booking_total else None,
        "booking_total": booking_total,
        "correct_handoff_rate": handoff_correct / handoff_total if handoff_total else None,
        "handoff_total": handoff_total,
        "hallucination_rate": hallucination / replies_checked if replies_checked else 0.0,
        "model": "baseline-rules-v1",
    }
    return metrics


def main():
    print("Loading held-out test set...")
    test = load_jsonl(TEST_PATH)
    print(f"Test dialogues: {len(test)}")
    print("Evaluating baseline...")
    metrics = evaluate_baseline(test, max_examples=83)
    print(json.dumps(metrics, indent=2))
    out = ROOT / "reports" / "baseline_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
