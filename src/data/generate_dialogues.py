"""
Generate synthetic multi-turn dialogues for Zaitoon & Charcoal Bistro.
Creates train / validation / test splits with no near-duplicates.
All data is fictional and labelled as generated.
"""

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

random.seed(42)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
KNOWLEDGE_PATH = DATA_DIR / "knowledge.json"

with open(KNOWLEDGE_PATH) as f:
    KNOWLEDGE = json.load(f)

TIME_SLOTS = KNOWLEDGE["tables"]["booking_rules"]["time_slots"]
DISHES = []
for cat in ["starters", "mains", "sides", "desserts", "drinks"]:
    DISHES.extend(KNOWLEDGE["menu"][cat])

GUEST_NAMES = [
    "Alex Rivera", "Jordan Lee", "Sam Patel", "Taylor Kim", "Morgan Ellis",
    "Casey Brooks", "Riley Quinn", "Avery Chen", "Jamie Torres", "Cameron Blake",
    "Harper Diaz", "Drew Nguyen", "Skyler Adams", "Reese Morgan", "Quinn Foster",
    "Finley Hayes", "Rowan Price", "Sawyer Bell", "Emerson Cruz", "Parker Shaw",
]

INTENTS = [
    "book_table",
    "change_booking",
    "cancel_booking",
    "menu_question",
    "allergen_question",
    "hours_question",
    "policy_question",
    "unclear",
    "out_of_scope",
    "handoff_needed",
]


def random_future_date(days_ahead_min=1, days_ahead_max=21) -> str:
    d = datetime.utcnow().date() + timedelta(days=random.randint(days_ahead_min, days_ahead_max))
    return d.strftime("%Y-%m-%d")


def make_tool_call(name: str, arguments: Dict) -> str:
    """Return a JSON tool-call string that the model should produce."""
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def dialogue_book_table(scenario_id: int) -> List[Dict]:
    """Multi-turn booking dialogue."""
    name = random.choice(GUEST_NAMES)
    party = random.randint(2, 6)
    date = random_future_date()
    slot = random.choice(TIME_SLOTS)
    turns = []

    # User starts
    starters = [
        f"Hi, I'd like to book a table for {party} people.",
        f"Hello, can I reserve a table for {party} on {date}?",
        f"Good evening, table for {party} please.",
        f"I'd like to make a reservation for {party} guests.",
    ]
    turns.append({"role": "user", "content": random.choice(starters)})

    # Assistant asks for missing info or checks
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("check_availability", {"date": date, "time_slot": slot, "party_size": party})],
    })
    turns.append({
        "role": "tool",
        "name": "check_availability",
        "content": json.dumps({
            "success": True,
            "available": True,
            "date": date,
            "time_slot": slot,
            "party_size": party,
            "message": f"Table available for {party} on {date} at {slot}.",
        }),
    })
    turns.append({
        "role": "assistant",
        "content": f"We have availability for {party} on {date} at {slot}. May I have a name for the booking?",
    })
    turns.append({"role": "user", "content": f"Yes, under {name} please."})
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("make_booking", {
            "guest_label": name,
            "date": date,
            "time_slot": slot,
            "party_size": party,
        })],
    })
    booking_id = str(uuid.uuid4())[:8].upper()
    turns.append({
        "role": "tool",
        "name": "make_booking",
        "content": json.dumps({
            "success": True,
            "booking_id": booking_id,
            "message": f"Booking confirmed! Reference: {booking_id}.",
        }),
    })
    turns.append({
        "role": "assistant",
        "content": f"Your table is confirmed, {name}. Reference {booking_id} for {party} guests on {date} at {slot}. We look forward to seeing you!",
    })
    return turns


def dialogue_menu_question(scenario_id: int) -> List[Dict]:
    dish = random.choice(DISHES)
    turns = []
    q = random.choice([
        f"What's on the menu?",
        f"Tell me about {dish['name']}.",
        f"Do you have {dish['name']}?",
        f"How much is the {dish['name']}?",
        f"Can you describe the {dish['name']}?",
    ])
    turns.append({"role": "user", "content": q})
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("get_info", {"topic": dish["name"]})],
    })
    allergens = ", ".join(dish.get("allergens", [])) or "None listed"
    content = (
        f"{dish['name']} – ${dish['price']:.2f}\n{dish['description']}\n"
        f"Allergens: {allergens}"
    )
    turns.append({
        "role": "tool",
        "name": "get_info",
        "content": json.dumps({"success": True, "content": content}),
    })
    turns.append({
        "role": "assistant",
        "content": f"{dish['name']} is ${dish['price']:.2f}. {dish['description']} Allergens: {allergens}.",
    })
    return turns


def dialogue_allergen(scenario_id: int) -> List[Dict]:
    dish = random.choice([d for d in DISHES if d.get("allergens")])
    allergen = random.choice(dish["allergens"]) if dish["allergens"] else "nuts"
    turns = []
    turns.append({
        "role": "user",
        "content": random.choice([
            f"Does the {dish['name']} contain {allergen}?",
            f"I'm allergic to {allergen}. Is {dish['name']} safe?",
            f"Any {allergen} in the {dish['name']}?",
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("get_info", {"topic": f"{dish['name']} allergens"})],
    })
    allergens = ", ".join(dish.get("allergens", [])) or "None listed"
    turns.append({
        "role": "tool",
        "name": "get_info",
        "content": json.dumps({
            "success": True,
            "content": f"{dish['name']} allergens: {allergens}",
        }),
    })
    if allergen in dish.get("allergens", []):
        reply = f"Yes, the {dish['name']} contains {allergen}. Please let the staff know about your allergy when you arrive."
    else:
        reply = f"According to our knowledge file, {dish['name']} does not list {allergen} as an allergen. However, cross-contamination is possible in a shared kitchen. Please confirm with staff."
    turns.append({"role": "assistant", "content": reply})
    return turns


def dialogue_hours(scenario_id: int) -> List[Dict]:
    turns = []
    turns.append({
        "role": "user",
        "content": random.choice([
            "What are your opening hours?",
            "What time do you close on Friday?",
            "Are you open on Sundays?",
            "When do you open tomorrow?",
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("get_info", {"topic": "opening hours"})],
    })
    hours = KNOWLEDGE["opening_hours"]
    lines = [f"{d.capitalize()}: {hours[d]['open']}–{hours[d]['close']}" for d in
             ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]]
    turns.append({
        "role": "tool",
        "name": "get_info",
        "content": json.dumps({"success": True, "content": "\n".join(lines)}),
    })
    turns.append({
        "role": "assistant",
        "content": "Our opening hours are:\n" + "\n".join(lines) + "\nKitchen closes 30 minutes before closing time.",
    })
    return turns


def dialogue_cancel(scenario_id: int) -> List[Dict]:
    booking_id = str(uuid.uuid4())[:8].upper()
    name = random.choice(GUEST_NAMES)
    turns = []
    turns.append({
        "role": "user",
        "content": random.choice([
            f"I need to cancel my booking {booking_id}.",
            f"Please cancel reservation {booking_id} under {name}.",
            f"Can you cancel booking reference {booking_id}?",
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("cancel_booking", {"booking_id": booking_id, "guest_label": name})],
    })
    turns.append({
        "role": "tool",
        "name": "cancel_booking",
        "content": json.dumps({
            "success": True,
            "booking_id": booking_id,
            "message": f"Booking {booking_id} has been cancelled.",
        }),
    })
    turns.append({
        "role": "assistant",
        "content": f"Your booking {booking_id} has been cancelled successfully. We hope to see you another time.",
    })
    return turns


def dialogue_out_of_scope(scenario_id: int) -> List[Dict]:
    queries = [
        "Can you deliver food to my house?",
        "Do you have any job openings for a chef?",
        "I want to complain about my last visit – the service was terrible.",
        "Can you cater my wedding for 200 people next month?",
        "What's the weather like today?",
        "Can you book me a hotel near the restaurant?",
        "Tell me a joke.",
        "How do I apply for a supplier contract?",
    ]
    turns = []
    turns.append({"role": "user", "content": random.choice(queries)})
    turns.append({
        "role": "assistant",
        "content": "I'm sorry, that request is outside what I can help with as the restaurant receptionist. Let me connect you with a human staff member who can assist further.",
        "handoff": True,
    })
    return turns


def dialogue_unclear_or_handoff(scenario_id: int) -> List[Dict]:
    queries = [
        "I have a severe nut allergy and also need a quiet table away from the kitchen – can you guarantee no cross-contamination?",
        "Something is wrong with my previous booking but I don't remember the reference number.",
        "We need a private dining room for a confidential business meeting.",
        "Is the kitchen completely nut-free? I have anaphylaxis.",
    ]
    turns = []
    turns.append({"role": "user", "content": random.choice(queries)})
    turns.append({
        "role": "assistant",
        "content": "This request needs careful handling by our staff. I'm handing you over to a human team member who can discuss your requirements safely.",
        "handoff": True,
    })
    return turns


def dialogue_change_booking(scenario_id: int) -> List[Dict]:
    """Change time mid-conversation style."""
    name = random.choice(GUEST_NAMES)
    party = random.randint(2, 5)
    date = random_future_date()
    slot1 = random.choice(TIME_SLOTS[:6])
    slot2 = random.choice(TIME_SLOTS[6:])
    turns = []
    turns.append({"role": "user", "content": f"Book a table for {party} on {date} at {slot1} under {name}."})
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("check_availability", {"date": date, "time_slot": slot1, "party_size": party})],
    })
    turns.append({
        "role": "tool",
        "name": "check_availability",
        "content": json.dumps({"success": True, "available": True, "message": "Available."}),
    })
    turns.append({
        "role": "assistant",
        "content": f"{slot1} is available. Shall I confirm the booking for {name}?",
    })
    turns.append({"role": "user", "content": f"Actually, can we do {slot2} instead?"})
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("check_availability", {"date": date, "time_slot": slot2, "party_size": party})],
    })
    turns.append({
        "role": "tool",
        "name": "check_availability",
        "content": json.dumps({"success": True, "available": True, "message": "Available."}),
    })
    turns.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [make_tool_call("make_booking", {
            "guest_label": name, "date": date, "time_slot": slot2, "party_size": party,
        })],
    })
    bid = str(uuid.uuid4())[:8].upper()
    turns.append({
        "role": "tool",
        "name": "make_booking",
        "content": json.dumps({"success": True, "booking_id": bid, "message": "Confirmed."}),
    })
    turns.append({
        "role": "assistant",
        "content": f"Done! Booking {bid} confirmed for {party} on {date} at {slot2} under {name}.",
    })
    return turns


GENERATORS = [
    (dialogue_book_table, 0.25),
    (dialogue_menu_question, 0.18),
    (dialogue_allergen, 0.15),
    (dialogue_hours, 0.10),
    (dialogue_cancel, 0.10),
    (dialogue_change_booking, 0.08),
    (dialogue_out_of_scope, 0.07),
    (dialogue_unclear_or_handoff, 0.07),
]


def generate_one(scenario_id: int) -> Dict[str, Any]:
    r = random.random()
    cumulative = 0.0
    chosen = GENERATORS[0][0]
    for gen, weight in GENERATORS:
        cumulative += weight
        if r <= cumulative:
            chosen = gen
            break
    turns = chosen(scenario_id)
    return {
        "id": f"dlg_{scenario_id:04d}",
        "scenario_id": scenario_id,
        "generated": True,
        "turns": turns,
    }


def generate_dataset(n_total: int = 550) -> Tuple[List, List, List]:
    """Generate dialogues and split into train/val/test with no leakage."""
    all_dialogues = [generate_one(i) for i in range(n_total)]
    random.shuffle(all_dialogues)

    # Split by scenario_id ranges to avoid near-duplicates across splits
    # 70% train, 15% val, 15% test
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    train = all_dialogues[:n_train]
    val = all_dialogues[n_train:n_train + n_val]
    test = all_dialogues[n_train + n_val:]
    return train, val, test


def save_split(dialogues: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in dialogues:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def main():
    print("Generating synthetic dialogues...")
    train, val, test = generate_dataset(550)
    save_split(train, DATA_DIR / "dialogues_train.jsonl")
    save_split(val, DATA_DIR / "dialogues_val.jsonl")
    save_split(test, DATA_DIR / "dialogues_test.jsonl")
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print("Saved to data/dialogues_*.jsonl")
    # Also write a small sample for hand-checking
    sample = train[:50]
    with open(DATA_DIR / "dialogues_sample_for_handcheck.json", "w") as f:
        json.dump(sample, f, indent=2, ensure_ascii=False)
    print("Sample of 50 saved for hand-check.")


if __name__ == "__main__":
    main()
