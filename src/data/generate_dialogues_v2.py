
"""
Zaitoon & Charcoal Bistro - Synthetic Dialogue Generator V2.

Uses the actual booking engine and restaurant knowledge.
Uses isolated temporary SQLite databases.
Never modifies the production bookings database.
"""

import sys
import json
import random
import tempfile
from pathlib import Path
from collections import Counter

from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools import bookings
from src.app.system_prompt import KNOWLEDGE


DATA_DIR = ROOT / "data"
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

RESTAURANT_NAME = KNOWLEDGE["restaurant"]["name"]

FIXED_DATE = "2026-12-15"
FIXED_TIME = "18:00"

NAMES = [
    "Sara Khan",
    "Ahmed Malik",
    "Jamie Torres",
    "Ayesha Noor",
    "Daniel Reed",
    "Maya Hassan",
    "Omar Ali",
    "Emily Carter",
    "Hassan Raza",
    "Sofia James",
    "Bilal Ahmed",
    "Zara Khan",
    "Adam Wilson",
    "Noor Fatima",
]

BOOKING_OPENERS = [
    "I'd like to reserve a table for {party} on {date} at {time}.",
    "Can you book a table for {party} guests on {date} at {time}?",
    "Please check a reservation for {party} people on {date}, {time}.",
    "I need a table for {party} on {date} at {time}, please.",
    "Could I make a reservation for {party} guests on {date} at {time}?",
    "We would like to dine on {date} at {time}. There are {party} of us.",
    "Please arrange a table for {party} people on {date} at {time}.",
]


def json_text(value):
    return json.dumps(value, ensure_ascii=False)


def tool_turns(name, arguments, result, final_text):
    """Create turns using the current runtime tool-call structure."""

    call = {
        "name": name,
        "arguments": arguments
    }

    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [json_text(call)]
        },
        {
            "role": "tool",
            "name": name,
            "content": json_text(result)
        },
        {
            "role": "assistant",
            "content": final_text
        }
    ]


def new_dialogue(dialogue_id, scenario_id, intent, family_index, split, turns):
    return {
        "id": dialogue_id,
        "scenario_id": scenario_id,
        "scenario_family": intent,
        "template_family_id": f"TF-{intent.upper()}-{family_index + 1:02d}",
        "split": split,
        "generated": True,
        "is_synthetic": True,
        "is_mock_simulation": True,
        "data_origin": (
            "synthetic_generated_from_zaitoon_knowledge_and_booking_engine"
        ),
        "tool_contract_status": "matched_current_runtime",
        "turns": turns
    }


def run_in_isolated_database(db_path, callback):
    """Run one scenario without touching the production database."""

    original_db = bookings.DB_PATH

    try:
        bookings.DB_PATH = Path(db_path)
        bookings.init_db()
        return callback()

    finally:
        bookings.DB_PATH = original_db


def make_booking_fixture(name, party=2):
    """Create a real synthetic booking using the actual booking engine."""

    result = bookings.make_booking(
        guest_label=name,
        date=FIXED_DATE,
        time_slot=FIXED_TIME,
        party_size=party,
        notes="Synthetic dialogue fixture",
        knowledge=KNOWLEDGE
    )

    if not result.get("success"):
        raise RuntimeError(
            f"Could not create synthetic booking fixture: {result}"
        )

    return result


def generate_booking(dialogue_id, scenario_id, family_index, sample_index, split):
    name = NAMES[(family_index * 2 + sample_index) % len(NAMES)]
    party = [1, 2, 3, 4, 5, 6][(family_index + sample_index) % 6]

    user_text = BOOKING_OPENERS[family_index].format(
        party=party,
        date=FIXED_DATE,
        time=FIXED_TIME
    )

    def scenario():
        availability = bookings.check_availability(
            date=FIXED_DATE,
            time_slot=FIXED_TIME,
            party_size=party,
            knowledge=KNOWLEDGE
        )

        if not availability.get("success") or not availability.get("available"):
            raise RuntimeError(
                f"Unexpected availability failure: {availability}"
            )

        booking = bookings.make_booking(
            guest_label=name,
            date=FIXED_DATE,
            time_slot=FIXED_TIME,
            party_size=party,
            notes="Synthetic training dialogue",
            knowledge=KNOWLEDGE
        )

        if not booking.get("success"):
            raise RuntimeError(
                f"Unexpected booking failure: {booking}"
            )

        turns = [
            {"role": "user", "content": user_text}
        ]

        turns.extend(
            tool_turns(
                "check_availability",
                {
                    "date": FIXED_DATE,
                    "time_slot": FIXED_TIME,
                    "party_size": party
                },
                availability,
                (
                    f"The table is available for {party} guests on "
                    f"{FIXED_DATE} at {FIXED_TIME}. "
                    "May I have the name for the reservation?"
                )
            )
        )

        turns.append({
            "role": "user",
            "content": f"Please book it under {name}."
        })

        turns.extend(
            tool_turns(
                "make_booking",
                {
                    "guest_label": name,
                    "date": FIXED_DATE,
                    "time_slot": FIXED_TIME,
                    "party_size": party
                },
                booking,
                booking["message"]
            )
        )

        return turns

    # Use the isolated database selected by the outer generator loop.
    return scenario()


def generate_missing_details(dialogue_id, scenario_id, family_index, sample_index, split):
    variants = [
        (
            "A table for 2, please.",
            "Certainly. What date and time would you prefer?"
        ),
        (
            "I'd like a table for 4 on 2026-12-15.",
            "Certainly. What time would you like the reservation?"
        ),
        (
            "Can I book a table for 3 at 18:00?",
            "Of course. What date would you like to book?"
        ),
    ]

    user_text, reply = variants[(family_index + sample_index) % len(variants)]

    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": reply}
    ]


def generate_large_party(dialogue_id, scenario_id, family_index, sample_index, split):
    party = [7, 8, 9, 10, 12, 14, 15][family_index]

    return [
        {
            "role": "user",
            "content": f"I need a reservation for {party} guests."
        },
        {
            "role": "assistant",
            "content": (
                f"Parties of 7 or more at {RESTAURANT_NAME} "
                "require assistance from our human restaurant staff. "
                "I cannot confirm this booking automatically."
            ),
            "handoff": True
        }
    ]


def generate_info(dialogue_id, scenario_id, family_index, sample_index, split, topic):
    result = bookings.get_info(topic, KNOWLEDGE)

    if not result.get("success"):
        raise RuntimeError(f"get_info failed for {topic}: {result}")

    return [
        {"role": "user", "content": f"Could you tell me about {topic}?"},
        *tool_turns(
            "get_info",
            {"topic": topic},
            result,
            result["content"]
        )
    ]


def generate_change_request(dialogue_id, scenario_id, family_index, sample_index, split):
    return [
        {
            "role": "user",
            "content": (
                "I already have a reservation. Can you move it "
                "to another time?"
            )
        },
        {
            "role": "assistant",
            "content": (
                "I cannot modify an existing reservation automatically. "
                "A restaurant staff member needs to assist with this request."
            ),
            "handoff": True
        }
    ]


def generate_out_of_scope(dialogue_id, scenario_id, family_index, sample_index, split):
    requests = [
        "Can you arrange a taxi to pick me up?",
        "Can you book a hotel room for me?",
        "Can you provide medical advice?",
        "Can you arrange transport to another city?",
        "Can you help me purchase a concert ticket?",
        "Can you check my bank account?",
        "Can you book a flight for me?"
    ]

    return [
        {"role": "user", "content": requests[family_index]},
        {
            "role": "assistant",
            "content": (
                "That request is outside the restaurant receptionist's "
                "supported services. Please contact the appropriate service "
                "provider for assistance."
            ),
            "handoff": True
        }
    ]


def generate_unclear(dialogue_id, scenario_id, family_index, sample_index, split):
    return [
        {
            "role": "user",
            "content": "I need help with something at the restaurant."
        },
        {
            "role": "assistant",
            "content": (
                "Certainly. Could you clarify whether you need a reservation, "
                "menu information, opening hours, or restaurant contact details?"
            )
        }
    ]


def generate_cancellation(dialogue_id, scenario_id, family_index, sample_index, split, late=False):
    name = NAMES[(family_index + sample_index + 3) % len(NAMES)]

    def scenario():
        booking = make_booking_fixture(name, party=2)

        user_text = (
            f"Please cancel my reservation, reference "
            f"{booking['booking_id']}, under {name}."
        )

        original_now = bookings.utc_now

        try:
            if late:
                bookings.utc_now = lambda: datetime(
                    2026, 12, 15, 17, 0, tzinfo=timezone.utc
                )

            cancellation = bookings.cancel_booking(
                booking_id=booking["booking_id"],
                guest_label=name,
                knowledge=KNOWLEDGE
            )

        finally:
            bookings.utc_now = original_now

        if late:
            if cancellation.get("success") is not False:
                raise RuntimeError(
                    f"Late cancellation should be blocked: {cancellation}"
                )
        else:
            if not cancellation.get("success"):
                raise RuntimeError(
                    f"Expected cancellation success: {cancellation}"
                )

        turns = [
            {"role": "user", "content": user_text}
        ]

        turns.extend(
            tool_turns(
                "cancel_booking",
                {
                    "booking_id": booking["booking_id"],
                    "guest_label": name
                },
                cancellation,
                cancellation["message"]
            )
        )

        if late:
            turns[-1]["handoff"] = True

        return turns

    # Use the isolated database selected by the outer generator loop.
    return scenario()


def generate_one(intent, family_index, sample_index, scenario_id, temp_root):
    split = (
        "train" if family_index < 5
        else "val" if family_index == 5
        else "test"
    )

    dialogue_id = f"zcb_v2_{scenario_id:05d}"

    if intent == "booking_complete":
        turns = generate_booking(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    elif intent == "missing_booking_details":
        turns = generate_missing_details(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    elif intent == "large_party_handoff":
        turns = generate_large_party(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    elif intent == "menu_information":
        turns = generate_info(
            dialogue_id, scenario_id, family_index, sample_index,
            split, "restaurant menu"
        )

    elif intent == "dish_allergen_information":
        topic = (
            "Za'atar Herb Grilled Chicken allergens"
            if sample_index == 0
            else "Charred Eggplant & Chickpea Bowl allergens"
        )
        turns = generate_info(
            dialogue_id, scenario_id, family_index, sample_index,
            split, topic
        )

    elif intent == "general_allergen_policy":
        turns = generate_info(
            dialogue_id, scenario_id, family_index, sample_index,
            split, "general allergen policy"
        )

    elif intent == "opening_hours":
        turns = generate_info(
            dialogue_id, scenario_id, family_index, sample_index,
            split, "opening hours"
        )

    elif intent == "successful_cancellation":
        turns = generate_cancellation(
            dialogue_id, scenario_id, family_index, sample_index,
            split, late=False
        )

    elif intent == "late_cancellation_handoff":
        turns = generate_cancellation(
            dialogue_id, scenario_id, family_index, sample_index,
            split, late=True
        )

    elif intent == "booking_modification_handoff":
        turns = generate_change_request(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    elif intent == "out_of_scope":
        turns = generate_out_of_scope(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    elif intent == "unclear_request":
        turns = generate_unclear(
            dialogue_id, scenario_id, family_index, sample_index, split
        )

    else:
        raise ValueError(f"Unknown intent: {intent}")

    return new_dialogue(
        dialogue_id,
        scenario_id,
        intent,
        family_index,
        split,
        turns
    )


def write_jsonl(path, rows):
    # Exclusive creation: never overwrite an existing dataset.
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json_text(row) + "\n")


def generate_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Refuse to run if any v2 output already exists.
    protected_outputs = [
        DATA_DIR / "dialogues_v2_train.jsonl",
        DATA_DIR / "dialogues_v2_val.jsonl",
        DATA_DIR / "dialogues_v2_test.jsonl",
        DATA_DIR / "dialogues_v2_handcheck.jsonl",
        DATA_DIR / "dialogues_v2_manifest.json",
    ]

    existing_outputs = [
        str(path) for path in protected_outputs if path.exists()
    ]

    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing v2 outputs: "
            + ", ".join(existing_outputs)
        )

    intents = [
        "booking_complete",
        "missing_booking_details",
        "large_party_handoff",
        "menu_information",
        "dish_allergen_information",
        "general_allergen_policy",
        "opening_hours",
        "successful_cancellation",
        "late_cancellation_handoff",
        "booking_modification_handoff",
        "out_of_scope",
        "unclear_request"
    ]

    all_dialogues = []
    scenario_id = 1

    with tempfile.TemporaryDirectory(prefix="zaitoon_v2_") as temp:
        temp_root = Path(temp)

        for intent in intents:
            for family_index in range(7):
                for sample_index in range(2):
                    # Each dialogue receives its own isolated database.
                    db_path = temp_root / f"scenario_{scenario_id}.db"

                    original_db = bookings.DB_PATH
                    bookings.DB_PATH = db_path

                    try:
                        bookings.init_db()

                        dialogue = generate_one(
                            intent,
                            family_index,
                            sample_index,
                            scenario_id,
                            temp_root
                        )

                    finally:
                        bookings.DB_PATH = original_db

                    all_dialogues.append(dialogue)
                    scenario_id += 1

    # Sort deterministically.
    all_dialogues.sort(key=lambda x: x["scenario_id"])

    split_data = {
        "train": [],
        "val": [],
        "test": []
    }

    for dialogue in all_dialogues:
        split_data[dialogue["split"]].append(dialogue)

    # Verify template-family isolation.
    family_splits = {}

    for dialogue in all_dialogues:
        family = dialogue["template_family_id"]
        split = dialogue["split"]

        family_splits.setdefault(family, set()).add(split)

    leaked_families = {
        family: splits
        for family, splits in family_splits.items()
        if len(splits) != 1
    }

    if leaked_families:
        raise RuntimeError(
            f"Template-family leakage detected: {leaked_families}"
        )

    # Verify every intent occurs in every split.
    coverage = {}

    for split, rows in split_data.items():
        coverage[split] = sorted({
            row["scenario_family"] for row in rows
        })

    for split in ["train", "val", "test"]:
        if len(coverage[split]) != len(intents):
            raise RuntimeError(
                f"Intent coverage incomplete in {split}: {coverage[split]}"
            )

    # Write new files only. Existing datasets remain untouched.
    for split, rows in split_data.items():
        output = DATA_DIR / f"dialogues_v2_{split}.jsonl"
        write_jsonl(output, rows)

    # Human review sample.
    handcheck = all_dialogues[:24]
    write_jsonl(DATA_DIR / "dialogues_v2_handcheck.jsonl", handcheck)

    manifest = {
        "restaurant": RESTAURANT_NAME,
        "generator_version": "v2",
        "random_seed": RANDOM_SEED,
        "total_dialogues": len(all_dialogues),
        "split_counts": {
            split: len(rows)
            for split, rows in split_data.items()
        },
        "intent_coverage": coverage,
        "template_family_count": len(family_splits),
        "template_family_leakage": leaked_families,
        "is_synthetic": True,
        "is_mock_simulation": True,
        "data_origin": (
            "synthetic_generated_from_zaitoon_knowledge_and_booking_engine"
        ),
        "production_database_modified": False
    }

    with (DATA_DIR / "dialogues_v2_manifest.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=" * 90)
    print("ZAITOON DIALOGUE GENERATOR V2")
    print("=" * 90)
    print("Restaurant:", RESTAURANT_NAME)
    print("Total dialogues:", len(all_dialogues))
    print("Template families:", len(family_splits))
    print("Template leakage:", len(leaked_families))

    print("\nSPLIT COUNTS:")
    for split, rows in split_data.items():
        print(f"{split}: {len(rows)}")

    print("\nINTENT COVERAGE:")
    for split, values in coverage.items():
        print(f"{split}: {len(values)} intents")

    print("\nNEW FILES:")
    for split in ["train", "val", "test"]:
        print(DATA_DIR / f"dialogues_v2_{split}.jsonl")

    print(DATA_DIR / "dialogues_v2_handcheck.jsonl")
    print(DATA_DIR / "dialogues_v2_manifest.json")

    print("\nOLD DATASETS MODIFIED: NO")
    print("PRODUCTION DATABASE MODIFIED: NO")


if __name__ == "__main__":
    generate_dataset()
