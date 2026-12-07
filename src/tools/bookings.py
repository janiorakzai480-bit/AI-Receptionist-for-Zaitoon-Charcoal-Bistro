
"""
Booking store and tool implementations for Zaitoon & Charcoal Bistro.
Uses SQLite and the restaurant's actual table inventory and policies.
"""

import json
import os
import re
import sqlite3
import uuid

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "bookings.db"
DB_PATH = Path(os.environ.get("ZCB_DB_PATH", str(DEFAULT_DB_PATH))).expanduser()


def utc_now():
    return datetime.now(timezone.utc)


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db():
    """
    Create the original bookings table if necessary.
    Migrate old databases without deleting or rewriting existing records.
    """
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            id TEXT PRIMARY KEY,
            guest_label TEXT NOT NULL,
            party_size INTEGER NOT NULL,
            time_slot TEXT NOT NULL,
            date TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'confirmed',
            created_at TEXT NOT NULL,
            notes TEXT
        )
    """)

    columns = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(bookings)").fetchall()
    }

    if "table_id" not in columns:
        conn.execute("ALTER TABLE bookings ADD COLUMN table_id TEXT")

    if "end_time" not in columns:
        conn.execute("ALTER TABLE bookings ADD COLUMN end_time TEXT")

    conn.commit()
    conn.close()


def _parse_date(date_str: str) -> Optional[str]:
    if not isinstance(date_str, str):
        return None

    date_str = date_str.strip()

    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(date_str, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass

    return None


def _parse_time(time_str: str) -> Optional[datetime]:
    try:
        return datetime.strptime(time_str, "%H:%M")
    except (ValueError, TypeError):
        return None


def _get_schedule(knowledge):
    return knowledge.get("opening_hours", {}) if knowledge else {}


def _get_day_slots(date_str, knowledge):
    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    day = date_obj.strftime("%A").lower()

    schedule = _get_schedule(knowledge)
    details = schedule.get(day)

    if not details or details.get("status") != "open":
        return day, []

    return day, details.get("time_slots", [])


def _get_inventory(knowledge):
    if not knowledge:
        return []

    return knowledge.get("tables", {}).get("inventory", [])


def _get_duration(knowledge):
    if not knowledge:
        return 90

    return int(
        knowledge.get("tables", {})
        .get("booking_rules", {})
        .get("duration_minutes", 90)
    )


def _get_candidate_tables(party_size, knowledge):
    """
    Return suitable tables in the restaurant's required preference order.
    """
    inventory = _get_inventory(knowledge)

    if party_size < 1 or party_size > 6:
        return []

    allocation = (
        knowledge.get("tables", {}).get("allocation_rules", {})
        if knowledge else {}
    )

    seat_mapping = allocation.get("party_size_to_table_seats", {})

    if party_size <= 2:
        required_seats = seat_mapping.get("1_to_2_guests", 2)
        preferred_areas = allocation.get(
            "area_preference_order", {}
        ).get("2_seat", ["Main Dining", "Patio"])

    elif party_size <= 4:
        required_seats = seat_mapping.get("3_to_4_guests", 4)
        preferred_areas = allocation.get(
            "area_preference_order", {}
        ).get("4_seat", ["Main Dining", "Charcoal Counter"])

    else:
        required_seats = seat_mapping.get("5_to_6_guests", 6)
        preferred_areas = allocation.get(
            "area_preference_order", {}
        ).get("6_seat", ["Family Booth"])

    candidates = [
        table for table in inventory
        if table.get("seats") == required_seats
        and table.get("min_guests", 1) <= party_size
        and table.get("max_guests", table.get("seats", 0)) >= party_size
    ]

    candidates.sort(
        key=lambda table: (
            preferred_areas.index(table["area"])
            if table["area"] in preferred_areas
            else len(preferred_areas),
            table["table_id"]
        )
    )

    return candidates


def _booking_interval(date_str, time_str, end_time=None, duration=90):
    start = datetime.strptime(
        f"{date_str} {time_str}", "%Y-%m-%d %H:%M"
    )

    if end_time:
        end = datetime.strptime(
            f"{date_str} {end_time}", "%Y-%m-%d %H:%M"
        )

        if end <= start:
            end += timedelta(days=1)
    else:
        end = start + timedelta(minutes=duration)

    return start, end


def _intervals_overlap(start_a, end_a, start_b, end_b):
    return start_a < end_b and start_b < end_a


def _availability_in_connection(
    conn,
    normalized_date,
    time_slot,
    party_size,
    knowledge
):
    if party_size >= 7:
        return {
            "success": False,
            "available": False,
            "handoff": True,
            "error": "large_party_handoff",
            "message": (
                "Parties of 7 or more require assistance from "
                "a human restaurant staff member."
            )
        }

    if party_size < 1:
        return {
            "success": False,
            "available": False,
            "error": "invalid_party_size",
            "message": "Party size must be at least 1."
        }

    day, allowed_slots = _get_day_slots(normalized_date, knowledge)

    if time_slot not in allowed_slots:
        return {
            "success": False,
            "available": False,
            "error": "invalid_time_slot",
            "message": (
                f"{time_slot} is not a valid booking slot for {day}. "
                f"Available slots: {', '.join(allowed_slots) or 'None'}."
            )
        }

    requested_start = _parse_time(time_slot)

    if requested_start is None:
        return {
            "success": False,
            "available": False,
            "error": "invalid_time",
            "message": "Invalid time format. Use HH:MM."
        }

    duration = _get_duration(knowledge)

    requested_start_dt, requested_end_dt = _booking_interval(
        normalized_date, time_slot, duration=duration
    )

    candidates = _get_candidate_tables(party_size, knowledge)

    if not candidates:
        return {
            "success": False,
            "available": False,
            "error": "no_suitable_table",
            "message": "No suitable table exists for this party size."
        }

    existing = conn.execute("""
        SELECT id, party_size, time_slot, date, status,
               table_id, end_time
        FROM bookings
        WHERE date = ?
          AND status = 'confirmed'
    """, (normalized_date,)).fetchall()

    blocked_tables = set()
    legacy_conflict = False

    for booking in existing:
        try:
            old_start, old_end = _booking_interval(
                booking["date"],
                booking["time_slot"],
                booking["end_time"],
                duration
            )
        except (ValueError, TypeError):
            # Conservatively treat malformed active legacy records
            # as conflicts for the requested date.
            legacy_conflict = True
            continue

        if _intervals_overlap(
            requested_start_dt,
            requested_end_dt,
            old_start,
            old_end
        ):
            if booking["table_id"]:
                blocked_tables.add(booking["table_id"])
            else:
                # An old booking without a table assignment cannot
                # safely be assumed to occupy no table.
                legacy_conflict = True

    if legacy_conflict:
        return {
            "success": True,
            "available": False,
            "date": normalized_date,
            "time_slot": time_slot,
            "party_size": party_size,
            "message": (
                "An existing legacy booking overlaps this time and "
                "does not have a verified table assignment. "
                "Please ask staff to verify availability."
            ),
            "handoff": True,
            "error": "legacy_booking_conflict"
        }

    for table in candidates:
        if table["table_id"] not in blocked_tables:
            return {
                "success": True,
                "available": True,
                "date": normalized_date,
                "time_slot": time_slot,
                "end_time": requested_end_dt.strftime("%H:%M"),
                "party_size": party_size,
                "table_id": table["table_id"],
                "table_area": table["area"],
                "table_seats": table["seats"],
                "duration_minutes": duration,
                "message": (
                    f"Table {table['table_id']} in {table['area']} "
                    f"is available for {party_size} guests on "
                    f"{normalized_date} at {time_slot}."
                )
            }

    return {
        "success": True,
        "available": False,
        "date": normalized_date,
        "time_slot": time_slot,
        "party_size": party_size,
        "message": (
            f"No suitable table is available for {party_size} "
            f"guests on {normalized_date} at {time_slot}."
        )
    }


def check_availability(
    date: str,
    time_slot: str,
    party_size: int,
    knowledge: Optional[Dict] = None,
) -> Dict[str, Any]:

    init_db()

    normalized_date = _parse_date(date)

    if not normalized_date:
        return {
            "success": False,
            "available": False,
            "error": "invalid_date",
            "message": "Invalid date. Please use YYYY-MM-DD."
        }

    if not knowledge:
        return {
            "success": False,
            "available": False,
            "error": "missing_knowledge",
            "handoff": True,
            "message": "Restaurant knowledge is unavailable."
        }

    conn = get_connection()

    try:
        return _availability_in_connection(
            conn,
            normalized_date,
            time_slot,
            int(party_size),
            knowledge
        )
    finally:
        conn.close()


def make_booking(
    guest_label: str,
    date: str,
    time_slot: str,
    party_size: int,
    notes: str = "",
    knowledge: Optional[Dict] = None,
) -> Dict[str, Any]:

    init_db()

    if not guest_label or not guest_label.strip():
        return {
            "success": False,
            "error": "missing_guest_name",
            "message": "A guest name is required."
        }

    normalized_date = _parse_date(date)

    if not normalized_date:
        return {
            "success": False,
            "error": "invalid_date",
            "message": "Invalid date. Please use YYYY-MM-DD."
        }

    if not knowledge:
        return {
            "success": False,
            "error": "missing_knowledge",
            "handoff": True,
            "message": "Restaurant knowledge is unavailable."
        }

    conn = get_connection()

    try:
        # Lock the database before checking and inserting.
        # This reduces the risk of two simultaneous bookings
        # receiving the same table.
        conn.execute("BEGIN IMMEDIATE")

        availability = _availability_in_connection(
            conn,
            normalized_date,
            time_slot,
            int(party_size),
            knowledge
        )

        if not availability.get("success") or not availability.get("available"):
            conn.rollback()
            return {
                "success": False,
                "booking_id": None,
                "message": availability.get(
                    "message", "Booking could not be completed."
                ),
                "error": availability.get("error", "not_available"),
                "handoff": availability.get("handoff", False)
            }

        booking_id = str(uuid.uuid4())[:8].upper()
        created_at = utc_now().isoformat()
        table_id = availability["table_id"]
        end_time = availability["end_time"]

        conn.execute("""
            INSERT INTO bookings (
                id, guest_label, party_size, time_slot, date,
                status, created_at, notes, table_id, end_time
            )
            VALUES (?, ?, ?, ?, ?, 'confirmed', ?, ?, ?, ?)
        """, (
            booking_id,
            guest_label.strip(),
            int(party_size),
            time_slot,
            normalized_date,
            created_at,
            notes or "",
            table_id,
            end_time
        ))

        conn.commit()

        return {
            "success": True,
            "booking_id": booking_id,
            "guest_label": guest_label.strip(),
            "date": normalized_date,
            "time_slot": time_slot,
            "end_time": end_time,
            "party_size": int(party_size),
            "table_id": table_id,
            "table_area": availability["table_area"],
            "status": "confirmed",
            "message": (
                f"Booking confirmed. Reference: {booking_id}. "
                f"{party_size} guests on {normalized_date} at "
                f"{time_slot}. Table: {table_id}."
            )
        }

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def cancel_booking(
    booking_id: str,
    guest_label: Optional[str] = None,
    knowledge: Optional[Dict] = None
) -> Dict[str, Any]:

    init_db()

    if not booking_id:
        return {
            "success": False,
            "error": "missing_booking_id",
            "message": "Booking reference is required."
        }

    conn = get_connection()

    try:
        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute(
            "SELECT * FROM bookings WHERE id = ?",
            (booking_id.strip().upper(),)
        ).fetchone()

        if not row:
            conn.rollback()
            return {
                "success": False,
                "error": "not_found",
                "message": f"No booking found with reference {booking_id}."
            }

        if guest_label and (
            row["guest_label"].strip().lower()
            != guest_label.strip().lower()
        ):
            conn.rollback()
            return {
                "success": False,
                "error": "name_mismatch",
                "message": "Guest name does not match the booking record."
            }

        if row["status"] == "cancelled":
            conn.rollback()
            return {
                "success": False,
                "error": "already_cancelled",
                "message": f"Booking {booking_id.upper()} is already cancelled."
            }

        if row["status"] != "confirmed":
            conn.rollback()
            return {
                "success": False,
                "error": "invalid_booking_status",
                "message": "This booking cannot be automatically cancelled."
            }

        timezone_name = (
            knowledge.get("policies", {}).get("timezone", "UTC")
            if knowledge else "UTC"
        )

        if timezone_name != "UTC":
            conn.rollback()
            return {
                "success": False,
                "error": "unsupported_timezone",
                "handoff": True,
                "message": "Cancellation requires staff verification."
            }

        reservation_dt = datetime.strptime(
            f"{row['date']} {row['time_slot']}",
            "%Y-%m-%d %H:%M"
        ).replace(tzinfo=timezone.utc)

        now = utc_now()
        hours_until = (
            reservation_dt - now
        ).total_seconds() / 3600

        notice_hours = (
            knowledge.get("policies", {}).get(
                "free_cancellation_min_notice_hours", 2
            )
            if knowledge else 2
        )

        if hours_until < float(notice_hours):
            conn.rollback()
            return {
                "success": False,
                "booking_id": booking_id.upper(),
                "error": "late_cancellation",
                "handoff": True,
                "booking_status": "confirmed",
                "hours_until_reservation": round(hours_until, 2),
                "message": (
                    f"This reservation is less than {notice_hours} "
                    "hours away. Under restaurant policy, it cannot "
                    "be automatically cancelled. The booking remains "
                    "active until restaurant staff handles the request."
                )
            }

        conn.execute(
            "UPDATE bookings SET status = 'cancelled' WHERE id = ?",
            (booking_id.strip().upper(),)
        )

        conn.commit()

        return {
            "success": True,
            "booking_id": booking_id.strip().upper(),
            "booking_status": "cancelled",
            "message": (
                f"Booking {booking_id.upper()} has been cancelled "
                "successfully."
            )
        }

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def get_info(topic: str, knowledge: Dict) -> Dict[str, Any]:
    topic_lower = topic.lower().strip()

    # Collect actual menu items from restaurant knowledge.
    menu = knowledge.get("menu", {})
    all_items = []

    for category in ["starters", "mains", "sides", "desserts", "drinks"]:
        all_items.extend(menu.get(category, []))

    # Identify a dish mentioned in the query.
    # Supports meaningful partial dish names while avoiding vague matches.
    def normalize_dish_text(text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\\s]", " ", text)
        return " ".join(text.split())

    normalized_query = normalize_dish_text(topic_lower)
    query_tokens = set(normalized_query.split())

    matched = None
    best_match = None
    best_score = 0.0

    for item in all_items:
        normalized_name = normalize_dish_text(item.get("name", ""))
        name_tokens = {
            token for token in normalized_name.split()
            if len(token) > 2
        }

        if not name_tokens:
            continue

        # Prefer an exact full-name occurrence.
        if normalized_name and normalized_name in normalized_query:
            matched = item
            break

        overlap = query_tokens.intersection(name_tokens)
        score = len(overlap) / len(name_tokens)

        # Require at least two meaningful matching words.
        if len(overlap) >= 2 and score > best_score:
            best_score = score
            best_match = item

    if matched is None and best_score >= 0.5:
        matched = best_match

    # Identify allergen intent BEFORE ordinary dish matching.
    allergen_intent = any(
        keyword in topic_lower
        for keyword in [
            "allergen", "allergy", "allergies",
            "nut", "dairy", "gluten", "shellfish",
            "dietary", "sesame", "soy",
            "peanut", "cross-contamination",
            "cross contamination"
        ]
    )

    # Allergen query: return dish-specific facts AND safety policy.
    if allergen_intent:
        policy = knowledge.get("allergen_policy", {})

        lines = []

        if matched:
            allergens = matched.get(
                "allergens",
                matched.get("listed_allergens", [])
            )

            lines.append(f"Dish: {matched.get('name')}")
            lines.append(
                "Documented listed allergens: "
                + (", ".join(allergens) if allergens else "None listed")
            )
            lines.append(
                "Ingredients: "
                + str(matched.get("ingredients", []))
            )
            lines.append("")

        lines.append("RESTAURANT ALLERGEN POLICY")
        lines.append(policy.get("statement", ""))
        lines.append(
            "Documented allergens: "
            + ", ".join(policy.get("documented_allergens", []))
        )
        lines.append(
            "Cross-contamination status: "
            + str(policy.get("cross_contamination_status", "unverified"))
        )
        lines.append(policy.get("notes", ""))

        return {
            "success": True,
            "topic": "allergens",
            "content": "\n".join(line for line in lines if line is not None),
            "dish_id": matched.get("id") if matched else None,
            "handoff_triggers": policy.get("handoff_triggers", []),
            "message": (
                "Allergen information retrieved. "
                "Listed allergens do not establish complete allergen safety. "
                "Specific safety guarantees require staff verification."
            )
        }

    # Opening hours
    if any(k in topic_lower for k in ["hour", "open", "close", "time", "when"]):
        hours = knowledge.get("opening_hours", {})
        lines = []

        for day in [
            "monday", "tuesday", "wednesday", "thursday",
            "friday", "saturday", "sunday"
        ]:
            if day in hours:
                h = hours[day]
                lines.append(
                    f"{day.capitalize()}: {h['open']} – {h['close']}"
                )
                lines.append(
                    f"  Booking slots: {', '.join(h.get('time_slots', []))}"
                )

        return {
            "success": True,
            "topic": "opening_hours",
            "content": "\n".join(lines),
            "message": "Opening hours retrieved from Zaitoon knowledge."
        }

    # Contact and address
    if any(k in topic_lower for k in [
        "address", "location", "where", "phone", "contact", "email"
    ]):
        r = knowledge.get("restaurant", {})

        content = (
            f"Name: {r.get('name')}\n"
            f"Address: {r.get('address')}\n"
            f"Phone: {r.get('phone')}\n"
            f"Email: {r.get('email')}"
        )

        return {
            "success": True,
            "topic": "contact",
            "content": content,
            "message": "Restaurant contact information retrieved."
        }

    # Table inventory
    if any(k in topic_lower for k in [
        "table", "capacity", "party", "size", "seat"
    ]):
        tables = knowledge.get("tables", {})
        lines = [
            f"Total tables: {tables.get('total_tables')}",
            f"Total seating capacity: {tables.get('total_capacity')}"
        ]

        for table in tables.get("table_types", []):
            lines.append(
                f"- {table['size']}-seat tables: {table['count']}"
            )

        rules = tables.get("booking_rules", {})
        lines.append(
            f"Maximum automated party size: {rules.get('max_party_size')}"
        )
        lines.append(
            f"Seating duration: {rules.get('duration_minutes')} minutes"
        )
        lines.append("Parties of 7 or more require human assistance.")

        return {
            "success": True,
            "topic": "tables",
            "content": "\n".join(lines),
            "message": "Table inventory and allocation information retrieved."
        }

    # Specific dish details
    if matched:
        price = matched.get("price", matched.get("price_usd", "Not listed"))
        allergens = matched.get(
            "allergens",
            matched.get("listed_allergens", [])
        )

        content = (
            f"{matched['name']} – ${price}\n"
            f"Ingredients: {matched.get('ingredients', [])}\n"
            f"Description: {matched.get('description', '')}\n"
            f"Allergens: {', '.join(allergens) if allergens else 'None listed'}\n"
            f"Vegetarian: {matched.get('vegetarian', False)}\n"
            f"Vegan: {matched.get('vegan', False)}"
        )

        return {
            "success": True,
            "topic": "dish",
            "content": content,
            "dish_id": matched.get("id"),
            "message": "Dish details retrieved from the restaurant knowledge file."
        }

    # Full menu
    if any(k in topic_lower for k in ["menu", "dish", "food", "eat", "order"]):
        lines = []

        for category in ["starters", "mains", "sides", "desserts", "drinks"]:
            items = menu.get(category, [])

            if items:
                lines.append(f"\n{category.upper()}:")

                for item in items:
                    price = item.get(
                        "price", item.get("price_usd", "Not listed")
                    )
                    lines.append(f"  {item['name']} – ${price}")

        return {
            "success": True,
            "topic": "menu",
            "content": "\n".join(lines).strip(),
            "message": "Menu retrieved from Zaitoon knowledge."
        }

    # Cancellation and general policies
    if any(k in topic_lower for k in [
        "policy", "cancel", "reservation", "late arrival", "grace"
    ]):
        policies = knowledge.get("policies", {})
        lines = []

        for key, value in policies.items():
            lines.append(f"{key.replace('_', ' ').title()}: {value}")

        return {
            "success": True,
            "topic": "policies",
            "content": "\n".join(lines),
            "message": "Restaurant policies retrieved."
        }

    return {
        "success": False,
        "topic": topic,
        "content": None,
        "message": (
            f"I do not have verified information about '{topic}'. "
            "Please ask restaurant staff."
        ),
        "error": "unknown_topic",
        "handoff": True
    }


def list_bookings(limit: int = 20) -> List[Dict]:
    init_db()

    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT * FROM bookings
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


TOOL_SCHEMAS = [
    {
        "name": "check_availability",
        "description": (
            "Check actual Zaitoon table availability. "
            "Automated party size is 1-6. Parties of 7 or more "
            "require human handoff."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Date in YYYY-MM-DD format"
                },
                "time_slot": {
                    "type": "string",
                    "description": "A valid time slot for the requested weekday"
                },
                "party_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6
                }
            },
            "required": ["date", "time_slot", "party_size"]
        }
    },
    {
        "name": "make_booking",
        "description": (
            "Create a confirmed reservation only after the "
            "availability check succeeds."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "guest_label": {"type": "string"},
                "date": {"type": "string"},
                "time_slot": {"type": "string"},
                "party_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6
                },
                "notes": {"type": "string"}
            },
            "required": [
                "guest_label", "date", "time_slot", "party_size"
            ]
        }
    },
    {
        "name": "cancel_booking",
        "description": (
            "Cancel a reservation only when at least two hours "
            "remain before its start time. Late cancellations "
            "must be handed to restaurant staff."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "booking_id": {"type": "string"},
                "guest_label": {"type": "string"}
            },
            "required": ["booking_id"]
        }
    },
    {
        "name": "get_info",
        "description": (
            "Retrieve verified Zaitoon information: menu, hours, "
            "allergens, policies, tables and contact details."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"}
            },
            "required": ["topic"]
        }
    }
]


def execute_tool(name: str, arguments: Dict, knowledge: Dict) -> Dict[str, Any]:
    try:
        if name == "check_availability":
            return check_availability(
                arguments.get("date", ""),
                arguments.get("time_slot", ""),
                int(arguments.get("party_size", 0)),
                knowledge
            )

        if name == "make_booking":
            return make_booking(
                arguments.get("guest_label", ""),
                arguments.get("date", ""),
                arguments.get("time_slot", ""),
                int(arguments.get("party_size", 0)),
                arguments.get("notes", ""),
                knowledge
            )

        if name == "cancel_booking":
            return cancel_booking(
                arguments.get("booking_id", ""),
                arguments.get("guest_label"),
                knowledge
            )

        if name == "get_info":
            return get_info(arguments.get("topic", ""), knowledge)

        return {
            "success": False,
            "message": f"Unknown tool: {name}",
            "error": "unknown_tool",
            "handoff": True
        }

    except Exception as exc:
        return {
            "success": False,
            "message": f"Tool error: {str(exc)}",
            "error": "exception",
            "handoff": True
        }


if __name__ == "__main__":
    init_db()
    print("Zaitoon bookings database initialized at", DB_PATH)
    print(json.dumps(TOOL_SCHEMAS, indent=2))
