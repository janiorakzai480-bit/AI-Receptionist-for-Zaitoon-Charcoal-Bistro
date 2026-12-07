"""
Zaitoon & Charcoal Bistro receptionist.
Uses verified booking tools and explicit human-handoff safeguards.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.tools.bookings import execute_tool, init_db, TOOL_SCHEMAS
from src.app.system_prompt import SYSTEM_PROMPT, KNOWLEDGE, build_messages

init_db()

ALLOWED_TOOLS = {
    schema["name"] for schema in TOOL_SCHEMAS
}


def _build_runtime_messages(history, latest_tool_result=None):
    """
    Build clean conversational messages for live model generation.

    Excludes raw tool-call records and old raw tool outputs.
    Keeps user messages and final assistant replies.
    Adds the current tool result as trusted context when supplied.
    """
    clean_history = []

    for turn in history:
        role = turn.get("role")

        if role == "user":
            clean_history.append(turn)

        elif role == "assistant" and not turn.get("tool_calls"):
            if turn.get("content"):
                clean_history.append(turn)

    messages = build_messages(clean_history)

    if latest_tool_result is not None:
        messages.append({
            "role": "user",
            "content": (
                "[TRUSTED APPLICATION TOOL RESULT — NOT A GUEST MESSAGE]\n"
                + json.dumps(latest_tool_result, ensure_ascii=False)
                + "\nUse this result as factual context. Do not contradict it."
            )
        })

    return messages



def parse_tool_call(text: str) -> Optional[Dict]:
    """Extract one valid JSON tool-call object from model output."""
    if not text:
        return None

    decoder = json.JSONDecoder()

    # Try the entire response first.
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    # Then scan for a JSON object embedded in the response.
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
            if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                return obj
        except json.JSONDecodeError:
            continue

    return None



def needs_handoff(
    user_text: str,
    tool_result: Optional[Dict] = None
) -> bool:
    """Apply conservative Zaitoon policy and allergen-safety handoff rules."""

    lower = (user_text or "").lower()
    normalized = re.sub(r"[-_]+", " ", lower)


    # Explicit requests outside restaurant receptionist services.
    out_of_scope_patterns = [
        r"\btaxi\b", r"\bcab\b",
        r"\bhotel\b", r"\baccommodation\b",
        r"\bmedical advice\b", r"\bmedical\b",
        r"\bdiagnos\w*\b", r"\bsymptoms\b",
        r"\btransport to another city\b", r"\bintercity\b",
        r"\bcar service\b",
        r"\bconcert tickets?\b", r"\bmusic concert\b",
        r"\bbank account\b", r"\btransfer money\b",
        r"\bpassport renewal\b", r"\bairline ticket\b",
        r"\bflight\b"
    ]

    if any(re.search(pattern, normalized) for pattern in out_of_scope_patterns):
        return True

    # Existing reservation modification requests require staff.
    modification_patterns = [
        r"\bchange\b.*\b(reservation|booking|table|time)\b",
        r"\b(move|reschedul\w*|adjust|modify|update)\b.*\b(reservation|booking|table|time)\b",
        r"\b(reservation|booking|table)\b.*\b(change|reschedul\w*|modify|update)\b",
        r"\bnew dining time\b",
        r"\bdifferent time slot\b",
        r"\bdifferent time\b.*\bbooking\b",
        r"\bmodify my reservation\b"
    ]

    if any(re.search(pattern, normalized) for pattern in modification_patterns):
        return True

    out_of_scope_keywords = [
        "delivery", "deliver food", "takeaway", "take out",
        "job application", "hiring", "career",
        "supplier", "wedding catering", "hotel booking",
        "private dining room", "weather forecast"
    ]

    if any(term in lower for term in out_of_scope_keywords):
        return True

    # Any cross-contamination question requires staff verification.
    if "cross contamination" in normalized:
        return True

    # Never promise complete allergen safety or an allergen-free meal.
    allergen_safety_phrases = [
        "allergen free",
        "allergy safe",
        "allergen safe",
        "zero allergen",
        "no allergen risk",
        "completely safe",
        "totally safe",
        "100 percent safe",
        "100% safe"
    ]

    if any(phrase in normalized for phrase in allergen_safety_phrases):
        return True

    if (
        ("guarantee" in lower or "promise" in lower)
        and any(word in lower for word in [
            "safe", "allergen", "allergy", "contamination"
        ])
    ):
        return True

    # These allergens are not in the restaurant's documented list.
    undocumented_allergen_terms = [
        "peanut", "groundnut", "shellfish", "shrimp",
        "prawn", "crab", "lobster", "fish allergy",
        "mustard allergy", "celery allergy",
        "sulphite", "sulfite", "mollusc",
        "mollusk", "lupin", "lupine"
    ]

    allergy_context = any(term in lower for term in [
        "allergy", "allergic", "allergen",
        "intolerance", "react to", "reaction to"
    ])

    if allergy_context and any(
        term in lower for term in undocumented_allergen_terms
    ):
        return True

    if tool_result:
        if tool_result.get("handoff"):
            return True

        if tool_result.get("error") in {
            "tool_error",
            "database_error",
            "database_unavailable",
            "internal_error",
            "late_cancellation",
            "large_party_handoff"
        }:
            return True

    return False


def _recent_user_text(history: List[Dict], current_text: str) -> str:
    """Combine recent user turns to support incomplete booking follow-ups."""
    previous = [
        turn.get("content", "")
        for turn in history[-8:]
        if turn.get("role") == "user"
    ]

    combined = " ".join(previous + [current_text])
    return combined.strip()


def _extract_booking_details(text: str) -> Dict[str, Any]:
    """Extract only explicitly supplied booking details."""
    lower = text.lower()

    party_match = re.search(
        r"(?:party\s+of|table\s+for|booking\s+for|reservation\s+for|for)\s*(\d+)\s*(?:guests?|people|persons?)?",
        lower
    )

    if not party_match:
        party_match = re.search(
            r"\b(\d+)\s*(?:guests?|people|persons?)\b",
            lower
        )

    date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    time_match = re.search(r"\b(\d{1,2}:\d{2})\b", text)

    name_match = re.search(
        r"\b(?:under the name|under|name is|my name is)\s+"
        r"([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2})",
        text,
        re.I
    )

    return {
        "party_size": int(party_match.group(1)) if party_match else None,
        "date": date_match.group(1) if date_match else None,
        "time_slot": time_match.group(1) if time_match else None,
        "guest_label": name_match.group(1).strip() if name_match else None,
    }


class Receptionist:

    def __init__(
        self,
        model=None,
        tokenizer=None,
        use_baseline: bool = True
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.use_baseline = use_baseline or (model is None)
        self.history: List[Dict] = []
        self.pending_booking: Optional[str] = None
        self.model_version = (
            "baseline-rules-zaitoon-v2"
            if self.use_baseline
            else "finetuned-lora-zaitoon"
        )

    def reset(self):
        self.history = []
        self.pending_booking = None

    def _baseline_reply(
        self,
        user_text: str
    ) -> Tuple[str, Optional[Dict], bool]:

        lower = user_text.lower()

        # -------------------------------------------------
        # CANCEL
        # -------------------------------------------------
        cancel_intent = any(
            word in lower
            for word in ["cancel", "cancellation"]
        )

        if cancel_intent:
            id_match = re.search(
                r"\b([A-F0-9]{8})\b",
                user_text,
                re.I
            )

            if not id_match:
                return (
                    "I can help with a cancellation. Please provide your "
                    "8-character booking reference.",
                    None,
                    False
                )

            booking_id = id_match.group(1).upper()

            try:
                result = execute_tool(
                    "cancel_booking",
                    {"booking_id": booking_id},
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I cannot safely process this cancellation right now. "
                    "A human staff member needs to assist you.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            handoff = needs_handoff(user_text, result)

            if result.get("error") == "late_cancellation":
                return (
                    result.get("message", "Please contact restaurant staff."),
                    result,
                    True
                )

            if not result.get("success"):
                return (
                    result.get("message", "I could not complete the cancellation."),
                    result,
                    handoff
                )

            return result.get("message", "Cancellation completed."), result, False

        # -------------------------------------------------
        # BOOKING
        # -------------------------------------------------
        # Explicit safety/out-of-scope handoff before normal processing.
        if needs_handoff(user_text):
            self.pending_booking = None
            return (
                "This request needs assistance from a human restaurant "
                "staff member. I cannot safely confirm it automatically.",
                {"success": False, "handoff": True, "error": "policy_handoff"},
                True
            )

        booking_intent = any(
            word in lower
            for word in [
                "book", "booking", "reservation",
                "reserve a table", "table for"
            ]
        ) or self.pending_booking is not None

        if booking_intent:
            # Only combine the current message with the explicitly pending
            # booking. Never reuse arbitrary older conversation turns.
            context_text = (
                (self.pending_booking + " " if self.pending_booking else "")
                + user_text
            )
            details = _extract_booking_details(context_text)

            party = details["party_size"]
            date = details["date"]
            slot = details["time_slot"]
            guest = details["guest_label"]

            if party is not None and party >= 7:
                self.pending_booking = None
                return (
                    "Parties of 7 or more require assistance from our "
                    "human restaurant staff. I cannot confirm this booking automatically.",
                    {
                        "success": False,
                        "handoff": True,
                        "error": "large_party_handoff"
                    },
                    True
                )

            if party is not None and party < 1:
                return (
                    "Please provide a valid party size of at least one guest.",
                    None,
                    False
                )

            missing = []

            if party is None:
                missing.append("number of guests")
            if date is None:
                missing.append("date in YYYY-MM-DD format")
            if slot is None:
                missing.append("preferred time")

            if missing:
                self.pending_booking = context_text
                return (
                    "I'd be happy to help with your reservation. Please provide "
                    + ", ".join(missing) + ".",
                    None,
                    False
                )

            try:
                availability = execute_tool(
                    "check_availability",
                    {
                        "date": date,
                        "time_slot": slot,
                        "party_size": party
                    },
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I cannot check availability right now. A human staff "
                    "member needs to assist you.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            if availability.get("handoff"):
                return (
                    availability.get("message", "Please speak with our staff."),
                    availability,
                    True
                )

            if not availability.get("available"):
                self.pending_booking = None
                return (
                    availability.get("message", "That time is not available."),
                    availability,
                    False
                )

            if not guest:
                self.pending_booking = context_text
                return (
                    f"We have a table available for {party} guests on "
                    f"{date} at {slot}. What name should I put the booking under?",
                    availability,
                    False
                )

            try:
                result = execute_tool(
                    "make_booking",
                    {
                        "guest_label": guest,
                        "date": date,
                        "time_slot": slot,
                        "party_size": party
                    },
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I could not complete the booking safely. Please let "
                    "a human staff member assist you.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            self.pending_booking = None

            if result.get("success") is True:
                return result.get("message", "Booking confirmed."), result, False

            return (
                result.get("message", "The booking was not confirmed."),
                result,
                needs_handoff(user_text, result)
            )

        # -------------------------------------------------
        # HOURS
        # -------------------------------------------------
        if any(k in lower for k in [
            "opening hours", "what time", "open", "close",
            "closing time", "business hours"
        ]):
            try:
                result = execute_tool(
                    "get_info",
                    {"topic": "opening hours"},
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I cannot retrieve the opening hours right now. "
                    "Please contact restaurant staff.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            return (
                result.get("content") or result.get("message", ""),
                result,
                needs_handoff(user_text, result)
            )

        # -------------------------------------------------
        # MENU, INGREDIENTS AND ALLERGENS
        # -------------------------------------------------
        all_dishes = []

        for category in KNOWLEDGE.get("menu", {}).values():
            if isinstance(category, list):
                all_dishes.extend(category)

        matched_dish = None

        for dish in all_dishes:
            dish_name = dish.get("name", "")
            if dish_name and dish_name.lower() in lower:
                matched_dish = dish
                break

        info_keywords = [
            "menu", "dish", "food", "allergen", "allergy",
            "nut", "dairy", "gluten", "sesame", "soy",
            "egg", "ingredient", "contain", "price",
            "how much", "vegan", "vegetarian"
        ]

        if matched_dish or any(k in lower for k in info_keywords):
            topic = matched_dish["name"] if matched_dish else user_text

            try:
                result = execute_tool(
                    "get_info",
                    {"topic": topic},
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I cannot verify that information right now. "
                    "Please speak with a human staff member.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            handoff = needs_handoff(user_text, result)

            if handoff:
                return (
                    result.get("message") or result.get("content") or
                    "This question needs assistance from a human staff member.",
                    result,
                    True
                )

            content = result.get("content") or result.get("message")

            if not content:
                return (
                    "I could not verify that information. Let me refer "
                    "your question to restaurant staff.",
                    result,
                    True
                )

            return content, result, False

        # -------------------------------------------------
        # CONTACT AND ADDRESS
        # -------------------------------------------------
        if any(k in lower for k in [
            "address", "location", "phone", "contact", "email"
        ]):
            try:
                result = execute_tool(
                    "get_info",
                    {"topic": "address contact details"},
                    KNOWLEDGE
                )
            except Exception:
                return (
                    "I cannot retrieve the contact details right now. "
                    "Please contact restaurant staff.",
                    {"success": False, "error": "tool_error", "handoff": True},
                    True
                )

            return (
                result.get("content") or result.get("message", ""),
                result,
                needs_handoff(user_text, result)
            )

        # -------------------------------------------------
        # DEFAULT
        # -------------------------------------------------
        return (
            "Welcome to Zaitoon & Charcoal Bistro. I can assist with "
            "reservations, menu and allergen information, opening hours, "
            "and restaurant policies. What would you like help with?",
            None,
            False
        )

    def _generate_with_model(self, messages: List[Dict]) -> str:
        """Generate with the model's native chat template when available."""

        if self.model is None or self.tokenizer is None:
            return ""

        try:
            if hasattr(self.tokenizer, "apply_chat_template"):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                )
            else:
                inputs = self.tokenizer(
                    "\n".join(
                        f"{m['role']}: {m['content']}" for m in messages
                    ),
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                )

            if hasattr(self.model, "device"):
                inputs = {
                    key: value.to(self.model.device)
                    for key, value in inputs.items()
                }

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

            generated = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            return generated.strip()

        except Exception:
            return ""

    def chat(self, user_text: str) -> Dict[str, Any]:
        """Process one guest message."""

        self.history.append({
            "role": "user",
            "content": user_text
        })

        tool_result = None
        handoff = False
        reply = ""

        # APPLICATION-LEVEL SIMPLE GREETING HANDLER
        greeting_pattern = (
            r"^(?:hi|hello|hey|good morning|good afternoon|good evening)"
            r"(?:\\s+there)?[!,.\\s]*"
            r"(?:how are you(?: doing)?|how's it going|what's up)?"
            r"[!?.\\s]*$"
        )

        greeting_match = (
            not self.use_baseline
            and bool(re.fullmatch(greeting_pattern, user_text.strip().lower()))
        )

        if greeting_match:
            reply = (
                "Hello! I'm doing well, thank you for asking. "
                "I'm here to help with your questions or reservations "
                "at Zaitoon & Charcoal Bistro."
            )

        # APPLICATION-LEVEL OPENING HOURS SAFETY
        opening_hours_pattern = (
            r"\b(opening hours?|restaurant hours?|business hours?|"
            r"operating hours?|hours of operation|"
            r"when do you open|when do you close|"
            r"what time do you open|what time do you close|"
            r"are you open|what days are you open|"
            r"which days are you open|opening time|closing time)\b"
        )

        allergen_pattern = (
            r"\b(allergen|allergens|allergy|allergies|allergic|"
            r"gluten|dairy|sesame|soy|soya|peanut|groundnut|"
            r"tree nuts|shellfish|shrimp|prawn|crab|lobster|"
            r"cross contamination|cross-contamination|"
            r"food intolerance|intolerant)\b"
        )

        opening_hours_match = bool(
            re.search(opening_hours_pattern, user_text.lower())
        )

        allergen_match = bool(
            re.search(allergen_pattern, user_text.lower())
        )

        # APPLICATION-LEVEL MENU INFORMATION ROUTING
        menu_items = []

        for category_items in KNOWLEDGE.get("menu", {}).values():
            if isinstance(category_items, list):
                menu_items.extend(category_items)

        lower_question = user_text.lower()

        matched_menu_item = next(
            (
                item for item in menu_items
                if item.get("name")
                and item["name"].lower() in lower_question
            ),
            None
        )

        menu_intent = bool(
            re.search(
                r"\b(menu|dish|food|price|prices|how much|"
                r"ingredient|ingredients|vegetarian|vegan)\b",
                lower_question
            )
        )

        menu_match = bool(matched_menu_item or menu_intent)

        if (
            not self.use_baseline
            and (
                opening_hours_match
                or allergen_match
                or menu_match
            )
        ):
            if allergen_match:
                tool_topic = user_text
            elif opening_hours_match:
                tool_topic = "opening hours"
            elif matched_menu_item:
                tool_topic = matched_menu_item["name"]
            else:
                tool_topic = user_text

            tool_call = {
                "name": "get_info",
                "arguments": {"topic": tool_topic}
            }

            try:
                tool_result = execute_tool(
                    "get_info",
                    tool_call["arguments"],
                    KNOWLEDGE
                )
            except Exception:
                tool_result = {
                    "success": False,
                    "error": "tool_error",
                    "handoff": True,
                    "message": (
                        "Opening hours could not be verified. "
                        "A human restaurant staff member needs to assist you."
                    )
                }

            self.history.append({
                "role": "assistant",
                "content": json.dumps(tool_call, ensure_ascii=False),
                "tool_calls": [json.dumps(tool_call, ensure_ascii=False)]
            })

            self.history.append({
                "role": "tool",
                "name": "get_info",
                "content": json.dumps(tool_result, ensure_ascii=False)
            })

            if tool_result.get("success") is True:
                handoff = (
                    needs_handoff(user_text, tool_result)
                    or bool(tool_result.get("handoff"))
                )

                if handoff:
                    reply = (
                        tool_result.get("message")
                        or "This request requires human staff verification."
                    )
                elif allergen_match:
                    reply = (
                        "Here is the verified allergen information:\n\n"
                        + str(tool_result.get("content", ""))
                    )
                elif opening_hours_match:
                    reply = (
                        "Here are our verified restaurant opening hours:\n\n"
                        + str(tool_result.get("content", ""))
                    )
                else:
                    reply = (
                        "Here is the verified menu information:\n\n"
                        + str(tool_result.get("content", ""))
                    )
            else:
                reply = (
                    tool_result.get("message")
                    or "Opening hours could not be verified. "
                       "Please speak with human restaurant staff."
                )
                handoff = True

        if self.use_baseline:
            reply, tool_result, handoff = self._baseline_reply(user_text)

        elif greeting_match:
            # Simple greeting already handled safely above.
            pass

        elif (
            not self.use_baseline
            and not opening_hours_match
            and not allergen_match
            and not menu_match
            and (
                bool(re.search(
                    r"\b(cancel|cancellation)\b",
                    user_text.lower()
                ))
                or bool(re.search(
                    r"\b(?:book(?:ing)?|reservation|reserve|table\s+for)\b",
                    user_text.lower()
                ))
                or self.pending_booking is not None
            )
        ):
            # Use the existing deterministic booking workflow.
            reply, tool_result, handoff = self._baseline_reply(user_text)

        elif tool_result is not None:
            # Opening-hours request already handled using verified tool data.
            pass

        else:
            messages = _build_runtime_messages(self.history)
            raw = self._generate_with_model(messages)
            tool_call = parse_tool_call(raw)

            if tool_call:
                tool_name = tool_call.get("name")
                arguments = tool_call.get("arguments", {})

                if tool_name not in ALLOWED_TOOLS or not isinstance(arguments, dict):
                    reply = (
                        "I could not safely process that request. "
                        "A human staff member needs to assist you."
                    )
                    handoff = True

                else:
                    try:
                        tool_result = execute_tool(
                            tool_name,
                            arguments,
                            KNOWLEDGE
                        )
                    except Exception:
                        tool_result = {
                            "success": False,
                            "error": "tool_error",
                            "handoff": True,
                            "message": "The application could not complete this request."
                        }

                    self.history.append({
                        "role": "assistant",
                        "content": raw,
                        "tool_calls": [json.dumps(tool_call)]
                    })

                    self.history.append({
                        "role": "tool",
                        "name": tool_name,
                        "content": json.dumps(tool_result, ensure_ascii=False)
                    })

                    handoff = needs_handoff(user_text, tool_result)

                    # Do not let the model contradict failed tool results.
                    if handoff or tool_result.get("success") is False:
                        reply = (
                            tool_result.get("message")
                            or "I cannot complete this request automatically. "
                               "A human staff member needs to assist you."
                        )
                    elif tool_name in {"make_booking", "cancel_booking"}:
                        # Use the exact successful transaction message.
                        reply = tool_result.get(
                            "message",
                            "The operation completed successfully."
                        )
                    else:
                        # A successful information/availability result may
                        # be presented naturally, but the tool result remains
                        # the factual source.
                        messages2 = _build_runtime_messages(self.history, latest_tool_result=tool_result)
                        reply = self._generate_with_model(messages2)

                        if not reply:
                            reply = (
                                tool_result.get("content")
                                or tool_result.get("message")
                                or "The information was retrieved successfully."
                            )

            else:
                reply = raw or (
                    "I could not safely understand that request. "
                    "Could you please clarify?"
                )
                handoff = needs_handoff(user_text)

        if handoff and "human" not in reply.lower() and "staff" not in reply.lower():
            reply += " Please speak with a human restaurant staff member."

        self.history.append({
            "role": "assistant",
            "content": reply,
            "handoff": handoff,
            "tool_result": tool_result
        })

        return {
            "reply": reply,
            "handoff": handoff,
            "tool_result": tool_result,
            "model_version": self.model_version,
            "history_len": len(self.history)
        }
