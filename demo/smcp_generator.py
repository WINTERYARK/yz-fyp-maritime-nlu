"""
Convert NLU results (intent + entities) into standardized SMCP
(Standard Marine Communication Phrases) and boat action commands.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

INTENT_SMCP_TEMPLATES: dict[str, str] = {
    "navigate": "VESSEL {vessel}, PROCEED TO {destination}. {modifier}OVER.",
    "anchor": "VESSEL {vessel}, DROP ANCHOR AT {destination}. {modifier}OVER.",
    "turn_around": "VESSEL {vessel}, ALTER COURSE 180 DEGREES. {modifier}OVER.",
    "avoid": "VESSEL {vessel}, ALTER COURSE TO AVOID {destination}. {modifier}OVER.",
    "wait_hold": "VESSEL {vessel}, HOLD PRESENT POSITION. {modifier}OVER.",
    "maintain_distance": "VESSEL {vessel}, MAINTAIN SAFE DISTANCE FROM {destination}. {modifier}OVER.",
    "contact": "VESSEL {vessel}, CONTACT {destination} ON VHF CHANNEL. OVER.",
    "confirmation": "VESSEL {vessel}, CONFIRMED. {modifier}OVER.",
    "inquiry": "VESSEL {vessel}, REQUEST INFORMATION ON {destination}. OVER.",
    "instruction": "VESSEL {vessel}, {modifier}COMPLY WITH INSTRUCTIONS. OVER.",
    "report_info": "VESSEL {vessel}, REPORT {destination} INFORMATION. OVER.",
    "report_position": "VESSEL {vessel}, REPORT YOUR PRESENT POSITION. OVER.",
    "request_repetition": "VESSEL {vessel}, SAY AGAIN. OVER.",
    "unknown": "VESSEL {vessel}, STANDBY. OVER.",
}

INTENT_SMCP_TEMPLATES_ZH: dict[str, str] = {
    "navigate": "VESSEL {vessel}, NAVIGATE TO {destination}. {modifier}OUT.",
    "anchor": "VESSEL {vessel}, ANCHOR AT {destination}. {modifier}OUT.",
    "turn_around": "VESSEL {vessel}, TURN AROUND, ALTER HEADING 180 DEGREES. {modifier}OUT.",
    "avoid": "VESSEL {vessel}, ALTER HEADING TO AVOID {destination}. {modifier}OUT.",
    "wait_hold": "VESSEL {vessel}, HOLD CURRENT POSITION AND WAIT. {modifier}OUT.",
    "maintain_distance": "VESSEL {vessel}, KEEP SAFE DISTANCE FROM {destination}. {modifier}OUT.",
    "contact": "VESSEL {vessel}, CONTACT {destination} ON VHF CHANNEL. OUT.",
    "confirmation": "VESSEL {vessel}, RECEIVED, CONFIRMED. {modifier}OUT.",
    "inquiry": "VESSEL {vessel}, REQUEST INFO ON {destination}. OUT.",
    "instruction": "VESSEL {vessel}, {modifier}COMPLY WITH INSTRUCTIONS. OUT.",
    "report_info": "VESSEL {vessel}, REPORT {destination} INFO. OUT.",
    "report_position": "VESSEL {vessel}, REPORT CURRENT POSITION. OUT.",
    "request_repetition": "VESSEL {vessel}, SAY AGAIN. OUT.",
    "unknown": "VESSEL {vessel}, STANDBY. OUT.",
}

INTENT_BOAT_ACTIONS: dict[str, dict[str, Any]] = {
    "navigate":          {"action": "move_to",  "animate": True},
    "anchor":            {"action": "anchor",   "animate": True},
    "turn_around":       {"action": "rotate",   "animate": True,  "angle": 180},
    "avoid":             {"action": "avoid",    "animate": True},
    "wait_hold":         {"action": "stop",     "animate": True},
    "maintain_distance": {"action": "slow",     "animate": True},
    "contact":           {"action": "none",     "animate": False},
    "confirmation":      {"action": "none",     "animate": False},
    "inquiry":           {"action": "none",     "animate": False},
    "instruction":       {"action": "none",     "animate": False},
    "report_info":       {"action": "none",     "animate": False},
    "report_position":   {"action": "none",     "animate": False},
    "request_repetition":{"action": "none",     "animate": False},
    "unknown":           {"action": "none",     "animate": False},
}

LOCATION_ALIASES: dict[str, str] = {
    "anchorage 1": "anchorage_1",
    "anchorage_1": "anchorage_1",
    "anchorage1": "anchorage_1",
    "anchorage 2": "anchorage_2",
    "anchorage_2": "anchorage_2",
    "anchorage2": "anchorage_2",
    "anchorage 3": "anchorage_3",
    "anchorage_3": "anchorage_3",
    "anchorage3": "anchorage_3",
    "anchorage": "anchorage_1",
    "channel": "channel",
    "main channel": "channel",
    "TSS": "channel",
    "tss": "channel",
    "harbor": "harbor",
    "harbour": "harbor",
    "port": "harbor",
    "dock": "dock",
    "berth": "dock",
}

LOCATION_ALIAS_ITEMS = sorted(LOCATION_ALIASES.items(), key=lambda item: len(item[0]), reverse=True)

LOCATION_DISPLAY_NAMES_ZH: dict[str, str] = {
    "anchorage_1": "ANCHORAGE 1",
    "anchorage_2": "ANCHORAGE 2",
    "anchorage_3": "ANCHORAGE 3",
    "channel": "MAIN CHANNEL",
    "harbor": "HARBOR",
    "dock": "DOCK",
}

LOCATION_DISPLAY_NAMES_EN: dict[str, str] = {
    "anchorage_1": "ANCHORAGE 1",
    "anchorage_2": "ANCHORAGE 2",
    "anchorage_3": "ANCHORAGE 3",
    "channel": "MAIN CHANNEL",
    "harbor": "HARBOR",
    "dock": "DOCK",
}

MOVE_HINTS = ("proceed", "navigate", "head to", "go to", "sail to", "move to", "enter")
ANCHOR_HINTS = ("anchor", "drop anchor", "moor")
ROTATE_HINTS = ("turn around", "reverse course", "alter course 180", "turn 180")
AVOID_HINTS = ("avoid", "evade", "steer clear", "give way")
STOP_HINTS = ("hold position", "hold present position", "stand by", "wait", "stop", "all stop", "halt")
SLOW_HINTS = ("reduce speed", "slow down", "maintain safe distance", "keep distance", "dead slow")

CHINESE_DIGIT_MAP: dict[str, str] = {}

ACTION_TO_INTENT = {
    "move_to": "navigate",
    "anchor": "anchor",
    "rotate": "turn_around",
    "avoid": "avoid",
    "stop": "wait_hold",
    "slow": "maintain_distance",
}


def _extract_fields(entities: list[dict]) -> tuple[str, str, str]:
    vessel = ""
    destination = ""
    modifier = ""
    for ent in entities:
        etype = ent.get("entity", "")
        etext = ent.get("text", "")
        if etype == "vessel" and not vessel:
            vessel = etext
        elif etype in ("location", "area_type") and not destination:
            destination = etext
        elif etype == "action_modifier" and not modifier:
            modifier = etext
    return vessel, destination, modifier


def _normalize_text(text: str) -> str:
    return text.strip().lower().replace(" ", "")


def _replace_chinese_digits(text: str) -> str:
    for zh, digit in CHINESE_DIGIT_MAP.items():
        text = text.replace(zh, digit)
    return text


def _normalize_vessel_for_en(vessel: str) -> str:
    normalized = vessel.strip().upper()
    normalized = _replace_chinese_digits(normalized)
    normalized = normalized.replace("HAIXUN", "HAIXUN ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized or "THIS VESSEL"


def _normalize_modifier_for_en(modifier: str) -> str:
    if not modifier:
        return ""
    normalized = _replace_chinese_digits(modifier.strip().upper())
    normalized = normalized.replace("IMMEDIATELY", "IMMEDIATELY")
    normalized = normalized.replace("AS SOON AS POSSIBLE", "AS SOON AS POSSIBLE")
    normalized = normalized.replace("WITH CAUTION", "WITH CAUTION")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _normalize_destination_for_en(destination: str, target: Optional[str]) -> str:
    if target and target in LOCATION_DISPLAY_NAMES_EN:
        return LOCATION_DISPLAY_NAMES_EN[target]

    normalized = _replace_chinese_digits(destination.strip().upper())
    replacements: dict[str, str] = {}
    for source, target_text in replacements.items():
        normalized = normalized.replace(source, target_text)

    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized or "DESIGNATED AREA"


def _normalize_destination_for_zh(destination: str, target: Optional[str]) -> str:
    if target and target in LOCATION_DISPLAY_NAMES_ZH:
        return LOCATION_DISPLAY_NAMES_ZH[target]
    return destination or "DESIGNATED AREA"


def _match_target(text: str) -> Optional[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return None

    if len(normalized) < 2:
        return None

    for key, val in LOCATION_ALIAS_ITEMS:
        normalized_key = _normalize_text(key)
        if normalized == normalized_key:
            return val

    for key, val in LOCATION_ALIAS_ITEMS:
        normalized_key = _normalize_text(key)
        if normalized_key in normalized or normalized in normalized_key:
            return val

    return None


def _resolve_target(entities: list[dict], raw_text: str = "") -> Optional[str]:
    """Map extracted location/area_type entities to a scene target id."""
    for ent in reversed(entities):
        if ent["entity"] in ("location", "area_type"):
            target = _match_target(ent.get("text", ""))
            if target:
                return target

    if raw_text:
        return _match_target(raw_text)

    return None


def _infer_boat_action(raw_text: str, target: Optional[str]) -> Optional[Dict[str, Any]]:
    normalized = _normalize_text(raw_text)
    if not normalized:
        return None

    if any(token in normalized for token in ANCHOR_HINTS):
        action = {"action": "anchor", "animate": True}
        if target:
            action["target"] = target
        return action

    if any(token in normalized for token in ROTATE_HINTS):
        return {"action": "rotate", "animate": True, "angle": 180}

    if any(token in normalized for token in AVOID_HINTS):
        action = {"action": "avoid", "animate": True}
        if target:
            action["target"] = target
        return action

    if any(token in normalized for token in STOP_HINTS):
        return {"action": "stop", "animate": True}

    if any(token in normalized for token in SLOW_HINTS):
        return {"action": "slow", "animate": True}

    if target and any(token in normalized for token in MOVE_HINTS):
        return {"action": "move_to", "animate": True, "target": target}

    return None


def generate(intent: str, entities: list[dict], raw_text: str = "") -> dict:
    """
    Generate standardized command and boat action from NLU results.

    Returns dict with keys:
      - smcp_en: English SMCP command
      - smcp_zh: Chinese SMCP command
      - boat_action: dict describing what the boat should do
    """
    vessel, destination, modifier = _extract_fields(entities)
    target = _resolve_target(entities, raw_text)
    boat_action = dict(INTENT_BOAT_ACTIONS.get(intent, INTENT_BOAT_ACTIONS["unknown"]))
    if target:
        boat_action["target"] = target

    heuristic_action = _infer_boat_action(raw_text, target)
    if heuristic_action and boat_action.get("action") == "none":
        boat_action = heuristic_action
    elif heuristic_action and "target" in heuristic_action:
        boat_action["target"] = heuristic_action["target"]

    effective_intent = ACTION_TO_INTENT.get(boat_action.get("action"), intent)

    vessel = vessel or "THIS VESSEL"
    destination = destination or "DESIGNATED AREA"
    destination_zh = _normalize_destination_for_zh(destination, boat_action.get("target"))
    destination_en = _normalize_destination_for_en(destination, boat_action.get("target"))
    vessel_en = _normalize_vessel_for_en(vessel)
    modifier_en = _normalize_modifier_for_en(modifier)
    modifier_str = f"{modifier_en}. " if modifier_en else ""
    modifier_str_zh = f"{modifier}，" if modifier else ""

    template_en = INTENT_SMCP_TEMPLATES.get(effective_intent, INTENT_SMCP_TEMPLATES["unknown"])
    template_zh = INTENT_SMCP_TEMPLATES_ZH.get(effective_intent, INTENT_SMCP_TEMPLATES_ZH["unknown"])

    smcp_en = template_en.format(vessel=vessel_en, destination=destination_en, modifier=modifier_str)
    smcp_zh = template_zh.format(vessel=vessel, destination=destination_zh, modifier=modifier_str_zh)

    return {
        "smcp_en": smcp_en,
        "smcp_zh": smcp_zh,
        "boat_action": boat_action,
    }
