"""
Convert NLU results (intent + entities) into standardized SMCP
(Standard Marine Communication Phrases) and boat action commands.
"""
from __future__ import annotations

from typing import Any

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
    "navigate": "{vessel}，驶向{destination}。{modifier}完毕。",
    "anchor": "{vessel}，在{destination}抛锚。{modifier}完毕。",
    "turn_around": "{vessel}，掉头，航向改变180度。{modifier}完毕。",
    "avoid": "{vessel}，改变航向以避开{destination}。{modifier}完毕。",
    "wait_hold": "{vessel}，保持当前位置等待。{modifier}完毕。",
    "maintain_distance": "{vessel}，与{destination}保持安全距离。{modifier}完毕。",
    "contact": "{vessel}，在VHF频道联系{destination}。完毕。",
    "confirmation": "{vessel}，收到，确认。{modifier}完毕。",
    "inquiry": "{vessel}，请求关于{destination}的信息。完毕。",
    "instruction": "{vessel}，{modifier}遵照指示执行。完毕。",
    "report_info": "{vessel}，报告{destination}信息。完毕。",
    "report_position": "{vessel}，报告当前位置。完毕。",
    "request_repetition": "{vessel}，请再说一遍。完毕。",
    "unknown": "{vessel}，请等待。完毕。",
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
    "1号锚地": "anchorage_1",
    "2号锚地": "anchorage_2",
    "3号锚地": "anchorage_3",
    "锚地": "anchorage_1",
    "anchorage": "anchorage_1",
    "航道": "channel",
    "主航道": "channel",
    "TSS": "channel",
    "tss": "channel",
    "channel": "channel",
    "港口": "harbor",
    "港区": "harbor",
    "码头": "dock",
    "dock": "dock",
    "harbor": "harbor",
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


def _resolve_target(entities: list[dict]) -> str | None:
    """Map extracted location/area_type entities to a scene target id."""
    for ent in entities:
        if ent["entity"] in ("location", "area_type"):
            text = ent["text"].strip()
            if text in LOCATION_ALIASES:
                return LOCATION_ALIASES[text]
            lower = text.lower()
            if lower in LOCATION_ALIASES:
                return LOCATION_ALIASES[lower]
            for key, val in LOCATION_ALIASES.items():
                if key in text or text in key:
                    return val
    return None


def generate(intent: str, entities: list[dict]) -> dict:
    """
    Generate standardized command and boat action from NLU results.

    Returns dict with keys:
      - smcp_en: English SMCP command
      - smcp_zh: Chinese SMCP command
      - boat_action: dict describing what the boat should do
    """
    vessel, destination, modifier = _extract_fields(entities)

    vessel = vessel or "THIS VESSEL"
    destination = destination or "DESIGNATED AREA"
    modifier_str = f"{modifier.upper()}. " if modifier else ""
    modifier_str_zh = f"{modifier}，" if modifier else ""

    template_en = INTENT_SMCP_TEMPLATES.get(intent, INTENT_SMCP_TEMPLATES["unknown"])
    template_zh = INTENT_SMCP_TEMPLATES_ZH.get(intent, INTENT_SMCP_TEMPLATES_ZH["unknown"])

    smcp_en = template_en.format(vessel=vessel.upper(), destination=destination.upper(), modifier=modifier_str)
    smcp_zh = template_zh.format(vessel=vessel, destination=destination, modifier=modifier_str_zh)

    boat_action = dict(INTENT_BOAT_ACTIONS.get(intent, INTENT_BOAT_ACTIONS["unknown"]))
    target = _resolve_target(entities)
    if target:
        boat_action["target"] = target

    return {
        "smcp_en": smcp_en,
        "smcp_zh": smcp_zh,
        "boat_action": boat_action,
    }
