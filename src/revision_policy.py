"""Small, strict policy for accepting a visually reviewed candidate."""

import json

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "preferred": {"type": "string", "enum": ["previous", "candidate", "tie"]},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
        "next_change": {"type": "string", "minLength": 1, "maxLength": 400},
    },
    "required": ["preferred", "reason", "next_change"],
    "additionalProperties": False,
}


def validate_review(raw):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != set(REVIEW_SCHEMA["required"]):
        raise ValueError("Invalid visual comparison fields.")
    if value["preferred"] not in ("previous", "candidate", "tie"):
        raise ValueError("Invalid visual preference.")
    for key, maximum in (("reason", 600), ("next_change", 400)):
        text = value[key]
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= maximum:
            raise ValueError(f"Invalid {key}.")
    return value
