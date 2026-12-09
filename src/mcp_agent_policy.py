"""Bounded decision contract. Syntax validation is not a Python sandbox."""

import ast
import json

from src.scene_plan import unique_keys

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["execute", "finish", "blocked"]},
        "code": {"type": "string", "maxLength": 12000},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["action", "code", "reason"],
    "additionalProperties": False,
}


def validate_action(raw):
    if not isinstance(raw, str) or len(raw) > 25000:
        raise ValueError("Invalid model decision size.")
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != set(ACTION_SCHEMA["required"]):
        raise ValueError("Unexpected decision fields.")
    if value["action"] not in ("execute", "finish", "blocked"):
        raise ValueError("Unknown decision.")
    code, reason = value["code"], value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid rationale.")
    if not isinstance(code, str) or len(code) > 12000:
        raise ValueError("Invalid code size.")
    if value["action"] == "execute":
        if not code.strip():
            raise ValueError("Execution requires code.")
        ast.parse(code)
    elif code:
        raise ValueError("Non-execution decisions must contain empty code.")
    return value


def execution_approved(code, *, isolated=False, confirm=input):
    if isolated:
        return True
    print("\nProposed Blender Python (review before approving):\n" + code, flush=True)
    return confirm("Execute this code in Blender? Type YES: ").strip() == "YES"
