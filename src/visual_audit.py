"""Counterbalanced visual preference scoring, independent of Blender and model runtime."""

import json

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "preferred": {"type": "string", "enum": ["left", "right", "tie"]},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["preferred", "reason"],
    "additionalProperties": False,
}


def parse_preference(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate field: {key}")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict) or set(value) != {"preferred", "reason"}:
        raise ValueError("Unexpected audit response fields.")
    if value["preferred"] not in ("left", "right", "tie"):
        raise ValueError("Invalid visual preference.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid visual rationale.")
    return value


def counterbalanced_result(forward, reverse):
    """Forward: previous left; reverse: candidate left. Ties are not wins."""
    if forward not in ("left", "right", "tie") or reverse not in ("left", "right", "tie"):
        raise ValueError("Invalid preference.")
    first = {"left": "previous", "right": "candidate", "tie": "tie"}[forward]
    second = {"left": "candidate", "right": "previous", "tie": "tie"}[reverse]
    return {
        "forward_identity": first,
        "reverse_identity": second,
        "consistent": first == second,
        "consensus": first if first == second else "inconclusive",
        "same_side_twice": forward == reverse and forward != "tie",
    }
