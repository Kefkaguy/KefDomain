"""Pure spatial measurements and validated review references."""

import json
import math

from src.scene_plan import unique_keys

VIEW_NAMES = ("negative_y", "positive_y", "positive_x", "top")
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "preferred_view": {"type": "string", "enum": list(VIEW_NAMES)},
        "findings": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "observation": {"type": "string", "minLength": 1, "maxLength": 400},
                },
                "required": ["object_id", "observation"], "additionalProperties": False,
            },
        },
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["preferred_view", "findings", "reason"],
    "additionalProperties": False,
}


def aabb_distance(a, b):
    """Lower bound on mesh separation; zero does not prove contact or collision."""
    gaps = [
        max(0.0, a["world_aabb_min"][i] - b["world_aabb_max"][i],
            b["world_aabb_min"][i] - a["world_aabb_max"][i])
        for i in range(3)
    ]
    return math.hypot(*gaps)


def validate_inspection(raw, ids):
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != set(REVIEW_SCHEMA["required"]):
        raise ValueError("Unexpected inspection fields.")
    if value["preferred_view"] not in VIEW_NAMES:
        raise ValueError("Unknown view.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid review reason.")
    findings = value["findings"]
    if not isinstance(findings, list) or not 1 <= len(findings) <= 8:
        raise ValueError("Invalid findings count.")
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {"object_id", "observation"}:
            raise ValueError("Unexpected finding fields.")
        if finding["object_id"] not in ids:
            raise ValueError("Unknown object ID.")
        observation = finding["observation"]
        if not isinstance(observation, str) or not 1 <= len(observation.strip()) <= 400:
            raise ValueError("Invalid observation.")
    return value
