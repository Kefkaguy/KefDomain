"""Bounded multi-object color planning and geometry-lock postconditions."""

import json
import math

from src.scene_plan import unique_keys


def color_plan_schema(ids):
    return {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array", "minItems": 1, "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "object_id": {"type": "string", "enum": ids},
                        "target": {"type": "string", "minLength": 1, "maxLength": 120},
                        "goal": {"type": "string", "minLength": 1, "maxLength": 600},
                    },
                    "required": ["object_id", "target", "goal"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string", "minLength": 1, "maxLength": 600},
        },
        "required": ["steps", "reason"],
        "additionalProperties": False,
    }


def validate_color_plan(raw, ids, expected_ids=None):
    if not isinstance(raw, str) or len(raw) > 10000:
        raise ValueError("Invalid color plan size.")
    plan = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(plan, dict) or set(plan) != {"steps", "reason"}:
        raise ValueError("Unexpected color plan fields.")
    reason = plan["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid plan reason.")
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
        raise ValueError("Expected one to three color edits.")
    seen = set()
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"object_id", "target", "goal"}:
            raise ValueError("Unexpected step fields.")
        obj = step["object_id"]
        if not isinstance(obj, str) or obj not in ids or obj in seen:
            raise ValueError("Unknown or repeated object ID.")
        seen.add(obj)
        for key, limit in (("target", 120), ("goal", 600)):
            value = step[key]
            if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
                raise ValueError(f"Invalid step {key}.")
    if expected_ids is not None and seen != set(expected_ids):
        raise ValueError("Planned targets differ from independent expected target set.")
    return plan


def verify_color_proposal(original, proposed):
    if any(proposed[k] != original[k] for k in original if k != "color"):
        raise ValueError("Color-only mode prohibits changing other attributes.")
    if original["color"] == proposed["color"]:
        raise ValueError("Color-only proposal did not change color.")


def verify_color_result(candidate, approved):
    """Check every geometry fingerprint and the actual shader RGB values."""
    if candidate.get("topology_operation") is not None:
        raise ValueError("Color-only candidate changed topology.")
    before = candidate["transition"]["before_mesh_fingerprints"]
    records = {o["id"]: o for o in candidate["objects"]}
    specs = {o["id"]: o for o in approved["objects"]}
    if set(before) != set(records) or set(records) != set(specs):
        raise ValueError("Color-only edit changed the scene object set.")
    for name, obj in records.items():
        if obj["mesh_fingerprint"] != before[name]:
            raise ValueError(f"Color-only edit changed geometry: {name}")
        rgb = obj.get("base_color")
        if not isinstance(rgb, list) or len(rgb) != 3 or any(
            not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-6)
            for a, b in zip(rgb, specs[name]["color"], strict=True)
        ):
            raise ValueError(f"Measured shader color differs from approved plan: {name}")
    return {
        "all_mesh_fingerprints_unchanged": True,
        "measured_base_colors": {name: obj["base_color"] for name, obj in records.items()},
    }
