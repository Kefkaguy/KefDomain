"""Bounded edits to a scene plan, preserving untouched object identities."""

import json

from src.scene_plan import MAX_OBJECTS, OBJECT_SCHEMA, unique_keys, validate_scene

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "upsert": {
            "type": "array", "items": OBJECT_SCHEMA, "maxItems": MAX_OBJECTS,
        },
        "remove": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_OBJECTS},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["upsert", "remove", "reason"],
    "additionalProperties": False,
}


def apply_scene_edit(source, raw):
    """Return the revised plan and an object-level change log; never mutate source."""
    source = validate_scene(json.dumps(source))
    if not isinstance(raw, str) or len(raw) > 100_000:
        raise ValueError("Invalid edit size.")
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != set(EDIT_SCHEMA["required"]):
        raise ValueError("Unexpected edit fields.")
    changes, removals = value["upsert"], value["remove"]
    if not isinstance(changes, list) or not isinstance(removals, list):
        raise ValueError("Expected upsert and remove lists.")
    if len(changes) > MAX_OBJECTS or len(removals) > MAX_OBJECTS:
        raise ValueError("Too many edits.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid edit reason.")
    original = {o["id"]: o for o in source["objects"]}
    if any(not isinstance(i, str) or i not in original for i in removals):
        raise ValueError("Cannot remove unknown object.")
    if len(set(removals)) != len(removals):
        raise ValueError("Duplicate removal.")
    normalized = (
        validate_scene(json.dumps({"objects": changes, "reason": reason}))["objects"]
        if changes else []
    )
    if any(o["id"] in removals for o in normalized):
        raise ValueError("Cannot update and remove the same object.")
    target = {i: o for i, o in original.items() if i not in removals}
    for obj in normalized:
        target[obj["id"]] = obj
    revised = validate_scene(json.dumps({"objects": list(target.values()), "reason": reason}))
    diff = {
        "added": [i for i in target if i not in original],
        "removed": list(removals),
        "modified": [i for i in target if i in original and target[i] != original[i]],
        "unchanged": [i for i in target if i in original and target[i] == original[i]],
    }
    if not (diff["added"] or diff["removed"] or diff["modified"]):
        raise ValueError("No effective edit.")
    return revised, diff
