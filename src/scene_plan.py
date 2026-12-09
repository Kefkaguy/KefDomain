"""Validated, model-independent scene plans for a bounded primitive modeling backend."""

import json
import math
import re

PRIMITIVES = ("box", "sphere", "cylinder", "cone")
MAX_OBJECTS = 32
VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
OBJECT_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,39}$"},
        "primitive": {"type": "string", "enum": list(PRIMITIVES)},
        "location": VECTOR,
        "dimensions": VECTOR,
        "rotation_deg": VECTOR,
        "color": VECTOR,
    },
    "required": ["id", "primitive", "location", "dimensions", "rotation_deg", "color"],
    "additionalProperties": False,
}
SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array", "items": OBJECT_SCHEMA, "minItems": 1, "maxItems": MAX_OBJECTS,
        },
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["objects", "reason"],
    "additionalProperties": False,
}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field: {key}")
        result[key] = value
    return result


def vector(value, name, low, high):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name}: expected three numbers.")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high
        for v in value
    ):
        raise ValueError(f"{name}: values must be finite and in [{low}, {high}].")
    return [float(v) for v in value]


def validate_scene(raw):
    """Reject arbitrary code, unknown fields, invalid transforms and excessive object counts."""
    if not isinstance(raw, str) or len(raw) > 100_000:
        raise ValueError("Scene plan must be a bounded JSON string.")
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != {"objects", "reason"}:
        raise ValueError("Expected objects and reason.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Expected a nonempty rationale of at most 600 characters.")
    objects = value["objects"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_OBJECTS:
        raise ValueError("Scene object count outside allowed range.")
    ids = set()
    normalized = []
    for obj in objects:
        if not isinstance(obj, dict) or set(obj) != set(OBJECT_SCHEMA["required"]):
            raise ValueError("Unexpected object fields.")
        name = obj["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", name):
            raise ValueError("Invalid object identifier.")
        if name.casefold() in ids:
            raise ValueError("Duplicate object identifier.")
        ids.add(name.casefold())
        primitive = obj["primitive"]
        if primitive not in PRIMITIVES:
            raise ValueError("Unsupported primitive.")
        normalized.append({
            "id": name, "primitive": primitive,
            "location": vector(obj["location"], "location", -30, 30),
            "dimensions": vector(obj["dimensions"], "dimensions", 0.05, 20),
            "rotation_deg": vector(obj["rotation_deg"], "rotation_deg", -360, 360),
            "color": vector(obj["color"], "color", 0, 1),
        })
    return {"objects": normalized, "reason": reason.strip()}
