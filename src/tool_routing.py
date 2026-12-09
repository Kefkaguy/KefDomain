"""Small, explicit tool-selection contract; no arbitrary model tool execution."""

import json

from src.scene_plan import unique_keys


def available_tools(spec, measured):
    tools = ["primitive", "unsupported"]
    if spec["primitive"] == "box" and measured["triangles"] == 12:
        tools.insert(1, "bevel")
    return tools


def routing_schema(spec, measured):
    return {
        "type": "object",
        "properties": {
            "object_id": {"type": "string", "enum": [spec["id"]]},
            "tool": {"type": "string", "enum": available_tools(spec, measured)},
            "reason": {"type": "string", "minLength": 1, "maxLength": 600},
        },
        "required": ["object_id", "tool", "reason"],
        "additionalProperties": False,
    }


def validate_route(raw, spec, measured, *, expected=None):
    if not isinstance(raw, str) or len(raw) > 5000:
        raise ValueError("Invalid route response size.")
    route = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(route, dict) or set(route) != {"object_id", "tool", "reason"}:
        raise ValueError("Unexpected routing fields.")
    if route["object_id"] != spec["id"]:
        raise ValueError("Route attempts to act on an unauthorized object.")
    if route["tool"] not in available_tools(spec, measured):
        raise ValueError("Tool unavailable for this target.")
    reason = route["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid routing reason.")
    if expected is not None and route["tool"] != expected:
        raise ValueError("Tool choice did not match the independent experiment expectation.")
    return route | {"reason": reason.strip()}
