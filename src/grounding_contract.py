"""Validate image-space observations and retain explicit misses."""

import json
import math

from src.scene_plan import unique_keys


def valid_points(answer, width, height, *, limit=8):
    points = []
    for item in answer.get("multi_modal", []):
        if item.get("type") != "points":
            continue
        for point in item.get("coordinates", []):
            x, y = point.get("x"), point.get("y")
            if point.get("mm_ix") != 0:
                continue
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y)):
                continue
            if 0 <= x < width and 0 <= y < height:
                points.append({"x": x, "y": y})
                if len(points) >= limit:
                    return points
    return points


def summarize_grounding(tasks):
    """Coverage, not semantic accuracy: a hit could be the wrong object."""
    count = sum(len(t["points"]) for t in tasks)
    hits = [p for t in tasks for p in t["points"] if p.get("object_id") is not None]
    return {
        "targets": len(tasks),
        "valid_points": count,
        "grounded_points": len(hits),
        "targets_with_hits": sum(
            any(p.get("object_id") is not None for p in t["points"]) for t in tasks
        ),
        "unique_object_ids": sorted({p["object_id"] for p in hits}),
        "semantic_accuracy_verified": False,
    }


INTERPRETATION_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array", "minItems": 1, "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "object_id": {"type": "string"},
                    "observation": {"type": "string", "minLength": 1, "maxLength": 400},
                },
                "required": ["target", "object_id", "observation"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["findings", "summary"],
    "additionalProperties": False,
}


def validate_interpretation(raw, tasks):
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != {"findings", "summary"}:
        raise ValueError("Unexpected interpretation fields.")
    summary = value["summary"]
    if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 600:
        raise ValueError("Invalid interpretation summary.")
    available = {
        task["target"]: {
            p["object_id"] for p in task["points"] if p.get("object_id") is not None
        } for task in tasks
    }
    findings = value["findings"]
    if not isinstance(findings, list) or len(findings) != len(available):
        raise ValueError("Expected one finding per target.")
    seen = set()
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {
            "target", "object_id", "observation",
        }:
            raise ValueError("Unexpected finding fields.")
        target = finding["target"]
        if not isinstance(target, str) or target not in available or target in seen:
            raise ValueError("Unknown or repeated target.")
        seen.add(target)
        obj = finding["object_id"]
        if not isinstance(obj, str) or (obj != "unresolved" and obj not in available[target]):
            raise ValueError("Object ID is not grounded for this target.")
        note = finding["observation"]
        if not isinstance(note, str) or not 1 <= len(note.strip()) <= 400:
            raise ValueError("Invalid observation.")
    return value
