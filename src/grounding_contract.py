"""Validate image-space observations and retain explicit misses."""

import math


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
