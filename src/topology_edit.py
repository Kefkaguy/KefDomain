"""Validated topology operations for the first grounded mesh-edit experiment."""

import json
import math
from decimal import Decimal

from src.grounded_edit import verify_candidate
from src.scene_plan import unique_keys


def bevel_width_limit(spec):
    """Avoid false boundary rejection from binary multiplication (0.7 * 0.2)."""
    return float(Decimal(str(min(spec["dimensions"]))) * Decimal("0.2"))


def bevel_schema(spec):
    return {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["bevel_edges"]},
            "object_id": {"type": "string", "enum": [spec["id"]]},
            "width": {"type": "number", "minimum": 0.001,
                      "maximum": bevel_width_limit(spec)},
            "segments": {"type": "integer", "minimum": 1, "maximum": 6},
            "reason": {"type": "string", "minLength": 1, "maxLength": 600},
        },
        "required": ["operation", "object_id", "width", "segments", "reason"],
        "additionalProperties": False,
    }


def validate_bevel(raw, spec):
    if spec["primitive"] != "box":
        raise ValueError("The first bevel backend supports unmodified box meshes only.")
    if not isinstance(raw, str) or len(raw) > 5000:
        raise ValueError("Invalid bevel plan size.")
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != set(bevel_schema(spec)["required"]):
        raise ValueError("Unexpected bevel fields.")
    if value["operation"] != "bevel_edges" or value["object_id"] != spec["id"]:
        raise ValueError("Unsupported operation or unauthorized object.")
    width = value["width"]
    if (
        type(width) not in (int, float) or not math.isfinite(width)
        or not 0.001 <= width <= bevel_width_limit(spec)
    ):
        raise ValueError(
            f"Bevel width outside bounded local-space range: got {width!r}; "
            f"expected 0.001 through {bevel_width_limit(spec):.12g} inclusive."
        )
    segments = value["segments"]
    if type(segments) is not int or not 1 <= segments <= 6:
        raise ValueError("Invalid segment count.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("Invalid reason.")
    return value | {"width": float(width), "reason": reason.strip()}


def verify_bevel(before, after, plan, spec, operation):
    result = verify_candidate(before, after, plan, spec["id"])
    if after.get("topology_operation") != operation:
        raise ValueError("Candidate operation differs from approved plan.")
    old = next(o for o in before["objects"] if o["id"] == spec["id"])
    new = next(o for o in after["objects"] if o["id"] == spec["id"])
    if new["triangles"] <= old["triangles"]:
        raise ValueError("Bevel did not increase target triangle count.")
    if any(
        not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
        for old_row, new_row in zip(old["world_matrix"], new["world_matrix"], strict=True)
        for a, b in zip(old_row, new_row, strict=True)
    ):
        raise ValueError("Bevel changed target transform.")
    if any(
        not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
        for a, b in zip(new["local_dimensions"], old["local_dimensions"], strict=True)
    ):
        raise ValueError("Bevel changed target local extents.")
    topology = after["topology_verification"]
    if (
        topology["before_vertices"] != 8 or topology["after_vertices"] <= 8
        or topology["after_faces"] <= 6
        or not 0 < topology["after_volume"] < topology["before_volume"]
        or topology["protected_mesh_fingerprints_unchanged"] is not True
    ):
        raise ValueError("Bevel topology postconditions failed.")
    return result | {
        "operation": operation, "triangles_before": old["triangles"],
        "triangles_after": new["triangles"], "topology": topology,
        "topology_postconditions_passed": True,
    }
