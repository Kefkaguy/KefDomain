"""Target-scoped edit authorization and measured postconditions."""

import json
import math

from src.grounding_contract import validate_interpretation
from src.scene_edit import apply_scene_edit
from src.scene_plan import OBJECT_SCHEMA, unique_keys, validate_scene

AXES = {"x": 0, "y": 1, "z": 2}


def authorize_target(plan, tasks, interpretation, target):
    """Require one unambiguous ray-hit identity and matching interpretation."""
    plan = validate_scene(json.dumps(plan))
    findings = validate_interpretation(json.dumps(interpretation), tasks)["findings"]
    matching = [t for t in tasks if t["target"] == target]
    if len(matching) != 1:
        raise ValueError("Requested target is missing or duplicated.")
    task = matching[0]
    ids = {p.get("object_id") for p in task["points"]}
    if len(ids) != 1 or None in ids:
        raise ValueError("Target is unresolved or ambiguous; edit blocked.")
    obj_id = next(iter(ids))
    finding = next(f for f in findings if f["target"] == target)
    if finding["object_id"] != obj_id:
        raise ValueError("Reasoning and grounding disagree; edit blocked.")
    original = next((o for o in plan["objects"] if o["id"] == obj_id), None)
    if original is None:
        raise ValueError("Grounded object is absent from the source plan.")
    return original


def target_schema(original):
    properties = OBJECT_SCHEMA["properties"] | {
        "id": {"type": "string", "enum": [original["id"]]},
        "primitive": {"type": "string", "enum": [original["primitive"]]},
    }
    return {
        "type": "object",
        "properties": {
            "object": OBJECT_SCHEMA | {"properties": properties},
            "reason": {"type": "string", "minLength": 1, "maxLength": 600},
        },
        "required": ["object", "reason"],
        "additionalProperties": False,
    }


def apply_grounded_edit(plan, original, raw):
    """Only an existing authorized object may change; primitive type is preserved."""
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or set(value) != {"object", "reason"}:
        raise ValueError("Expected exactly object and reason.")
    obj = value["object"]
    if not isinstance(obj, dict) or obj.get("id") != original["id"]:
        raise ValueError("Edit attempted an unauthorized object.")
    if obj.get("primitive") != original["primitive"]:
        raise ValueError("Primitive replacement is not allowed in a grounded edit.")
    updated, diff = apply_scene_edit(
        plan, json.dumps({"upsert": [obj], "remove": [], "reason": value["reason"]}),
    )
    if diff["modified"] != [original["id"]] or diff["added"] or diff["removed"]:
        raise ValueError("Grounded edit must modify exactly the authorized object.")
    return updated, diff


def verify_resize(original, proposed, axis, factor):
    """A test oracle, not a planner: only the specified local extent may change."""
    if axis not in AXES or not math.isfinite(factor) or not 0.25 <= factor <= 4:
        raise ValueError("Invalid resize expectation.")
    if math.isclose(factor, 1.0):
        raise ValueError("Resize factor must request an effective change.")
    i = AXES[axis]
    expected = original["dimensions"].copy()
    expected[i] *= factor
    if any(
        not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        for a, b in zip(proposed["dimensions"], expected)
    ):
        raise ValueError("Model-proposed dimensions do not match the requested resize.")
    if any(proposed[k] != original[k] for k in original if k != "dimensions"):
        raise ValueError("Resize changed an attribute outside its authorized dimension.")
    return expected


def same_measurements(a, b):
    """Compare measured geometry summaries; not a complete mesh identity proof."""
    def equal(x, y):
        if isinstance(x, list) and isinstance(y, list):
            return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
        if type(x) in (int, float) and type(y) in (int, float):
            return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-5)
        return x == y

    fields = (
        "local_dimensions", "world_aabb_min", "world_aabb_max", "world_matrix",
        "triangles", "primitive",
    )
    return all(equal(a[key], b[key]) for key in fields)


def verify_candidate(before, after, approved, authorized_id, expected_dimensions=None):
    if after.get("passed") is not True or after.get("completed") is not True:
        raise ValueError("Candidate failed basic Blender validation.")
    if after.get("execution") != "edit_saved_scene" or after["plan"] != approved:
        raise ValueError("Candidate does not match the approved edit.")
    prior = {o["id"]: o for o in before["objects"]}
    current = {o["id"]: o for o in after["objects"]}
    if (
        len(prior) != len(before["objects"]) or len(current) != len(after["objects"])
        or set(prior) != set(current) or authorized_id not in current
        or after["object_count"] != len(current)
    ):
        raise ValueError("Object identity or count changed unexpectedly.")
    unchanged = [i for i in prior if i != authorized_id]
    if any(not same_measurements(prior[i], current[i]) for i in unchanged):
        raise ValueError("A protected object's measured geometry changed.")
    if expected_dimensions is not None:
        measured = current[authorized_id]["local_dimensions"]
        if len(measured) != 3 or any(
            not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
            for a, b in zip(measured, expected_dimensions)
        ):
            raise ValueError("Measured target dimensions failed the resize postcondition.")
        if not same_measurements(
            prior[authorized_id] | {
                "local_dimensions": measured,
                "world_aabb_min": current[authorized_id]["world_aabb_min"],
                "world_aabb_max": current[authorized_id]["world_aabb_max"],
            },
            current[authorized_id],
        ):
            raise ValueError("Resize changed target transform or primitive topology count.")
    return {
        "authorized_id": authorized_id,
        "protected_object_ids": unchanged,
        "protected_geometry_summaries_unchanged": True,
        "target_before_dimensions": prior[authorized_id]["local_dimensions"],
        "target_after_dimensions": current[authorized_id]["local_dimensions"],
        "resize_postcondition_passed": True if expected_dimensions is not None else None,
    }
