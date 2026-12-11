"""Initial geometry plans allow standard solids and bounded, indexed polygon meshes."""

import json
from collections import Counter

from src.scene_plan import (
    MAX_OBJECTS,
    OBJECT_SCHEMA,
    PRIMITIVES,
    SCENE_SCHEMA,
    unique_keys,
    validate_scene,
)
from src.spatial_registry import OPERATIONS, array, enum, number, record, validate

PRIMITIVE_SCHEMA = {**OBJECT_SCHEMA, "properties": {
    **OBJECT_SCHEMA["properties"], "primitive": enum(*PRIMITIVES, "icosphere")
}}
MESH_PARAMETERS = OPERATIONS["mesh"].parameters["properties"]
MESH_SCHEMA = record({
    "id": OBJECT_SCHEMA["properties"]["id"],
    "location": array(number(-30, 30), 3, 3),
    "rotation_deg": array(number(-360, 360), 3, 3),
    "color": array(number(0, 1), 3, 3),
    "primitive": enum("mesh"),
    "vertices": MESH_PARAMETERS["vertices"],
    "faces": MESH_PARAMETERS["faces"],
})
PLAN_SCHEMA = record({
    "objects": array({"oneOf": [PRIMITIVE_SCHEMA, MESH_SCHEMA]}, 1, MAX_OBJECTS),
    "reason": SCENE_SCHEMA["properties"]["reason"],
})
PLAN_ENVELOPE = record({**PLAN_SCHEMA["properties"],
                        "objects": array({"type": "object"}, 1, MAX_OBJECTS)})


def parse_plan(raw, required=()):
    if len(raw) > 100_000:
        raise ValueError("Initial plan exceeds the size limit")
    plan = json.loads(raw, object_pairs_hook=unique_keys)
    validate(plan, PLAN_ENVELOPE)
    primitives = []
    for row in plan["objects"]:
        kind = row.get("primitive")
        if kind == "mesh":
            validate(row, MESH_SCHEMA)
            edges = Counter()
            for face in row["faces"]:
                if len(set(face)) != len(face) or max(face) >= len(row["vertices"]):
                    raise ValueError(f"{row['id']}: invalid polygon indices")
                edges.update(zip(face, face[1:] + face[:1], strict=True))
            if required and any(count != 1 or edges[(b, a)] != 1 for (a, b), count in edges.items()):
                raise ValueError(f"{row['id']}: indexed mesh needs two oppositely wound faces on every edge. "
                                 "Use separate closed solids for adjoining pieces if needed.")
        # Reuse the common IDs, transforms, dimensions, and color validation.
        primitive = dict(row)
        if kind in ("mesh", "icosphere"):
            primitive["primitive"] = "sphere"
        if kind == "mesh":
            primitive.pop("vertices")
            primitive.pop("faces")
            primitive["dimensions"] = [1, 1, 1]
        primitives.append(primitive)
    validate_scene(json.dumps({"objects": primitives, "reason": plan["reason"]}))
    missing = set(required) - {row["id"] for row in plan["objects"]}
    if missing:
        raise ValueError("Plan is missing exact required object IDs: " + ", ".join(sorted(missing)))
    return plan
