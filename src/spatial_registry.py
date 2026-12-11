"""Discoverable operation contracts and validation shared by host and Blender."""

import json
import math
from dataclasses import dataclass

from src.scene_plan import unique_keys

MAX_BATCH = 4
MAX_OBJECTS = 128
MAX_TRIANGLES = 150_000
MAX_VERTICES = 100_000
MAX_ELEMENTS = 300_000
EXTENT = 10_000


def number(low=-EXTENT, high=EXTENT):
    return {"type": "number", "minimum": low, "maximum": high}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def array(item, low, high):
    return {"type": "array", "items": item, "minItems": low, "maxItems": high}


def enum(*values):
    return {"type": "string", "enum": list(values)}


def record(required, optional=None):
    return {"type": "object", "properties": {**required, **(optional or {})},
            "required": list(required), "additionalProperties": False}


ID = {"type": "string", "minLength": 1, "maxLength": 63}
VECTOR = array(number(), 3, 3)
POSITIVE = number(1e-6, EXTENT)
BOOL = {"type": "boolean"}
BOUNDS = array(VECTOR, 2, 2)
REGION = {"bounds": BOUNDS}
TRANSFORM = {"location": VECTOR, "rotation": VECTOR, "scale": array(POSITIVE, 3, 3)}
MESH_INPUT = {
    "vertices": array(VECTOR, 3, 128),
    "faces": array(array(integer(0, 127), 3, 32), 1, 128),
    "profile": array(array(number(), 2, 2), 3, 32),
    "sections": array(record({"center": VECTOR, "scale": array(POSITIVE, 2, 2)}), 2, 12),
    "path": array(VECTOR, 2, 24),
    "radii": array(POSITIVE, 2, 24),
    "sides": integer(3, 24),
}
COLOR = array(number(0, 1), 4, 4)
CONTACT = record({"target": ID, "surface": ID, "anchor": VECTOR,
                  "max_gap": POSITIVE}, {"up": VECTOR, "max_angle": number(0, 180)})
CONSTRAINTS = record({}, {
    "max_triangles": integer(1, MAX_TRIANGLES), "protected": array(ID, 1, MAX_OBJECTS),
    "preserve_topology": array(ID, 1, MAX_OBJECTS),
    "max_displacement": record({"objects": array(ID, 1, MAX_OBJECTS), "limit": POSITIVE}),
    "max_edge_strain": record({"objects": array(ID, 1, MAX_OBJECTS), "limit": number(0, EXTENT)}),
    "no_self_intersection": array(ID, 1, 16),
    "no_collision": array(array(ID, 2, 2), 1, 24),
    "min_clearance": array(record({"objects": array(ID, 2, 2), "distance": POSITIVE}), 1, 24),
    "contact": array(CONTACT, 1, 16),
})


FIELD_NODE = record({"kind": enum("sphere", "box", "torus", "capsule", "cylinder",
                                  "mesh", "union", "intersection", "difference", "offset")}, {
    "center": VECTOR, "half_extents": array(POSITIVE, 3, 3), "radius": POSITIVE,
    "tube": POSITIVE, "a": VECTOR, "b": VECTOR, "source": ID,
    "left": integer(0, 31), "right": integer(0, 31), "amount": number(),
})


@dataclass(frozen=True)
class Operation:
    description: str
    parameters: dict
    preconditions: str
    effects: str
    postconditions: str
    space: str = "world"
    geometry: str = "mesh objects"


OPERATIONS = {
    "create": Operation("Create a generic primitive", record(
        {"id": ID, "kind": enum("box", "sphere", "icosphere", "cylinder", "cone", "plane")},
        {**TRANSFORM, "segments": integer(3, 64), "rgba": COLOR}), "Unused id", "Add one object", "Mesh exists",
        geometry="primitives"),
    "mesh": Operation("Create a mesh from raw indices, profile/sections loft, or path/radii sweep", record(
        {"id": ID}, {**MESH_INPUT, **TRANSFORM, "rgba": COLOR}),
        "Unused id; indices in range; simple face loops", "Add one object", "Valid mesh",
        space="object-local vertices, world transform", geometry="indexed polygons"),
    "replace_mesh": Operation("Replace a mesh's base geometry without changing object identity", record(
        {"target": ID}, MESH_INPUT),
        "Existing static mesh; distinct loop indices; no modifiers, UVs or shape keys",
        "Replace base geometry and keep transform; assigns first existing material to all new faces",
        "Valid editable mesh; persistent object identity preserved", space="object-local vertices"),
    "implicit_mesh": Operation("Extract a complete editable mesh from a bounded implicit field graph",
        record({"id": ID, "nodes": array(FIELD_NODE, 1, 32)}, {"depth": integer(2, 7)}),
        "Unused id; nodes reference earlier nodes; mesh sources must have known sign",
        "Add one triangulated zero-set surface, preserve all sources",
        "Nonempty consistently oriented closed-edge mesh",
        space="world XYZ; mesh sources evaluated in world coordinates", geometry="implicit fields"),
    "duplicate": Operation("Make an independent object and mesh copy", record(
        {"target": ID, "id": ID}, TRANSFORM), "Existing target and unused id",
        "Add independent object", "Source preserved"),
    "remove": Operation("Remove one mesh object", record({"target": ID}),
        "Writable object without children", "Remove target", "ID absent"),
    "transform": Operation("Set location, Euler rotation in radians or scale", record(
        {"target": ID}, TRANSFORM), "Unparented transform without drivers or constraints",
        "Change transform", "Requested fields set"),
    "material": Operation("Assign an RGBA material to complete faces in a region", record(
        {"target": ID, "rgba": array(number(0, 1), 4, 4)}, REGION),
        "Region includes at least one complete face", "Assign new material", "Face slots valid"),
    "deform": Operation("Apply one snapshot-based displacement per vertex", record(
        {"target": ID, "mode": enum("directional", "normal", "noise", "smooth", "taper",
                                     "twist", "bend"), "amount": number()},
        {**REGION, "direction": VECTOR, "center": VECTOR, "radius": POSITIVE,
         "frequency": POSITIVE, "seed": integer(0, 2**32-1), "limit": POSITIVE}),
        "Nonempty region and invertible transform", "Move base vertices", "Connectivity preserved"),
    "extrude": Operation("Extrude fully selected faces by a displacement vector", record(
        {"target": ID, "offset": VECTOR}, REGION), "Nonempty complete faces and nonzero offset",
        "Add displaced faces and walls", "Vertices added"),
    "bevel": Operation("Bevel fully selected edges", record(
        {"target": ID, "width": POSITIVE}, {**REGION, "segments": integer(1, 4)}),
        "Eligible edges", "Add bevel faces", "Vertex count increases", space="world bounds, local width"),
    "subdivide": Operation("Subdivide fully selected edges", record(
        {"target": ID}, {**REGION, "cuts": integer(1, 3)}),
        "Eligible edges", "Split edges and faces", "Vertex count increases"),
    "bridge": Operation("Connect two disjoint, simple boundary cycles", record(
        {"target": ID, "bounds": BOUNDS}), "Exactly two complete boundary cycles of equal size",
        "Add bridge faces", "Face count increases"),
    "weld": Operation("Merge selected vertices within a distance", record(
        {"target": ID, "distance": POSITIVE}, REGION), "At least two vertices within the threshold",
        "Weld vertices", "Vertex count decreases", space="world bounds, local distance"),
    "recalculate_normals": Operation("Reorient faces on a closed solid", record({"target": ID}),
        "Closed manifold edges; no shape keys", "Recalculate consistent face winding",
        "Closed orientation with positive signed volume"),
    "repair_mesh": Operation("Remove unused vertices and optionally fill simple holes", record(
        {"target": ID}, {"fill_holes": BOOL}),
        "No nonmanifold edges; each boundary must be a simple loop with at most 32 vertices",
        "Remove vertices without faces, fill requested holes, recalculate winding",
        "No unused vertices; hole filling closes all boundaries; geometry contracts still apply"),
    "join": Operation("Append source base mesh into the target coordinate system", record(
        {"target": ID, "source": ID}), "Distinct undecorated base meshes", "Append geometry; keep source",
        "Target gains source vertices"),
    "boolean": Operation("Bake Blender Exact union, intersection or difference", record(
        {"target": ID, "source": ID, "kind": enum("UNION", "INTERSECT", "DIFFERENCE")}),
        "Distinct static closed oriented meshes, target without modifiers", "Replace target mesh; keep source",
        "Nonempty valid mesh"),
    "attach": Operation("Align a local axis to the nearest evaluated surface normal", record(
        {"target": ID, "surface": ID, "point": VECTOR, "anchor": VECTOR, "up": VECTOR},
        {"offset": number(), "max_distance": POSITIVE}),
        "Distinct meshes and unparented target", "Set rotation and translate anchor onto surface",
        "Evaluated hit, anchor aligned", space="world point and distance, local anchor and up"),
    "attach_path": Operation("Attach an object anchor along a structural path", record({
        "target": ID, "surface": ID, "path": array(VECTOR, 2, 32), "at": number(0, 1),
        "anchor": VECTOR, "up": VECTOR, "direction": VECTOR}),
        "Distinct objects; path in surface-local space; nonzero up and direction",
        "Position the local anchor on the path and align up to the world direction",
        "Anchor matches the chosen path coordinate",
        space="surface-local path, target-local anchor/up, world direction"),
    "surface_query": Operation("Measure a ray hit or nearest evaluated surface point", record(
        {"target": ID, "point": VECTOR}, {"direction": VECTOR, "max_distance": POSITIVE}),
        "Target with triangles", "Return position, normal and evaluated triangle index",
        "Explicit hit or miss"),
}

# Public format-specific contracts compile into the existing worker operations.
MESH_FORMATS = {
    "raw": ("vertices", "faces"),
    "loft": ("profile", "sections"),
    "sweep": ("path", "radii"),
}
MESH_ALIASES = {}
for family, fields in MESH_FORMATS.items():
    for replace in (False, True):
        name = ("replace_" if replace else "create_") + ("raw_mesh" if family == "raw" else family)
        base = "replace_mesh" if replace else "mesh"
        required = {"target" if replace else "id": ID, **{k: MESH_INPUT[k] for k in fields}}
        optional = {} if replace else {**TRANSFORM, "rgba": COLOR}
        if family == "sweep":
            optional["sides"] = MESH_INPUT["sides"]
        OPERATIONS[name] = Operation(
            f"{'Replace' if replace else 'Create'} geometry using {family} only",
            record(required, optional), OPERATIONS[base].preconditions,
            OPERATIONS[base].effects, OPERATIONS[base].postconditions,
            space=OPERATIONS[base].space, geometry=family)
        MESH_ALIASES[name] = (base, family)


class MeshFormatError(ValueError):
    """Invalid mesh representation rather than a solid certificate failure."""

    def __init__(self, detail, operation_index=None):
        super().__init__(detail)
        self.operation_index = operation_index


def canonical_operation(op):
    return MESH_ALIASES.get(op, (op, None))[0]


def mesh_family(step):
    op = step.get("op")
    if op in MESH_ALIASES:
        return MESH_ALIASES[op][1]
    if op in {"mesh", "replace_mesh"}:
        params = step.get("params", {})
        if not isinstance(params, dict):
            return None
        complete = [family for family, fields in MESH_FORMATS.items()
                    if all(k in params and params[k] not in (None, []) for k in fields)]
        if len(complete) == 1:
            return complete[0]
        partial = [family for family, fields in MESH_FORMATS.items()
                   if any(k in params and params[k] not in (None, []) for k in fields)]
        return partial[0] if len(partial) == 1 else "ambiguous_mesh"
    if op == "create":
        return "primitive"
    if op == "implicit_mesh":
        return "implicit"
    return None


def normalize_mesh_step(step):
    """Normalize unambiguous syntax without guessing geometry."""
    from copy import deepcopy

    op = step["op"]
    if op not in MESH_ALIASES and op not in {"mesh", "replace_mesh"}:
        return step
    step = deepcopy(step)
    p = step["params"]
    for key in MESH_INPUT:
        if key in p and p[key] in (None, []):
            p.pop(key)
    family = mesh_family(step)
    if family not in MESH_FORMATS:
        raise MeshFormatError("Choose one complete format: create_raw_mesh(vertices,faces), "
                              "create_loft(profile,sections), or create_sweep(path,radii).")
    fields = MESH_FORMATS[family]
    if family == "loft":
        profile = p.get("profile")
        if isinstance(profile, list):
            if all(isinstance(v, list) and len(v) == 3 and type(v[2]) in (int, float) and v[2] == 0 for v in profile):
                profile = [v[:2] for v in profile]
            if len(profile) > 3 and profile[0] == profile[-1]:
                profile = profile[:-1]
            p["profile"] = profile
        for section in p.get("sections", []) if isinstance(p.get("sections"), list) else []:
            if not isinstance(section, dict):
                continue
            scale = section.get("scale")
            if type(scale) in (int, float):
                section["scale"] = [scale, scale]
            elif isinstance(scale, list) and len(scale) == 1:
                section["scale"] = scale * 2
            elif isinstance(scale, list) and len(scale) == 3 and type(scale[2]) in (int, float) and scale[2] == 1:
                section["scale"] = scale[:2]
        if isinstance(profile, list) and type(p.get("sides")) is int and p["sides"] == len(profile):
            p.pop("sides")
    allowed = set(fields) | ({"sides"} if family == "sweep" else set())
    extra = set(p).intersection(MESH_INPUT) - allowed
    if extra or not set(fields) <= set(p):
        raise MeshFormatError(f"{family} requires {fields}; incompatible fields={sorted(extra)}, "
                              f"missing={sorted(set(fields)-set(p))}. Never combine mesh formats.")
    step["op"] = ("replace_" if canonical_operation(op) == "replace_mesh" else "create_") + (
        "raw_mesh" if family == "raw" else family)
    return step


def validate_mesh_step(step, index):
    from src.procedural_mesh import mesh_payload

    try:
        normalized = normalize_mesh_step(step)
        validate(normalized["params"], OPERATIONS[normalized["op"]].parameters,
                 f"operations[{index}]")
        mesh_payload(normalized["params"])
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise MeshFormatError(f"operations[{index}] {step['op']}: {exc}", index) from exc
    normalized["op"] = canonical_operation(normalized["op"])
    return normalized


OPTIMIZE = record({"operation_index": integer(0, MAX_BATCH - 1), "parameter": ID,
                   "low": number(), "high": number(), "samples": integer(2, 5),
                   "objectives": array(record({
                       "metric": enum("triangles", "irregularity", "edge_strain", "aspect",
                                      "displacement", "reference_pixels", "center_distance",
                                      "extent_ratio", "bounds_clearance"),
                       "weight": number(1e-6, 10_000)},
                       {"objects": array(ID, 1, 2), "target": number(),
                        "axes": array(integer(0, 2), 2, 2)}), 1, 6)})

# Keep the provider schema compact and the registry authoritative at validation time.
DECISION_SCHEMA = record({"action": enum("execute", "finish", "block"), "reason": {
    "type": "string", "minLength": 1, "maxLength": 600}, "revision": integer(0, 100)}, {
        "operations": array(record({"op": enum(*OPERATIONS), "params": {
            "type": "object", "additionalProperties": True}}),
                            1, MAX_BATCH),
        "constraints": CONSTRAINTS, "optimize": OPTIMIZE,
    })


def catalog():
    return {key: {"description": value.description, "parameters": value.parameters,
                  "geometry": value.geometry, "preconditions": value.preconditions,
                  "space": value.space, "effects": value.effects,
                  "postconditions": value.postconditions,
                  "limits": {"objects": MAX_OBJECTS, "triangles": MAX_TRIANGLES,
                             "vertices": MAX_VERTICES, "edges_or_faces": MAX_ELEMENTS},
                  "constraints": "System numeric and size limits; optional batch constraints",
                  "failure": {"status": "rejected", "code": "string", "detail": "string",
                              "operation_index": "integer or null"}}
            for key, value in OPERATIONS.items()}


def parameter_hint(schema):
    """Compact, schema-derived parameter constraints for reasoning prompts."""
    kind = schema["type"]
    if "enum" in schema:
        return "|".join(schema["enum"])
    if kind in ("integer", "number"):
        return f"{kind}[{schema['minimum']},{schema['maximum']}]"
    if kind == "array":
        return (f"array[{schema['minItems']}..{schema['maxItems']}]"
                f"<{parameter_hint(schema['items'])}>")
    if kind == "string":
        return f"string[{schema.get('minLength', 0)}..{schema.get('maxLength', 600)}]"
    return kind


def prompt_catalog():
    rows = []
    for key, value in OPERATIONS.items():
        if key in {"mesh", "replace_mesh"}:
            continue
        required = value.parameters["required"]
        fields = ", ".join(
            f"{name}{'' if name in required else '?'}:{parameter_hint(schema)}"
            for name, schema in value.parameters["properties"].items()
        )
        rows.append(f"{key}({fields}): {value.description}. Space: {value.space}.")
    return (f"Execute batches contain 1 to {MAX_BATCH} operations, including material operations. "
            "Required parameters have no '?'; omit optional '?' parameters unless needed. "
            "Never guess a parameter range. New objects require fresh names, including replacements.\n"
            + "\n".join(rows) + (
        "\nimplicit_mesh nodes: sphere(center,radius), box(center,half_extents), torus(center,radius,tube), "
        "capsule/cylinder(a,b,radius), mesh(source native ID), union/intersection/difference(left,right), "
        "offset(left,amount). Indices are zero-based earlier nodes, final node is result; depth 2..7 (default 4). "
        "All source mesh operands remain unchanged; output is resolution-limited triangulated geometry. "
        "\ncreate.segments controls sphere/cylinder/cone resolution (integer 3..64, default 16; sphere >=6); "
        "omit segments for box, plane and icosphere; icosphere uses fixed subdivisions=2. "
        "Use create_loft/replace_loft with profile:[[x,y],...] and sections:[{center:[x,y,z],scale:[sx,sy]},...]. "
        "Scale is exactly TWO positive numbers; center is THREE. Example: "
        '{"op":"create_loft","params":{"id":"Part","profile":[[-1,-1],[1,-1],[1,1],[-1,1]],'
        '"sections":[{"center":[0,0,0],"scale":[1,1]},{"center":[0,0,3],"scale":[0.7,0.7]}]}}. '
        "Use create_sweep/replace_sweep for path:[[x,y,z],...] and radii:[r,...], one positive radius per point, optional sides 3..24. "
        "Use create_raw_mesh/replace_raw_mesh only for vertices and faces. Never include fields belonging to other formats. "
        "Create operations accept rgba where listed to assign all faces during creation. "
        "Before scaling, a box has side 1, spheres have diameter 1, and cylinders and cones "
        "have diameter and height 1. Rotations are radians. "
        "deform noise is seeded wave displacement along direction (default +Z), not radial noise. "
        "Use normal mode for normal displacement. bounds=[[min xyz],[max xyz]]. "
        "Optimization metrics include triangles, aspect, irregularity, reference_pixels, "
        "displacement, edge_strain, center_distance, extent_ratio, and bounds_clearance."
    ))


def validate(value, schema, path="$", *, depth=0):
    if depth > 12:
        raise ValueError(f"{path}: nesting limit exceeded")
    kind = schema.get("type")
    types = {"number": (int, float), "integer": (int,), "object": (dict,), "array": (list,),
             "string": (str,), "boolean": (bool,)}
    if type(value) not in types[kind]:
        raise ValueError(f"{path}: expected {kind}")
    if kind in ("integer", "number") and not (
        schema["minimum"] <= value <= schema["maximum"] and math.isfinite(value)
    ):
        raise ValueError(
            f"{path}: outside allowed numeric range [{schema['minimum']}, {schema['maximum']}] "
            f"(got {value!r})"
        )
    if kind == "string":
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path}: expected one of {schema['enum']}")
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 600):
            raise ValueError(f"{path}: invalid string length")
    if kind == "array":
        if not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError(f"{path}: invalid array length")
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]", depth=depth + 1)
    if kind == "object" and "properties" in schema:
        properties = schema["properties"]
        if set(value) - properties.keys() or set(schema["required"]) - value.keys():
            raise ValueError(f"{path}: missing or unexpected keys; expected {list(properties)}")
        for key, item in value.items():
            validate(item, properties[key], f"{path}.{key}", depth=depth + 1)


def decision(raw, revision):
    if len(raw) > 60_000:
        raise ValueError("Proposal exceeds size limit")
    try:
        value = json.loads(raw, object_pairs_hook=unique_keys)
    except RecursionError as exc:
        raise ValueError("Proposal exceeds nesting limit") from exc
    validate(value, DECISION_SCHEMA)
    if value["revision"] != revision:
        raise ValueError(f"Stale revision; expected {revision}")
    if value["action"] != "execute":
        if set(value) != {"action", "reason", "revision"}:
            raise ValueError("Finish and block cannot include geometry operations")
        return value
    if not value.get("operations"):
        raise ValueError("Execute requires operations")
    for index, step in enumerate(value["operations"]):
        if step["op"] in MESH_ALIASES or step["op"] in {"mesh", "replace_mesh"}:
            step = value["operations"][index] = validate_mesh_step(step, index)
        params = step["params"]
        validate(params, OPERATIONS[step["op"]].parameters, f"operations[{index}]")
        if step["op"] == "create" and "segments" in params:
            minimum = 3 if params["kind"] in {"cone", "cylinder"} else 6 if params["kind"] == "sphere" else 8
            validate(params["segments"], integer(minimum, 64), f"operations[{index}].segments")
        if step["op"] == "implicit_mesh":
            from src.implicit_geometry import validate_nodes

            validate_nodes(params["nodes"])
        if "bounds" in params and any(a > b for a, b in zip(*params["bounds"])):
            raise ValueError("Region bounds must be ordered")
    if "optimize" in value:
        spec = value["optimize"]
        if spec["operation_index"] >= len(value["operations"]) or spec["low"] >= spec["high"]:
            raise ValueError("Invalid optimization range or operation index")
        step = value["operations"][spec["operation_index"]]
        key = spec["parameter"]
        schema = OPERATIONS[step["op"]].parameters["properties"].get(key, {})
        if key not in step["params"] or schema.get("type") != "number":
            raise ValueError("Optimization needs one explicitly supplied numeric parameter")
        validate(spec["low"], schema, key)
        validate(spec["high"], schema, key)
    return value
