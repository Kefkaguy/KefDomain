"""Discoverable operation contracts and validation shared by host and Blender."""

import json
import math
from dataclasses import dataclass, replace

from src.procedural_mesh import InvalidFace, mesh_payload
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
DEFAULT_SPAN_TOLERANCE = .001
SPAN = record({
    "object": ID, "start": ID, "end": ID,
    "start_at": array(number(0, 1), 3, 3),
    "end_at": array(number(0, 1), 3, 3),
}, {"tolerance": number(.000001, 1)})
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
        {"id": ID, "kind": enum("box", "sphere", "icosphere", "cylinder", "cone", "frustum", "plane")},
        {**TRANSFORM, "segments": integer(3, 64), "top_ratio": number(.000001, 1),
         "rgba": COLOR, "span": array(SPAN, 1, 1)}), "Unused id", "Add one object", "Mesh exists",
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
    "cut_loft": Operation("Subtract a temporary closed profile loft, leaving only the edited target", record(
        {"target": ID, "profile": MESH_INPUT["profile"], "sections": MESH_INPUT["sections"]},
        {**TRANSFORM, "surface_snap": BOOL}), "Static closed target and intersecting loft", "Bake exact difference",
        "Target volume decreases", space="local XY profile extruded along Z, world transform"),
    "boolean": Operation("Bake Blender Exact union, intersection or difference, keeping the source", record(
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

# Explicit model-facing representations. Lower them to the existing worker
# operations after validating their own required/exclusive fields.
MESH_FORMATS = {
    "raw_mesh": ("vertices", "faces"),
    "loft_mesh": ("profile", "sections"),
    "sweep_mesh": ("path", "radii"),
}
MESH_ALIASES = {}
for name, fields in MESH_FORMATS.items():
    required = {key: MESH_INPUT[key] for key in fields}
    extra = {"sides": MESH_INPUT["sides"]} if name == "sweep_mesh" else {}
    for public, internal, identity in ((name, "mesh", "id"),
            ("replace_" + name, "replace_mesh", "target")):
        optional = {**extra, **(TRANSFORM if internal == "mesh" else {})}
        if internal == "mesh":
            optional["rgba"] = COLOR
        OPERATIONS[public] = replace(OPERATIONS[internal],
            description=("Create" if internal == "mesh" else "Replace") +
                        f" geometry using {name} ({', '.join(fields)})",
            parameters=record({identity: ID, **required}, optional),
            preconditions="Exactly the declared representation; no other mesh fields")
        MESH_ALIASES[public] = (internal, name)

# Both branch histories used explicit names. Keep all names readable, but
# advertise one set to the model rather than duplicate equivalent choices.
for alias, original in {
    "create_raw_mesh":"raw_mesh", "create_loft":"loft_mesh",
    "create_sweep":"sweep_mesh", "replace_loft":"replace_loft_mesh",
    "replace_sweep":"replace_sweep_mesh",
}.items():
    OPERATIONS[alias] = OPERATIONS[original]
    MESH_ALIASES[alias] = MESH_ALIASES[original]

CREATE_OPS = frozenset({"create", "mesh", "implicit_mesh", "duplicate",
                       *(name for name,(internal,_) in MESH_ALIASES.items() if internal == "mesh")})
MODEL_OPS = tuple(op for op in OPERATIONS if op not in {
    "mesh","replace_mesh","raw_mesh","loft_mesh","sweep_mesh","replace_loft_mesh","replace_sweep_mesh"})

class MeshFormatError(InvalidFace):
    """Unexecutable mesh syntax or geometry payload, before solid certification."""
    def __init__(self, detail, operation_index=None):
        super().__init__(detail)
        self.operation_index = operation_index


def normalize_mesh_step(step):
    """Repair only lossless/unambiguous syntax; never invent missing geometry."""
    op, params = step["op"], step["params"]
    if op not in MESH_ALIASES and op not in {"mesh", "replace_mesh"}:
        return op, params
    # Empty placeholders are not alternate geometric data. Nonempty fields
    # are never discarded, even if a different representation is complete.
    for key in MESH_INPUT:
        if key in params and params[key] in (None,[]):
            params.pop(key)
    # The local XY profile may explicitly repeat its first point at the end.
    profile = params.get("profile")
    if isinstance(profile,list) and len(profile) >= 4 and profile[0] == profile[-1]:
        params["profile"] = profile[:-1]
    if isinstance(params.get("profile"),list):
        points = params["profile"]
        if points and all(isinstance(p,list) and len(p) == 3 and type(p[2]) in (int,float) and p[2] == 0 for p in points):
            params["profile"] = [p[:2] for p in points]
    sections = params.get("sections")
    if isinstance(sections,list):
        for section in sections:
            if not isinstance(section,dict):
                continue
            scale = section.get("scale")
            if type(scale) in (int,float):
                section["scale"] = [scale,scale]
            elif isinstance(scale,list) and len(scale) == 1:
                section["scale"] = [scale[0],scale[0]]
            elif isinstance(scale,list) and len(scale) == 3 and type(scale[2]) in (int,float) and (scale[2] == 1 or scale[0] == scale[1] == scale[2]):
                # A unit Z or an explicit uniform XYZ scale is redundant for an XY profile.
                section["scale"] = scale[:2]

    path = params.get("path")
    radii = params.get("radii")
    if isinstance(path,list) and 2 <= len(path) <= 24:
        if type(radii) in (int,float):
            params["radii"] = [radii]*len(path)
        elif isinstance(radii,list) and len(radii) == 1:
            params["radii"] = radii*len(path)
    internal, chosen = MESH_ALIASES.get(op,(op,None))
    keys = set(params) & set(MESH_INPUT)
    complete = [name for name,required in MESH_FORMATS.items() if set(required) <= keys]
    if chosen is None:
        if len(complete) != 1:
            raise InvalidFace("Choose exactly one representation: raw_mesh(vertices,faces), "
                              "loft_mesh(profile,sections), or sweep_mesh(path,radii). "
                              f"Supplied mesh fields: {sorted(keys)}")
        chosen = complete[0]
    if (chosen == "loft_mesh" and isinstance(params.get("profile"),list)
            and type(params.get("sides")) is int and params["sides"] == len(params["profile"])):
        params.pop("sides")
        keys.discard("sides")
    required = set(MESH_FORMATS[chosen])
    permitted = required | ({"sides"} if chosen == "sweep_mesh" else set())
    if not required <= keys or keys-permitted:
        raise InvalidFace(f"{chosen}: missing {sorted(required-keys)}, incompatible fields "
                          f"{sorted(keys-permitted)}. Use only {sorted(permitted)}")
    public = chosen if internal == "mesh" else "replace_"+chosen
    return public,params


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
        if key not in MODEL_OPS:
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
        "For a capped taper use kind=frustum with top_ratio in (0,1]; "
        "scale sets bottom diameter and height; top_ratio is top/bottom diameter. "
        "Use create_loft with profile:[[x,y],...] and sections:[{center:[x,y,z],scale:[sx,sy]},...]. "
        "Example: {op:'create_loft',params:{id:'Part',profile:[[-1,-1],[1,-1],[1,1],[-1,1]],"
        "sections:[{center:[0,0,0],scale:[1,1]},{center:[0,0,3],scale:[0.6,0.6]}]}}. "
        "Scale is XY only; center sets height. Do not send path/radii, sides, vertices or faces for create_loft. "
        "For radial taper or bent shapes use create_sweep: {op:'create_sweep',params:{id:'Part',"
        "path:[[0,0,0],[0,0,3]],radii:[1,0.6],sides:8}}. "
        "Use create_raw_mesh only when explicit vertices/faces are necessary. Replacement variants use target, not id. "
        "Use create_loft, create_sweep, create_raw_mesh and replace_loft, replace_sweep, replace_raw_mesh. Never use legacy mesh or replace_mesh in new proposals. Do not populate unused fields. "
        "create and explicit mesh creation ops accept optional rgba:[r,g,b,a] to assign all faces during creation. "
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
            raise ValueError(f"{path}: got {value[:80]!r}, expected one of {schema['enum']}")
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 600):
            raise ValueError(f"{path}: invalid string length")
    if kind == "array":
        if not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError(f"{path}: invalid array length; expected {schema['minItems']}..{schema['maxItems']}, got {len(value)}")
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]", depth=depth + 1)
    if kind == "object" and "properties" in schema:
        properties = schema["properties"]
        extra = sorted(set(value) - properties.keys())
        missing = sorted(set(schema["required"]) - value.keys())
        if extra or missing:
            raise ValueError(f"{path}: missing={missing}, unexpected={extra}; allowed={list(properties)}")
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
        is_mesh = step["op"] in MESH_ALIASES or step["op"] in {"mesh","replace_mesh"}
        try:
            public, params = normalize_mesh_step(step)
            validate(params, OPERATIONS[public].parameters, f"operations[{index}]")
            if is_mesh or public == "cut_loft":
                mesh_payload(params)
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            if is_mesh:
                raise MeshFormatError(f"operations[{index}]: {exc}",index) from exc
            raise
        if public in MESH_ALIASES:
            step["op"] = MESH_ALIASES[public][0]
        if step["op"] == "create":
            if ("top_ratio" in params) != (params["kind"] == "frustum"):
                raise ValueError("frustum requires top_ratio; other primitives do not accept it")
            for rule in params.get("span", []):
                rule.setdefault("tolerance", DEFAULT_SPAN_TOLERANCE)
                if (params["kind"] not in {"box", "cylinder"} or rule["object"] != params["id"]
                        or len({rule["object"], rule["start"], rule["end"]}) != 3):
                    raise ValueError("span must fit this box or cylinder between two distinct parents")
        if step["op"] == "create" and "segments" in params:
            minimum = 3 if params["kind"] in {"cone", "cylinder", "frustum"} else 6 if params["kind"] == "sphere" else 8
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
