"""The frozen design contract and model-independent scoring and acceptance rules."""

import json
import math
import re

from src.scene_plan import unique_keys
from src.spatial_registry import array, enum, integer, number, record, validate

TEXT = {"type": "string", "minLength": 1, "maxLength": 600}
NAME = {"type": "string", "minLength": 1, "maxLength": 40}
RGB = array(number(0, 1), 3, 3)
VIEW = enum(*(f"orbit-{i}" for i in range(8)), "top", "bottom")
RULE_FIELDS = {
    "ground": {"part", "target", "tolerance"},
    "contact": {"part", "other", "tolerance"},
    "clearance": {"part", "other"},
    "extent": {"part", "axis", "target", "tolerance"},
    "ratio": {"part", "axis", "other_axis", "target", "tolerance"},
    "symmetry": {"part", "axis", "tolerance"},
    "triangles": {"target"},
    "flat": {"part"},
    "palette": {"part", "rgb", "tolerance"},
    "visual": {"question"},
    "reference": {"question", "view"},
}
CATEGORIES = {"triangles": "style", "flat": "style", "palette": "style",
              "visual": "spec", "reference": "reference"}
CHECK_FIELDS = {
    "part": NAME, "other": NAME, "axis": integer(0, 2), "other_axis": integer(0, 2),
    "target": number(), "tolerance": number(0, 10000), "rgb": RGB,
    "question": TEXT, "view": VIEW,
}
CHECK_SCHEMAS = {
    kind: record({"id": NAME, "kind": enum(kind), **{
        key: (number(1e-6, 10000) if key == "target" and kind in {"extent", "ratio", "triangles"}
              else CHECK_FIELDS[key])
        for key in sorted(fields)
    }})
    for kind, fields in RULE_FIELDS.items()
}
SPEC_SCHEMA = record({
    "version": integer(1, 1),
    "brief": TEXT,
    "parts": array(record({"id": NAME, "description": TEXT}), 1, 32),
    "checks": array({"oneOf": list(CHECK_SCHEMAS.values())}, 0, 48),
})
SPEC_ENVELOPE = record({**SPEC_SCHEMA["properties"], "checks": array({"type": "object"}, 0, 48)})
VISUAL_DRAFT = record({"question": TEXT})
REFERENCE_DRAFT = record({"question": TEXT, "view": VIEW})


def draft_schema(reference):
    return record({
        **SPEC_SCHEMA["properties"],
        "checks": array({"oneOf": [
            record({key: value for key, value in schema["properties"].items() if key != "id"})
            for kind, schema in CHECK_SCHEMAS.items() if kind not in {"visual", "reference"}
        ]}, 0, 32),
        "visual_checks": array(VISUAL_DRAFT, 1, 3),
    }, {"reference_check": REFERENCE_DRAFT} if reference else {})


def freeze_draft(raw, *, reference):
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    validate(spec, record({**SPEC_ENVELOPE["properties"], "visual_checks": array(VISUAL_DRAFT, 1, 3)},
                          {"reference_check": REFERENCE_DRAFT} if reference else {}))
    spec["checks"].extend({"kind": "visual", **row} for row in spec.pop("visual_checks"))
    comparison = spec.pop("reference_check", None)
    if comparison:
        spec["checks"].append({"kind": "reference", **comparison})
    validate(spec, SPEC_ENVELOPE)
    for i, rule in enumerate(spec["checks"], 1):
        rule["id"] = f"check_{i:02d}"
    return parse_spec(json.dumps(spec), reference=reference)


def parse_spec(raw, *, reference):
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    validate(spec, SPEC_ENVELOPE)
    for rule in spec["checks"]:
        kind = rule.get("kind")
        if not isinstance(kind, str) or kind not in CHECK_SCHEMAS:
            raise ValueError("Unknown spec check kind")
        validate(rule, CHECK_SCHEMAS[kind])
    for rows in (spec["parts"], spec["checks"]):
        ids = [row["id"] for row in rows]
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", name) for name in ids):
            raise ValueError("Spec IDs must be ASCII identifiers")
        if len({name.casefold() for name in ids}) != len(ids):
            raise ValueError("Duplicate spec ID")
    parts = {row["id"] for row in spec["parts"]}
    for rule in spec["checks"]:
        kind = rule["kind"]
        if any(rule[key] not in parts for key in ("part", "other") if key in rule):
            raise ValueError(f"{rule['id']}: references an undeclared part")
        if "other" in rule and rule["part"] == rule["other"]:
            raise ValueError(f"{rule['id']}: a relation needs two different parts")
        if kind == "ratio" and rule["axis"] == rule["other_axis"]:
            raise ValueError(f"{rule['id']}: a ratio needs two different axes")
        if kind == "reference" and not reference:
            raise ValueError("A reference check requires a reference image")
    return spec


def issue(id_, kind, severity, detail, *, measured=None, unresolved=False):
    return {"id": id_, "kind": kind, "category": CATEGORIES.get(kind, "geometry"),
            "severity": severity, "status": "unresolved" if unresolved else
            ("failed" if severity > 0 else "passed"), "detail": detail, "measured": measured}


def penalty(error, tolerance, scale):
    excess = error - tolerance
    if excess <= 1e-6:
        return 0.
    return excess / (excess + max(scale, .001))


def measure(rule, objects, facts, verdicts):
    kind, name = rule["kind"], rule.get("part")
    obj = objects.get(name)
    if kind in {"visual", "reference"}:
        verdict = verdicts.get(rule["id"])
        return (float(not verdict["yes"]), verdict["detail"], False) if verdict else (
            1., "Visual evidence has no valid verdict", True)
    if name and (not obj or obj["hidden"] or not obj["evaluated"]["bounds"]):
        return 1., "Required mesh is missing or hidden", True
    value = facts["rules"].get(rule["id"])
    if kind == "triangles":
        count = sum(row["evaluated"]["triangles"] for row in objects.values() if not row["hidden"])
        return penalty(count, rule["target"], rule["target"]), count, False
    if kind == "flat":
        return (value if value is not None else 1.), value, value is None
    if kind == "clearance":
        return float(value is not False), value, value is None
    if kind in {"contact", "symmetry", "palette"}:
        if value is None:
            return 1., None, True
        raw = value["gap"] if kind == "contact" else value
        return penalty(raw, rule["tolerance"], rule["tolerance"]), value, False
    low, high = obj["evaluated"]["bounds"]
    if kind == "ground":
        actual = low[2]
    else:
        actual = high[rule["axis"]] - low[rule["axis"]]
        if kind == "ratio":
            other = rule["other_axis"]
            if high[other] - low[other] <= 1e-6:
                return 1., None, True
            actual /= high[other] - low[other]
    error = abs(actual - rule["target"])
    return penalty(error, rule["tolerance"], max(rule["tolerance"], abs(rule["target"]))), actual, False


def evaluate(spec, result, verdicts):
    objects = {name: row for name, row in result["scene"]["objects"].items() if row["type"] == "MESH"}
    facts = result["design"]
    checks = []
    for part in spec["parts"]:
        obj = objects.get(part["id"])
        present = obj and not obj["hidden"] and obj["evaluated"]["triangles"]
        checks.append(issue(f"part/{part['id']}", "presence", 0. if present else 1.,
                            f"Visible solid part {part['id']}"))
    invalid = []
    for name, obj in objects.items():
        mesh = obj["evaluated"]
        if obj["hidden"]:
            continue
        if (not mesh["closed_oriented"] or (mesh["signed_volume"] or 0) <= 0
                or mesh["degenerate_triangles"] or mesh["collapsed_edges"]):
            invalid.append(name)
    checks.append(issue("scene/solids", "solids", float(len(invalid)),
                        "Visible meshes must be outward-facing closed solids", measured=invalid))
    for rule in spec["checks"]:
        severity, measured, unknown = measure(rule, objects, facts, verdicts)
        checks.append(issue(f"rule/{rule['id']}", rule["kind"], severity,
                            rule.get("question") or rule["kind"], measured=measured, unresolved=unknown))
    failures = sorted((c for c in checks if c["status"] != "passed"),
                      key=lambda c: (-c["severity"], c["id"]))
    return {"loss": math.fsum(c["severity"] for c in checks), "checks": checks, "failures": failures}


def acceptance(before, after):
    old = {c["id"]: c for c in before["checks"]}
    new = {c["id"]: c for c in after["checks"]}
    if old.keys() != new.keys():
        raise ValueError("Candidate changed the frozen check set")
    regressions = [name for name, check in new.items()
                   if check["severity"] > old[name]["severity"] + 1e-8
                   or (check["status"] == "unresolved" and old[name]["status"] != "unresolved")]
    old_invalid = set(old["scene/solids"]["measured"])
    regressions.extend(f"solid/{name}" for name in new["scene/solids"]["measured"]
                       if name not in old_invalid)
    if regressions:
        return False, "regressed " + ", ".join(regressions)
    if after["loss"] >= before["loss"] - 1e-8:
        return False, "no improvement in total measured loss"
    return True, "measured loss decreased with no check regression"
