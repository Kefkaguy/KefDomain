"""Resolve scene identifiers at the runner boundary and retain actionable feedback."""

import json
from copy import deepcopy

from src.scene_plan import unique_keys
from src.spatial_registry import DECISION_SCHEMA, decision


def recovery_decision_schema():
    """The local model can stop or act after repeating a measurement."""
    schema = deepcopy(DECISION_SCHEMA)
    schema["properties"]["action"]["enum"] = ["execute", "block"]
    return schema


def measurement_key(name, parameters, feedback):
    """Rays reaching the same surface point provide the same placement evidence."""
    if name == "surface_query" and isinstance(feedback, dict) and feedback.get("hit"):
        return (name, parameters["target"], tuple(round(x, 9) for x in feedback["point"]))
    return name, json.dumps(parameters, sort_keys=True)


def parse_action(raw):
    item = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(item, dict) or not isinstance(item.get("action"), str):
        raise TypeError("A response must be a JSON object with an action field")
    return item


class ObjectNames:
    def __init__(self, objects):
        self.native = {obj["id"]: obj["metadata"]["native_id"] for obj in objects
                       if obj["metadata"].get("native_id")}
        self.persistent = {name: ident for ident, name in self.native.items()}

    def resolve(self, value):
        return self.native.get(value, value) if isinstance(value, str) else value

    def proposal(self, item, revision):
        # Validate before mapping to avoid accepting unknown parameters or shapes.
        proposal = deepcopy(decision(json.dumps(item), revision))
        for step in proposal.get("operations", []):
            params = step["params"]
            for key in ("target", "surface", "source"):
                if key in params:
                    params[key] = self.resolve(params[key])
            for rule in params.get("span", []):
                for key in ("start", "end"):
                    rule[key] = self.resolve(rule[key])
            for node in params.get("nodes", []):
                if node["kind"] == "mesh":
                    node["source"] = self.resolve(node["source"])
        constraints = proposal.get("constraints", {})
        for key in ("protected", "preserve_topology", "no_self_intersection"):
            if key in constraints:
                constraints[key] = [self.resolve(v) for v in constraints[key]]
        for key in ("max_displacement", "max_edge_strain"):
            if key in constraints:
                constraints[key]["objects"] = [self.resolve(v) for v in constraints[key]["objects"]]
        if "no_collision" in constraints:
            constraints["no_collision"] = [[self.resolve(v) for v in pair]
                                           for pair in constraints["no_collision"]]
        for key in ("min_clearance", "contact"):
            for row in constraints.get(key, []):
                for field in ("target", "surface"):
                    if field in row:
                        row[field] = self.resolve(row[field])
                if "objects" in row:
                    row["objects"] = [self.resolve(v) for v in row["objects"]]
        for obj in proposal.get("optimize", {}).get("objectives", []):
            obj["objects"] = [self.resolve(v) for v in obj["objects"]]
        return proposal

    def arguments(self, args):
        if not isinstance(args, dict):
            raise TypeError("Expected arguments in a JSON object")
        result = dict(args)
        for key in ("object_id", "other_id", "subject", "target"):
            name = result.get(key)
            if isinstance(name, str):
                result[key] = self.persistent.get(name, name)
        ids = result.get("object_ids")
        if isinstance(ids, list) and all(isinstance(name, str) for name in ids):
            result["object_ids"] = [self.persistent.get(name, name) for name in ids]
        return result


def summarize_batch(result):
    keys = ("status", "code", "detail", "operation_index", "revision", "geometry_contracts", "support_diagnostic")
    summary = {key: result[key] for key in keys if key in result}
    if result["status"] == "accepted":
        summary["changed"] = {name: row["status"] for name, row in result["changes"].items()}
        summary["measurements"] = [row for row in result["operations"] if "measurement" in row]
    return summary
