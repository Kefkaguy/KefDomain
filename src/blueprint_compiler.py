"""Deterministic geometry-format compilation and bounded recovery.

This module never changes a requested shape to make an invalid mesh pass.
"""
import hashlib
import json
from copy import deepcopy

from src.procedural_mesh import InvalidFace, mesh_payload
from src.spatial_registry import MESH_ALIASES, MESH_FORMATS, CREATE_OPS, decision, normalize_mesh_step


def preflight(proposal):
    """Check geometric payloads before a Blender subprocess can be launched."""
    for index, step in enumerate(proposal.get("operations", [])):
        if step["op"] in {"mesh", "replace_mesh"}:
            try:
                mesh_payload(step["params"])
            except InvalidFace as exc:
                raise InvalidFace(f"operations[{index}]: {exc}") from exc
    return proposal


def compile_build(build, revision):
    return preflight(decision(json.dumps({"action":"execute", "revision":revision,
        "reason":"Compile executable blueprint", "operations":build}), revision))


def _numbers(value):
    if type(value) is float and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, dict):
        return {k:_numbers(v) for k,v in value.items()}
    return value


def operations_of(item):
    if not isinstance(item,dict):
        return []
    rows = item.get("operations",item.get("build",[]))
    return rows if isinstance(rows,list) else []


def batch_fingerprint(item):
    """Ignore envelope wording, aliases, numeric spelling and empty placeholders."""
    normalized = []
    for raw in operations_of(item):
        if not isinstance(raw,dict) or not isinstance(raw.get("params"),dict):
            normalized.append(raw)
            continue
        step = deepcopy(raw)
        try:
            public, params = normalize_mesh_step(step)
            step["op"] = MESH_ALIASES.get(public,(public,None))[0]
            step["params"] = params
        except (ValueError, TypeError, KeyError):
            step["op"] = MESH_ALIASES.get(step.get("op"),(step.get("op"),None))[0]
        normalized.append(step)
    body = {"revision":item.get("revision"), "operations":normalized,
            "constraints":item.get("constraints",{}), "optimize":item.get("optimize")}
    return hashlib.sha256(json.dumps(_numbers(body),sort_keys=True,
                                     separators=(",",":")).encode()).hexdigest()


def family(step):
    if not isinstance(step,dict) or not isinstance(step.get("params"),dict):
        return None
    op,p = step.get("op"),step["params"]
    if op in MESH_ALIASES:
        return MESH_ALIASES[op][1]
    if op in {"mesh","replace_mesh"}:
        for name,keys in MESH_FORMATS.items():
            if all(k in p and p[k] != [] for k in keys):
                return name
        for name,keys in MESH_FORMATS.items():
            if any(k in p and p[k] != [] for k in keys):
                return name
    if op in {"create","implicit_mesh","duplicate"}:
        return op
    return None


class RepairBudget:
    """Per-task/per-revision rejection history, with a required fallback family."""
    def __init__(self):
        self.states = {}

    def state(self,revision,task):
        return self.states.setdefault((revision,task),{
            "failures":0,"fingerprints":set(),"families":{},"avoid":{},"last":{}})

    def record(self,revision,task,item,feedback):
        state = self.state(revision,task)
        state["failures"] += 1
        rows = operations_of(item)
        if rows:
            state["fingerprints"].add(batch_fingerprint(item))
            index = feedback.get("operation_index")
            if type(index) is not int:
                # Schema diagnostics include the failing operation's index.
                import re
                hit = re.search(r"operations\[(\d+)\]",feedback.get("detail",""))
                index = int(hit.group(1)) if hit else 0
            if 0 <= index < len(rows):
                step = rows[index]
                kind = family(step)
                p = step.get("params",{}) if isinstance(step,dict) else {}
                target = p.get("id",p.get("target")) if isinstance(p,dict) else None
                # Only switch construction strategies for a specific geometry target.
                if kind and isinstance(target,str):
                    key = (target,kind)
                    count = state["families"].get(key,0)+1
                    state["families"][key] = count
                    if count >= 2:
                        state["avoid"].setdefault(target,set()).add(kind)
        state["last"] = {"detail":feedback.get("detail",feedback.get("code","Rejected")),
                         "operations":rows}
        return state["failures"]

    def guard(self,revision,task,item):
        state = self.state(revision,task)
        rows = operations_of(item)
        if rows and batch_fingerprint(item) in state["fingerprints"]:
            raise ValueError("Equivalent batch already rejected at this revision; change the failed construction parameters or strategy.")
        for step in rows:
            if not isinstance(step,dict) or not isinstance(step.get("params"),dict):
                continue
            kind = family(step)
            p = step["params"]
            target = p.get("id",p.get("target"))
            if isinstance(target,str) and kind in state["avoid"].get(target,set()):
                raise ValueError(f"{target}: construction strategy {kind} failed twice. Use a different representation appropriate to the required shape.")

    def context(self,revision,task):
        state = self.state(revision,task)
        return {"failures":state["failures"],
                "avoid":{name:sorted(kinds) for name,kinds in state["avoid"].items()},
                "last":state["last"]}
