"""Deterministic geometry-format compilation and bounded recovery.

This module never changes a requested shape to make an invalid mesh pass.
"""
import hashlib
import json
from copy import deepcopy

from src.procedural_mesh import InvalidFace, mesh_payload
from src.spatial_registry import (MESH_ALIASES, MESH_FORMATS, CREATE_OPS, MESH_INPUT,
    OPERATIONS, MeshFormatError, decision, normalize_mesh_step, validate)


def preflight(proposal):
    """Check geometric payloads before a Blender subprocess can be launched."""
    for index, step in enumerate(proposal.get("operations", [])):
        if step["op"] in {"mesh", "replace_mesh"}:
            try:
                mesh_payload(step["params"])
            except InvalidFace as exc:
                raise MeshFormatError(f"operations[{index}]: {exc}",index) from exc
    return proposal


def check_inputs(proposal, existing):
    """Check batch-local ordering and source identities before worker launch."""
    available = set(existing)
    for index, step in enumerate(proposal["operations"]):
        op, params = step["op"],step["params"]
        reads = [params[k] for k in ("target","source","surface") if k in params]
        reads.extend(n["source"] for n in params.get("nodes",[]) if n["kind"] == "mesh")
        missing = sorted(set(reads)-available)
        if missing:
            raise ValueError(f"operations[{index}]: referenced objects do not exist yet: {missing}")
        if op in CREATE_OPS:
            name = params["id"]
            if name in available:
                raise ValueError(f"operations[{index}]: object {name} already exists")
            available.add(name)
        elif op == "remove":
            available.remove(params["target"])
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
            if public in MESH_ALIASES:
                validate(params,OPERATIONS[public].parameters)
                points,faces = mesh_payload(params)
                if len(set(tuple(p) for p in points)) == len(points):
                    order = sorted(range(len(points)),key=lambda i:tuple(points[i]))
                    mapping = {old:new for new,old in enumerate(order)}
                    loops = []
                    for f in faces:
                        loop = tuple(mapping[i] for i in f)
                        loops.append(min(loop[i:]+loop[:i] for i in range(len(loop))))
                    step["params"] = {**{k:v for k,v in params.items() if k not in MESH_INPUT},
                                      "vertices":[list(points[i]) for i in order],
                                      "faces":[list(f) for f in sorted(loops)]}
        except (ValueError, TypeError, KeyError, IndexError):
            op = step.get("op")
            if isinstance(op,str):
                step["op"] = MESH_ALIASES.get(op,(op,None))[0]
        normalized.append(step)
    body = {"revision":item.get("revision"), "operations":normalized,
            "constraints":item.get("constraints",{}), "optimize":item.get("optimize")}
    return hashlib.sha256(json.dumps(_numbers(body),sort_keys=True,
                                     separators=(",",":")).encode()).hexdigest()


def family(step):
    if not isinstance(step,dict) or not isinstance(step.get("params"),dict):
        return None
    op,p = step.get("op"),step["params"]
    if not isinstance(op,str):
        return None
    if op in MESH_ALIASES:
        return MESH_ALIASES[op][1]
    if op in {"mesh","replace_mesh"}:
        for name,keys in MESH_FORMATS.items():
            if all(k in p and p[k] != [] for k in keys):
                return name
        for name,keys in MESH_FORMATS.items():
            if any(k in p and p[k] != [] for k in keys):
                return name
    if op == "create" and isinstance(p.get("kind"), str):
        return "create:"+p["kind"]
    if op in {"create","implicit_mesh","duplicate"}:
        return op
    return None


class RepairBudget:
    """Per-task/per-revision rejection history, with a required fallback family."""
    def __init__(self):
        self.states = {}

    def state(self,revision,task):
        return self.states.setdefault((revision,task),{
            "failures":0,"fingerprints":set(),"families":{},"avoid":{},"last":{},
            "deferred_seeded":False,"geometry_fingerprints":set()})

    def seed_deferred(self,revision,task,error):
        """Retain the known initial preflight failure; never retry it blindly."""
        if not error:
            return
        state = self.state(revision,task)
        if state["deferred_seeded"]:
            return
        state["deferred_seeded"] = True
        operations = json.loads(error["operations_json"])
        self.record(revision,task,{"revision":revision,"operations":operations},error)

    def record(self,revision,task,item,feedback):
        state = self.state(revision,task)
        state["failures"] += 1
        rows = operations_of(item)
        if rows:
            token = batch_fingerprint(item)
            state["fingerprints"].add(token)
            detail = str(feedback.get("detail",""))
            is_geometry = (feedback.get("code") in {"invalid_face","geometry_contract","support_preflight"}
                           or token in state["geometry_fingerprints"]
                           or "invalid array length" in detail and ".sections" in detail)
            if is_geometry:
                state["geometry_fingerprints"].add(token)
                index = feedback.get("operation_index")
                if type(index) is not int:
                    import re
                    hit = re.search(r"operations\[(\d+)\]",detail)
                    index = int(hit.group(1)) if hit else None
                selected = [rows[index]] if type(index) is int and 0 <= index < len(rows) else rows
                candidates = set()
                for step in selected:
                    kind = family(step)
                    p = step.get("params",{}) if isinstance(step,dict) else {}
                    target = p.get("id",p.get("target")) if isinstance(p,dict) else None
                    if kind and isinstance(target,str):
                        candidates.add((target,kind))
                invalid = {name for name,certificate in feedback.get("geometry_contracts",{}).items()
                           if certificate.get("status") != "certified"}
                if invalid:
                    candidates = {pair for pair in candidates if pair[0] in invalid}
                if len(candidates) == 1:
                    key = next(iter(candidates))
                    count = state["families"].get(key,0)+1
                    state["families"][key] = count
                    if count >= 2 or feedback.get("code") == "support_preflight":
                        state["avoid"].setdefault(key[0],set()).add(key[1])
        state["last"] = {"detail":str(feedback.get("detail",feedback.get("code","Rejected")))[:1000],
                         "operations_json":json.dumps(rows,ensure_ascii=True)[:1800]}
        return state["failures"]

    def guard(self,revision,task,item):
        state = self.state(revision,task)
        rows = operations_of(item)
        if rows:
            token = batch_fingerprint(item)
            if token in state["fingerprints"]:
                error = MeshFormatError if token in state["geometry_fingerprints"] else ValueError
                raise error("Equivalent batch already rejected at this revision; change the failed construction parameters or strategy.")
        for step in rows:
            if not isinstance(step,dict) or not isinstance(step.get("params"),dict):
                continue
            kind = family(step)
            p = step["params"]
            target = p.get("id",p.get("target"))
            if isinstance(target,str) and kind in state["avoid"].get(target,set()):
                raise ValueError(f"{target}: construction strategy {kind} is known to be incompatible or repeatedly failed. Use a different representation appropriate to the required shape.")

    def context(self,revision,task):
        state = self.state(revision,task)
        return {"failures":state["failures"],
                "avoid":{name:sorted(kinds) for name,kinds in state["avoid"].items()},
                "last":state["last"]}
