"""Dependency-ordered construction milestones and measured completion checks."""

import json
from copy import deepcopy

from src.blueprint_compiler import check_inputs, compile_build
from src.spatial_registry import (
    CREATE_OPS,
    DECISION_SCHEMA,
    DEFAULT_SPAN_TOLERANCE,
    ID,
    MODEL_OPS,
    SPAN,
    MeshFormatError,
    array,
    enum,
    integer,
    number,
    record,
    validate,
)

TASK = record({
    "id": ID,
    "goal": {"type": "string", "minLength": 1, "maxLength": 240},
    "objects": array(ID, 0, 12),
    "strategy": enum("primitive", "mesh", "implicit_mesh", "edit", "mixed"),
}, {
    "build": {**DECISION_SCHEMA["properties"]["operations"], "minItems": 0},
    "after": array(ID, 0, 8),
    "parent": ID,
    "geometry": array(record({"object": ID, "kind": enum("solid", "surface")}), 0, 12),
    "closed": array(ID, 0, 12),
    "material": array(ID, 0, 12),
    "alignment": array(record({"object": ID, "axis": integer(0, 2),
                                "min_ratio": number(.000001, 1000)}), 0, 12),
    "span": array(SPAN, 0, 12),
    "attachment": array(record({
        "object": ID, "to": ID, "path": array(array(number(), 3, 3), 2, 32),
        "at": number(0, 1), "anchor": array(number(), 3, 3),
        "up": array(number(), 3, 3), "direction": array(number(), 3, 3),
        "tolerance": number(.000001, 1),
    }), 0, 12),
    "surface_attachment": array(record({"child": ID, "parent": ID,
        "anchor": array(number(0, 1), 3, 3), "at": array(number(0, 1), 3, 3),
        "tolerance": number(.000001, 1)}, {"inset": number(0, 100)}), 0, 12),
    "support": array(record({"upper": ID, "lower": ID, "tolerance": number(.000001, 1),
                              "max_overlap": number(0, 10000)},
                             {"uv": array(number(0, 1), 2, 2),
                              "min_fraction": number(.000001, 1)}), 0, 12),
    "contact": array(record({"objects": array(ID, 2, 2),
                             "tolerance": number(0.000001, 1)}), 0, 8),
})
PLAN = record({"action": enum("plan"), "revision": integer(0, 100),
               "tasks": array(TASK, 1, 16)})
BLUEPRINT_PLAN = deepcopy(PLAN)
BLUEPRINT_PLAN["properties"]["tasks"]["items"]["required"].append("build")
MODEL_BLUEPRINT_PLAN = deepcopy(BLUEPRINT_PLAN)
MODEL_BLUEPRINT_PLAN["properties"]["tasks"]["items"]["properties"]["build"]["items"]["properties"]["op"] = enum(*MODEL_OPS)
VERIFY = record({"action": enum("verify"), "revision": integer(0, 100), "task": ID})
CREATES = {"create", "mesh", "implicit_mesh", "duplicate"}


def schedule_relationships(tasks):
    """Resolve forward references to declared objects before milestone validation.

    Explicit task dependencies and repeated edits keep their original semantics.
    Contacts are checked at the earliest available task at or after their declaration.
    Support is assigned to the writable upper object and orders its lower prerequisite.
    No relationship is silently deleted and unknown endpoints remain errors.
    """
    by_id = {}
    owner = {}
    dependencies = {}
    previous = {}
    for task in tasks:
        name = task["id"]
        if name in by_id or set(task.get("after", [])) - by_id.keys() or (
                task.get("parent") and task["parent"] not in by_id):
            raise ValueError("Task IDs must be unique; dependencies and parents must occur earlier")
        by_id[name] = task
        dependencies[name] = set(task.get("after", []))
        if task.get("parent"):
            dependencies[name].add(task["parent"])
        for part in task["objects"]:
            if part in previous:
                dependencies[name].add(previous[part])
            owner.setdefault(part, name)
            previous[part] = name

    moves = []

    def resolve_endpoint(value, task):
        if value in owner:
            return value
        # A singleton task ID or uniquely case-matched object is unambiguous.
        candidates = {part for part in owner if part.casefold() == value.casefold()}
        if value in by_id and len(by_id[value]["objects"]) == 1:
            candidates.add(by_id[value]["objects"][0])
        if len(candidates) == 1:
            actual = next(iter(candidates))
            moves.append({"kind":"endpoint_alias","task":task,"from":value,"to":actual})
            return actual
        return value

    def endpoints(a,b,kind,task):
        unknown = sorted({a,b} - owner.keys())
        if a == b or unknown:
            raise ValueError(f"{task}: {kind} needs distinct declared object names; "
                             f"got {a!r}, {b!r}; unknown={unknown}; "
                             f"declared={sorted(owner)}")

    contacts = []
    supports = []
    surface_rules = []
    for task in tasks:
        name = task["id"]
        for rule in task.get("span", []):
            rule.setdefault("tolerance", DEFAULT_SPAN_TOLERANCE)
            child = resolve_endpoint(rule["object"], name)
            if child not in task["objects"]:
                raise ValueError(f"{name}: span must move a declared task object")
            rule["object"] = child
            for key in ("start", "end"):
                parent = resolve_endpoint(rule[key], name)
                endpoints(child, parent, "span", name)
                rule[key] = parent
                if owner[parent] != name:
                    dependencies[name].add(owner[parent])
            if rule["start"] == rule["end"]:
                raise ValueError(f"{name}: span requires two different parents")
        for relation in task.pop("contact", []):
            a,b = (resolve_endpoint(v,name) for v in relation["objects"])
            endpoints(a,b,"contact",name)
            relation["objects"] = [a,b]
            contacts.append((name,relation))
        for rule in task.pop("support", []):
            upper,lower = (resolve_endpoint(rule[k],name) for k in ("upper","lower"))
            endpoints(upper,lower,"support",name)
            rule.update(upper=upper,lower=lower)
            target = name if upper in task["objects"] else owner[upper]
            prerequisite = owner[lower]
            if prerequisite != target:
                dependencies[target].add(prerequisite)
            supports.append((target,rule))
        for rule in task.get("attachment", []):
            upper, lower = (resolve_endpoint(rule[k], name) for k in ("object", "to"))
            endpoints(upper, lower, "attachment", name)
            if upper not in task["objects"]:
                raise ValueError(f"{name}: attachment must move a declared task object")
            if any(r["upper"] == upper for _, r in supports):
                raise ValueError(f"{name}: choose structural attachment or resting support for {upper}")
            rule.update(object=upper, to=lower)
            from src.spatial_synthesis import path_position

            path_position(rule["path"], rule["at"])
            if not any(rule["up"]) or not any(rule["direction"]):
                raise ValueError(f"{name}: attachment axes must be nonzero")
            if owner[lower] != name:
                dependencies[name].add(owner[lower])

        for rule in task.pop("surface_attachment", []):
            child,parent = (resolve_endpoint(rule[k],name) for k in ("child","parent"))
            endpoints(child,parent,"surface attachment",name)
            rule.update(child=child,parent=parent)
            target = name if child in task["objects"] else owner[child]
            if owner[parent] != target:
                dependencies[target].add(owner[parent])
            surface_rules.append((target,rule))
    attached = [r["object"] for task in tasks for r in task.get("attachment", [])]
    attached += [r["object"] for task in tasks for r in task.get("span", [])]
    attached += [r["child"] for _,r in surface_rules]
    if set(attached) & {r["upper"] for _, r in supports}:
        raise ValueError("Choose structural attachment or resting support, never both for one object")
    if len(attached) != len(set(attached)):
        raise ValueError("Structural attachments require one parent rule per object")
    # A support-induced reorder must not put a blueprint ahead of its source.
    for task in tasks:
        name = task["id"]
        for step in task.get("build", []):
            p = step["params"]
            reads = [p.get("source"),p.get("surface"),p.get("target")]
            if isinstance(p.get("span"), list):
                reads.extend(rule.get(key) for rule in p["span"] if isinstance(rule, dict)
                             for key in ("start", "end"))
            nodes = p.get("nodes", [])
            if isinstance(nodes,list):
                reads.extend(node.get("source") for node in nodes
                             if isinstance(node,dict) and node.get("kind") == "mesh")
            for part in reads:
                if isinstance(part,str) and part in owner and owner[part] != name:
                    dependencies[name].add(owner[part])

    pending = list(by_id)
    ordered = []
    done = set()
    while pending:
        name = next((key for key in pending if dependencies[key] <= done), None)
        if name is None:
            raise ValueError("Support or blueprint dependency cycle: " + ", ".join(pending))
        pending.remove(name)
        done.add(name)
        ordered.append(by_id[name])
    positions = {task["id"]: i for i,task in enumerate(ordered)}
    for task in ordered:
        task["after"] = sorted(dependencies[task["id"]], key=positions.get)
    for name,relation in contacts:
        a,b = relation["objects"]
        target = max((name,owner[a],owner[b]), key=positions.get)
        rows = by_id[target].setdefault("contact", [])
        # Keep different tolerances as independent constraints.
        if relation not in rows:
            rows.append(relation)
        if name != target:
            moves.append({"kind":"contact","from":name,"to":target,"objects":[a,b]})
    for target,rule in supports:
        rows = by_id[target].setdefault("support", [])
        if rule not in rows:
            rows.append(rule)
    for target,rule in surface_rules:
        by_id[target].setdefault("surface_attachment", []).append(rule)
    for task in ordered:
        moving = {}
        for child, parents in placement_dependencies(task):
            if child in moving:
                raise ValueError(f"{child}: choose only one automatic placement")
            moving[child] = set(parents)
        while moving:
            ready = [child for child, parents in moving.items() if parents.isdisjoint(moving)]
            if not ready:
                raise ValueError(f"{task['id']}: cyclic placement rules for {sorted(moving)}")
            for child in ready:
                del moving[child]
        if (len(task.get("contact", [])) > 8 or len(task.get("support", [])) > 12
                or len(task.get("surface_attachment", [])) > 12):
            raise ValueError(f"{task['id']}: too many compiled relationships for one milestone")
    return ordered,moves


def placement_dependencies(task):
    for rule in task.get("span", []):
        yield rule["object"], (rule["start"], rule["end"])
    for kind, child, parent in (("attachment", "object", "to"),
                                ("surface_attachment", "child", "parent"),
                                ("support", "upper", "lower")):
        for rule in task.get(kind, []):
            yield rule[child], (rule[parent],)


def required_contacts(task):
    """Keep the worker and milestone checks on the same contact tolerances."""
    yield from task.get("contact", [])
    for rule in task.get("span", []):
        for key in ("start", "end"):
            yield {"objects": [rule["object"], rule[key]], "tolerance": rule["tolerance"]}


def checkpoint_contacts(task):
    yield from required_contacts(task)
    for kind, child, parent in (("attachment", "object", "to"),
                                ("surface_attachment", "child", "parent"),
                                ("support", "upper", "lower")):
        for rule in task.get(kind, []):
            yield {"objects": [rule[child], rule[parent]], "tolerance": rule["tolerance"]}


class ConstructionPlan:
    def __init__(self, proposal, revision, *, require_blueprints=False, existing=(), allow_partial=False):
        validate(proposal, BLUEPRINT_PLAN if require_blueprints else PLAN)
        if proposal["revision"] != revision:
            raise ValueError(f"Plan revision must be {revision}")
        self.tasks, self.relationship_moves = schedule_relationships(deepcopy(proposal["tasks"]))
        earlier, objects = set(), set()
        self.contracts = {}
        self.blueprint_errors = {}
        known = set(existing)
        for task in self.tasks:
            name = task["id"]
            parts = task["objects"]
            after = task.get("after", [])
            parent = task.get("parent")
            if name in earlier or set(after) - earlier or parent and parent not in earlier:
                raise ValueError("Task IDs must be unique; dependencies and parents must occur earlier")
            if len(set(parts)) != len(parts):
                raise ValueError(f"{name}: duplicate object names")
            if not parts and not (after or task.get("contact") or task.get("support")):
                raise ValueError(f"{name}: an assembly-only task needs dependencies or measured contact")
            explicit = task.get("geometry", [])
            if (len({row["object"] for row in explicit}) != len(explicit)
                    or any(row["object"] not in parts for row in explicit)):
                raise ValueError(f"{name}: geometry contracts require distinct task object names")
            kinds = {row["object"]: row["kind"] for row in explicit}
            normalized = []
            for part in parts:
                kind = kinds.get(part, self.contracts.get(part, "solid"))
                if part in self.contracts and self.contracts[part] != kind:
                    raise ValueError(f"{part}: conflicting geometry contracts between tasks")
                if part in task.get("closed", []) and kind != "solid":
                    raise ValueError(f"{part}: closed requirement conflicts with surface contract")
                self.contracts[part] = kind
                normalized.append({"object": part, "kind": kind})
            task["geometry"] = normalized
            for field in ("closed", "material"):
                if set(task.get(field, [])) - set(parts):
                    raise ValueError(f"{name}: {field} must refer to this task's objects")
            objects.update(parts)
            for relation in task.get("contact", []):
                a, b = relation["objects"]
                if a == b or {a, b} - objects:
                    raise ValueError(f"{name}: contact requires two known, distinct objects")
            for rule in task.get("alignment", []):
                if rule["object"] not in parts:
                    raise ValueError(f"{name}: alignment must target a task object")
            for rule in task.get("support", []):
                if rule["upper"] == rule["lower"] or {rule["upper"], rule["lower"]} - objects:
                    raise ValueError(f"{name}: support requires distinct known objects")
            if task.get("build"):
                # Validate identity/scope before deferring any bad geometry payload.
                entries = []
                for step in task["build"]:
                    op, params = step["op"], step["params"]
                    if op == "surface_query":
                        continue
                    target = params.get("id") if op in CREATE_OPS else params.get("target")
                    if target not in parts:
                        raise ValueError(f"{name}: blueprint may only edit its declared objects")
                    if op in CREATE_OPS:
                        entries.append(target)
                if require_blueprints and (len(entries) != len(set(entries)) or set(entries) & known):
                    raise ValueError(f"{name}: executable build must create every new declared object exactly once")
                try:
                    compiled = compile_build(task["build"],revision)
                    if require_blueprints:
                        check_inputs(compiled,known)
                except (ValueError,TypeError,KeyError) as exc:
                    if not allow_partial:
                        raise
                    # Keep the task and all its obligations; only the invalid batch
                    # is deferred. Other milestones can still execute.
                    self.blueprint_errors[name] = {"detail":str(exc),"operations_json":json.dumps(task["build"]),
                        "code":"invalid_face" if isinstance(exc,MeshFormatError) else "invalid_blueprint",
                        "operation_index":getattr(exc,"operation_index",None)}
                    task["build"] = []
                else:
                    task["build"] = compiled["operations"]
            known.update(parts)
            earlier.add(name)
        self.completed = {}
        self.repair_scopes = {}
        self.repair_revisions = {}
        self.last_diagnostics = {}
        self.procedural_history = []
        self.explicit_blueprints = set()
        self.allow_partial = allow_partial
        self.pending_blueprints = {}
        if require_blueprints:
            self.require_blueprints(existing, allow_partial=allow_partial)

    @property
    def active(self):
        return next((task for task in self.tasks if task["id"] not in self.completed), None)

    def snapshot(self):
        active = self.active
        return {"tasks": self.tasks, "completed": self.completed,
                "geometry_contracts": self.contracts,
                "active": active["id"] if active else None,
                "active_objects": self.allowed(active) if active else [],
                "relationship_moves": self.relationship_moves,
                "procedural_history": self.procedural_history,
                "pending_blueprints": self.pending_blueprints,
                "blueprint_errors": self.blueprint_errors}

    def automatic_proposal(self, revision, attempted):
        task = self.active
        if (not task or not task.get("build") or task["id"] in attempted
                or (task["id"] in self.repair_revisions and task["id"] not in self.explicit_blueprints)):
            return None
        return {"action":"execute","revision":revision,
                "reason":f"Compile declared spatial blueprint: {task['id']}",
                "operations":deepcopy(task["build"])}

    def model_snapshot(self):
        state = self.snapshot()
        state.pop("procedural_history", None)
        state["blueprint_errors"] = ({self.active["id"]: self.blueprint_errors[self.active["id"]]}
                                     if self.active and self.active["id"] in self.blueprint_errors else {})
        state["tasks"] = [{k:v for k,v in task.items() if k != "build"}
                          for task in self.tasks]
        return state

    def record_accepted(self, proposal, revision):
        """Keep exact accepted construction/repair parameters for replay and inspection."""
        if self.active:
            self.blueprint_errors.pop(self.active["id"],None)
            self.explicit_blueprints.discard(self.active["id"])
            for step in proposal["operations"]:
                for rule in step["params"].get("span", []):
                    spans = self.active.setdefault("span", [])
                    if rule not in spans:
                        spans.append(deepcopy(rule))
        self.procedural_history.append({"revision": revision,
            "task": self.active["id"] if self.active else None,
            "operations": deepcopy(proposal["operations"])})

    def require_blueprints(self, existing_names, *, allow_partial=False):
        known = set(existing_names)
        for task in self.tasks:
            new = set(task["objects"]) - known
            entries = [step["params"]["id"] for step in task.get("build", []) if step["op"] in CREATES]
            created = set(entries)
            if created - new or len(entries) != len(created) or (not allow_partial and new != created):
                raise ValueError(f"{task['id']}: executable build must create every new declared object exactly once; missing={sorted(new-created)}, unexpected={sorted(created-new)}")
            if new - created:
                self.pending_blueprints[task["id"]] = sorted(new-created)
            known.update(new)

    def missing_objects(self, scene):
        return sorted(set(self.active["objects"]) - set(scene)) if self.active else []

    def update_blueprint(self, item, revision, scene=None):
        schema = record({"action": enum("blueprint"), "revision": integer(0, 100),
                         "task": ID, "build": DECISION_SCHEMA["properties"]["operations"]})
        validate(item, schema)
        if item["revision"] != revision or not self.active or item["task"] != self.active["id"]:
            raise ValueError("Update only the active task at the current revision")
        proposal = compile_build(item["build"],revision)
        self.check_scope(proposal)
        if scene is not None:
            entries = [step["params"]["id"] for step in proposal["operations"] if step["op"] in CREATES]
            missing = set(self.missing_objects(scene))
            if set(entries) - missing or len(entries) != len(set(entries)):
                raise ValueError("Blueprint may create only missing declared objects, once each: " + ", ".join(sorted(missing)))
            if missing and not entries:
                raise ValueError("Blueprint must create at least one missing object: " + ", ".join(sorted(missing)))
            check_inputs(proposal,scene)
        self.active["build"] = deepcopy(proposal["operations"])
        self.explicit_blueprints.add(self.active["id"])
        self.blueprint_errors.pop(self.active["id"],None)
        return proposal

    def check_future_support(self, proposal):
        """Reject analytically incompatible primitive plans before a worker runs.

        Only prove what the primitive parameters establish. Defer uncertain
        cases, rotations and later planned edits to measured geometry.
        """
        if not self.active:
            return
        index = self.tasks.index(self.active)
        future = {}
        for j, task in enumerate(self.tasks[index:], index):
            for rule in task.get("support", []):
                lower = rule["lower"]
                if lower in self.active["objects"] and not any(
                    lower in t["objects"] for t in self.tasks[index+1:j+1]
                ):
                    future.setdefault(lower, rule)
        operations = proposal["operations"]
        for i, step in enumerate(operations):
            params = step["params"]
            name = params.get("id")
            if (step["op"] != "create" or params.get("kind") != "cone"
                    or name not in future or any(params.get("rotation", [0,0,0])[:2])
                    or any(s["params"].get("target") == name for s in operations[i+1:])):
                continue
            error = ValueError(
                f"{name}: upright cone has zero flat upper contact area; "
                f"required by {future[name]['upper']}. Choose a capped frustum, "
                "loft, sweep or another suitable shape; do not shift the dependent object.")
            error.code = "support_preflight"
            error.operation_index = i
            error.support_diagnostic = {"status": "lower_has_no_flat_seat",
                                        "lower": name, "upper": future[name]["upper"]}
            raise error

    def check_execution(self,proposal,scene):
        """A model execute is already a complete blueprint; no rewrapping required."""
        self.check_scope(proposal)
        check_inputs(proposal,scene)
        self.check_future_support(proposal)
        creates = [s["params"]["id"] for s in proposal["operations"] if s["op"] in CREATES]
        if set(creates) - set(self.missing_objects(scene)) or len(creates) != len(set(creates)):
            raise ValueError("Create only missing declared objects, once each")
        available = set(scene) | set(creates)
        for step in proposal["operations"]:
            for rule in step["params"].get("span", []):
                if not {rule["start"], rule["end"]} <= available:
                    raise ValueError("Create both span parents before or together with the child")
                if (rule not in self.active.get("span", []) and any(
                        name == rule["object"] for name, _ in placement_dependencies(self.active))):
                    raise ValueError(f"{rule['object']}: already has a placement rule in the plan")
        for child, parents in placement_dependencies(self.active):
            missing = set(parents) - available
            if child in creates and missing:
                raise ValueError(f"Build {sorted(missing)} before or together with {child}")

    def reopen_support_prerequisite(self, diagnostic, revision):
        """Reopen only a proven missing seat, not arbitrary user-authored geometry."""
        if diagnostic.get("status") != "lower_has_no_flat_seat" or not self.active:
            return None
        lower, upper = diagnostic.get("lower"), diagnostic.get("upper")
        if not any(r["lower"] == lower and r["upper"] == upper
                   for r in self.active.get("support", [])):
            return None
        owner = next((t for t in self.tasks if lower in t["objects"]
                      and t["id"] in self.completed), None)
        if owner is None:
            return None
        self.reopen([owner["id"]], [lower], revision)
        return owner["id"]

    def allowed(self, task):
        return self.repair_scopes.get(task["id"], task["objects"])

    def check_scope(self, proposal):
        task = self.active
        if task is None:
            raise ValueError("All planned tasks are verified. Request finish for review.")
        allowed = set(self.allowed(task))
        for step in proposal["operations"]:
            op, params = step["op"], step["params"]
            if op == "surface_query":
                continue
            target = params["id"] if op in CREATES else params["target"]
            if target not in allowed:
                raise ValueError(f"{task['id']} may change only {', '.join(self.allowed(task))}; got {target}")

    def check(self, task, scene, world):
        failures = []
        ids = {obj["metadata"].get("native_id", obj["name"]): obj["id"] for obj in world.objects()}
        for name in task["objects"]:
            self.last_diagnostics.pop(name, None)
            row = scene.get(name, {})
            geometry = row.get("evaluated", {})
            if row.get("hidden") or not geometry.get("triangles"):
                failures.append(f"{name}: missing visible geometry")
                continue
            if geometry["degenerate_triangles"] or geometry["nonmanifold_edges"]:
                failures.append(f"{name}: degenerate triangles or nonmanifold edges")
            if name in ids:
                certificate = world.certify(ids[name], kind=self.contracts[name])
                self.last_diagnostics[name] = certificate
                if certificate["status"] != "certified":
                    failures.append(f"{name}: {certificate['status']} {self.contracts[name]} contract — "
                                    + "; ".join(certificate["failures"]))
            else:
                failures.append(f"{name}: geometry not synchronized; certification unavailable")
            if name in task.get("material", []) and not row.get("assigned_colors", row["materials"]):
                failures.append(f"{name}: missing material")
        for rule in task.get("alignment", []):
            name, axis = rule["object"], rule["axis"]
            bounds = scene.get(name, {}).get("evaluated", {}).get("bounds")
            if not bounds:
                failures.append(f"{name}: missing alignment bounds")
                continue
            size = [b-a for a,b in zip(*bounds)]
            if size[axis] < rule["min_ratio"] * max(size[k] for k in range(3) if k != axis):
                failures.append(f"{name}: expected extent dominance along world axis {axis}; extents={size}")
        for rule in task.get("attachment", []):
            name, source = rule["object"], rule["to"]
            if name not in scene or source not in scene:
                failures.append(f"{name} / {source}: attachment geometry missing")
                continue
            from src.spatial_synthesis import path_position

            def transform(matrix, point, vector=False):
                return tuple(sum(matrix[i][j] * point[j] for j in range(3))
                             + (0 if vector else matrix[i][3]) for i in range(3))
            expected = transform(scene[source]["matrix"], path_position(rule["path"], rule["at"]))
            actual = transform(scene[name]["matrix"], rule["anchor"])
            from math import dist, sqrt
            up = transform(scene[name]["matrix"], rule["up"], vector=True)
            direction = rule["direction"]
            norm = sqrt(sum(v*v for v in up) * sum(v*v for v in direction))
            if dist(expected, actual) > rule["tolerance"] or norm == 0 or (
                sum(a*b for a,b in zip(up,direction)) / norm < .9999
            ):
                failures.append(f"{name} / {source}: structural attachment anchor or direction differs")
            elif name in ids and source in ids and world.verified_contact(ids[name],ids[source],tolerance=rule["tolerance"])["status"] != "surface_contact":
                failures.append(f"{name} / {source}: structural contact unconfirmed")
        for rule in task.get("surface_attachment", []):
            child,parent = rule["child"],rule["parent"]
            if child not in ids or parent not in ids:
                failures.append(f"{child} / {parent}: attachment geometry missing")
                continue
            from src.scene_mesh import TriangleMesh
            from src.spatial_synthesis import attachment_delta
            a,b = world.geometry(ids[child]),world.geometry(ids[parent])
            delta = attachment_delta(a["vertices"],TriangleMesh(**b),rule)
            if sum(x*x for x in delta)**.5 > rule["tolerance"]:
                failures.append(f"{child} / {parent}: surface anchor mismatch")
            elif world.verified_contact(ids[child],ids[parent],tolerance=rule["tolerance"])["status"] != "surface_contact":
                failures.append(f"{child} / {parent}: surface attachment contact unconfirmed")
        for rule in task.get("support", []):
            upper, lower = rule["upper"], rule["lower"]
            ub = scene.get(upper, {}).get("evaluated", {}).get("bounds")
            lb = scene.get(lower, {}).get("evaluated", {}).get("bounds")
            if not ub or not lb or upper not in ids or lower not in ids:
                failures.append(f"{upper} / {lower}: support geometry missing")
                continue
            tol = rule["tolerance"]
            from src.support_geometry import support_measurement

            try:
                upper_mesh = world.geometry(ids[upper])
                lower_mesh = world.geometry(ids[lower])
                measurement = support_measurement(
                    upper_mesh["vertices"], upper_mesh["triangles"],
                    lower_mesh["vertices"], lower_mesh["triangles"],
                    min_fraction=rule.get("min_fraction", .05))
                if measurement["status"] != "supported":
                    failures.append(f"{upper} / {lower}: {measurement['status']}; "
                                    f"contact fraction {measurement['fraction']:.6g}")
                    continue
                offset = measurement["delta_z"]
            except ValueError as exc:
                failures.append(f"{upper} / {lower}: {exc}")
                continue
            if "uv" in rule:
                from src.spatial_synthesis import footprint_shift

                dx,dy = footprint_shift(upper_mesh["vertices"],lower_mesh["vertices"],rule["uv"])
                if max(abs(dx),abs(dy)) > tol:
                    failures.append(f"{upper} / {lower}: relative footprint position differs by {dx:.6g}, {dy:.6g}")
                    continue
            if offset > rule["max_overlap"] + tol or offset < -tol:
                failures.append(f"{upper} / {lower}: required local vertical correction {offset:.6g}")
                continue
            result = world.verified_contact(ids[upper], ids[lower], tolerance=tol)
            if result["status"] != "surface_contact":
                failures.append(f"{upper} / {lower}: support contact unconfirmed ({result['status']})")
        if not failures:
            for relation in required_contacts(task):
                a, b = relation["objects"]
                if a not in ids or b not in ids:
                    failures.append(f"{a} / {b}: missing object")
                    continue
                result = world.verified_contact(ids[a], ids[b], tolerance=relation["tolerance"])
                if result["status"] != "surface_contact":
                    failures.append(f"{a} / {b}: contact unconfirmed ({result['status']}); "
                                    f"gap={result.get('surface_gap')}, tolerance={relation['tolerance']}")
        return failures

    def verify(self, proposal, revision, scene, world):
        validate(proposal, VERIFY)
        task = self.active
        if task is None or proposal["revision"] != revision or proposal["task"] != task["id"]:
            raise ValueError("Verify the active task at the current revision")
        if revision <= self.repair_revisions.get(task["id"], -1):
            return {"status": "rejected", "task": task["id"],
                    "failures": ["The review reopened this task. An accepted edit is required."]}
        if task["strategy"] == "edit" and task["objects"] and not any(
                entry["task"] == task["id"] for entry in self.procedural_history):
            return {"status": "rejected", "task": task["id"],
                    "failures": ["Apply the requested edit before verifying existing geometry."]}
        missing = sorted(set(task["objects"]) - set(scene))
        if self.allow_partial and missing:
            self.pending_blueprints[task["id"]] = missing
            return {"status":"pending_blueprint","task":task["id"],"missing_objects":missing,
                    "failures":["Construction incomplete; supply blueprint for missing objects only."],
                    "diagnostics":{}}
        self.pending_blueprints.pop(task["id"],None)
        failures = self.check(task, scene, world)
        if not task["objects"]:
            earlier = {row["id"]: row for row in self.tasks}
            for task_id in task.get("after", []):
                failures.extend(self.check(earlier[task_id], scene, world))
        if not failures:
            self.completed[task["id"]] = revision
            self.repair_scopes.pop(task["id"], None)
            self.repair_revisions.pop(task["id"], None)
        return {"status": "rejected" if failures else "verified",
                "task": task["id"], "failures": failures,
                "diagnostics": {name: self.last_diagnostics[name] for name in task["objects"]
                                if name in self.last_diagnostics}}

    def recheck(self, scene, world):
        """Check final relationships again after later tasks may have changed them."""
        return {task["id"]: failures for task in self.tasks
                if (failures := self.check(task, scene, world))}

    def refresh_completed(self, scene, world):
        stale = {task["id"]: failures for task in self.tasks if task["id"] in self.completed
                 if (failures := self.check(task, scene, world))}
        self.reopen(stale)
        return stale

    def reopen(self, tasks, targets=None, revision=-1):
        affected = set(tasks)
        changed = set(targets or [])
        for task in self.tasks:
            if task["id"] in affected:
                changed.update(task["objects"] if targets is None else set(task["objects"]) & set(targets))
        while True:
            extra = {task["id"] for task in self.tasks if task["id"] not in affected and (
                set(task.get("after", [])) & affected
                or any(changed.intersection(parents) for _, parents in placement_dependencies(task))
            )}
            if not extra:
                break
            affected.update(extra)
            changed.update(name for task in self.tasks if task["id"] in extra for name in task["objects"])
        for task_id in affected:
            self.completed.pop(task_id, None)
        if targets:
            for task in self.tasks:
                if task["id"] in tasks:
                    self.repair_scopes[task["id"]] = [name for name in task["objects"] if name in targets]
                    self.repair_revisions[task["id"]] = revision
