"""Bounded recovery for an unchanged task and revision."""
import json

from src.procedural_mesh import mesh_payload
from src.spatial_registry import MeshFormatError, canonical_operation, mesh_family, normalize_mesh_step


def fingerprint(proposal):
    """Canonical operation identity, including equivalent procedural mesh payloads."""
    def numbers(x):
        if type(x) is float and x.is_integer():
            return int(x)
        if isinstance(x, (list, tuple)):
            return [numbers(v) for v in x]
        if isinstance(x, dict):
            return {k: numbers(v) for k, v in x.items()}
        return x

    steps = []
    for step in proposal.get("operations", proposal.get("build", [])):
        try:
            row = normalize_mesh_step(step)
        except (ValueError, TypeError, KeyError):
            row = step
        row = {**row, "op": canonical_operation(row["op"])}
        if row["op"] in {"mesh", "replace_mesh"}:
            try:
                p = row["params"]
                points, faces = mesh_payload(p)
                # Preserve winding and transforms. Reordering distinct vertex
                # indices or rotating a face's starting index changes no shape.
                order = sorted(range(len(points)), key=lambda i: tuple(points[i]))
                mapping = {old: new for new, old in enumerate(order)}
                loops = []
                for face in faces:
                    loop = tuple(mapping[i] for i in face)
                    loops.append(min(loop[i:]+loop[:i] for i in range(len(loop))))
                params = {k: v for k, v in p.items() if k not in
                          {"vertices", "faces", "profile", "sections", "path", "radii", "sides"}}
                row["params"] = {**params, "vertices": [points[i] for i in order],
                                 "faces": sorted(loops)}
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        steps.append(row)
    return json.dumps(numbers({"revision": proposal.get("revision"), "operations": steps,
                               "constraints": proposal.get("constraints", {}),
                               "optimize": proposal.get("optimize")}), sort_keys=True)


class RepairGuard:
    """Never rerun a known bad batch; bound retries and change failed strategies."""
    def __init__(self):
        self.key = None
        self.reset(None)

    def reset(self, key):
        if key != self.key or not hasattr(self, "seen"):
            self.key = key
            self.seen = {}
            self.geometry_tokens = set()
            self.failures = 0
            self.families = {}
            self.last = None

    def check(self, proposal):
        token = fingerprint(proposal)
        if token in self.seen:
            error = MeshFormatError if token in self.geometry_tokens else ValueError
            raise error("Equivalent rejected batch: " + self.seen[token])
        for step in proposal.get("operations", proposal.get("build", [])):
            p = step["params"]
            family = mesh_family(step)
            name = p.get("id", p.get("target"))
            if name and family and self.families.get((name, family), 0) >= 2:
                raise ValueError(f"{name}: {family} strategy failed repeatedly; choose a different "
                                 "geometry family (primitive, loft, sweep, raw mesh, implicit) "
                                 "that preserves the task goal.")

    def reject(self, proposal, detail, index=None, *, geometry_failure=False):
        self.failures += 1
        self.last = {"detail": detail, "proposal": proposal}
        if not proposal or not isinstance(proposal, dict):
            return
        try:
            token = fingerprint(proposal)
            steps = proposal.get("operations", proposal.get("build", []))
            if not steps:
                return
            self.seen[token] = detail[:400]
            if not geometry_failure:
                return
            self.geometry_tokens.add(token)
            if type(index) is int and 0 <= index < len(steps):
                steps = [steps[index]]
            candidates = {(s["params"].get("id", s["params"].get("target")), mesh_family(s))
                          for s in steps if mesh_family(s)}
            if len(candidates) == 1:
                name, family = next(iter(candidates))
                if name:
                    key = (name, family)
                    self.families[key] = self.families.get(key, 0) + 1
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            pass

    def guidance(self):
        return {"failed_attempts": self.failures,
                "avoid": [{"object": name, "family": family}
                          for (name, family), count in self.families.items() if count >= 2],
                "last_failure": self.last}
