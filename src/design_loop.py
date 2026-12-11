"""Score generated checkpoints and commit only verified improvements."""

import json
from pathlib import Path

from src.design_spec import acceptance, evaluate
from src.spatial_registry import decision
from src.spatial_transaction import write_json


def repair(rule, check, result):
    kind, name = rule["kind"], rule.get("part")
    transform = result["design"]["transforms"].get(name)
    if kind == "palette" and check["measured"] is not None:
        return {"op": "material", "params": {"target": name, "rgba": rule["rgb"] + [1.]}}
    if not transform or check["status"] == "unresolved":
        return None
    params = {"target": name}
    if kind in {"ground", "contact"}:
        location = list(transform["location"])
        if kind == "ground":
            location[2] += rule["target"] - check["measured"]
        else:
            location = [p + d for p, d in zip(location, check["measured"]["delta"], strict=True)]
        params["location"] = location
    elif kind in {"extent", "ratio"} and transform["axis_aligned"]:
        actual = check["measured"]
        if actual <= 1e-6:
            return None
        scale = list(transform["scale"])
        scale[rule["axis"]] *= rule["target"] / actual
        params["scale"] = scale
    else:
        return None
    return {"op": "transform", "params": params}


class DesignLoop:
    def __init__(self, transactions, spec, review, *, views, reference_camera=None, reference_ids=None,
                 compare_reference=None):
        self.transactions = transactions
        self.spec = spec
        self.review = review
        self.views = views
        self.reference_camera = reference_camera
        self.reference_ids = reference_ids
        self.compare_reference = compare_reference
        self.frame = None
        self.baselines = []
        self.attempts = []
        self.ranking = None

    def worker(self, job, source=None):
        result = self.transactions.worker({**job, "design_spec": self.spec,
                                           "design_frame": self.frame, "design_views": self.views,
                                           "design_camera": self.reference_camera,
                                           "design_reference_ids": self.reference_ids},
                                          source)
        if result["status"] != "accepted":
            return result, None
        if self.frame is None:
            self.frame = result["design"]["frame"]
        ranking = evaluate(self.spec, result, self.review(result))
        if self.compare_reference:
            ranking["reference_measurements"] = self.compare_reference(result)
        write_json(Path(result["directory"]) / "checks.json", ranking)
        return result, ranking

    def report(self, state):
        write_json(self.transactions.output / "loop_report.json", {
            "state": state, "revision": self.transactions.revision, "baselines": self.baselines,
            "attempts": self.attempts, "current": self.ranking,
        })

    def choose_initial(self, jobs):
        best = None
        for job, source in jobs:
            result, ranking = self.worker(job, source)
            self.baselines.append({"directory": result.get("directory"), "ranking": ranking,
                                   "worker_status": result["status"], "error": result.get("detail")})
            self.report("building")
            if ranking is not None and (best is None or ranking["loss"] < best[1]["loss"]):
                best = result, ranking
        if best is None:
            self.report("initial_build_failed")
            raise RuntimeError("Every initial scene failed. See loop_report.json and the Blender logs.")
        result, self.ranking = best
        self.transactions.commit(result, 0)
        self.report("checking")
        print(f"Initial loss {self.ranking['loss']:.6f} ({len(self.ranking['failures'])} failures)", flush=True)

    def try_revision(self, proposal, origin):
        txn = self.transactions
        row = {"origin": origin, "from_revision": txn.revision, "proposal": proposal,
               "before_loss": self.ranking["loss"], "accepted": False}
        try:
            proposal = decision(json.dumps(proposal), txn.revision)
            if proposal["action"] != "execute" or "optimize" in proposal:
                raise ValueError("Expected one bounded edit batch")
            for step in proposal["operations"]:
                if step["op"] in {"create", "mesh", "duplicate"} and step["params"]["id"] in txn.retired_ids:
                    raise ValueError("Cannot reuse a retired part ID")
        except (ValueError, TypeError) as exc:
            row["reason"] = str(exc)
        else:
            result, scores = self.worker({"mode": "apply", "decision": proposal, "revision": txn.revision},
                                         txn.accepted["file"])
            row["directory"] = result.get("directory")
            if scores is None:
                row["reason"] = result.get("detail", "Worker did not produce a candidate")
            else:
                row["accepted"], row["reason"] = acceptance(self.ranking, scores)
                row["after_loss"] = scores["loss"]
                if row["accepted"]:
                    txn.commit(result, txn.revision + 1)
                    self.ranking = scores
        self.attempts.append(row)
        self.report("checking")
        label = "Accepted" if row["accepted"] else "Rejected"
        print(f"{label} {origin}: {row['reason']}", flush=True)
        return row["accepted"]

    def correct(self, rounds, propose=None):
        tried = set()
        rules = {f"rule/{rule['id']}": rule for rule in self.spec["checks"]}
        state = "round_limit"
        for _ in range(rounds):
            failures = self.ranking["failures"]
            if not failures:
                break
            if self.transactions.time_left() <= 0:
                state = "time_limit"
                break
            result = self.transactions.accepted["result"]
            revision = self.transactions.revision
            # Try cheap geometry repairs before colors and structural model proposals.
            ordered = sorted(failures, key=lambda row: row["category"] != "geometry")
            for check in ordered:
                rule = rules.get(check["id"])
                if rule is None or (revision, check["id"]) in tried:
                    continue
                fix = repair(rule, check, result)
                if fix:
                    tried.add((revision, check["id"]))
                    self.try_revision({"action": "execute", "reason": check["id"], "revision": revision,
                                       "operations": [fix]}, f"math/{rule['id']}")
                    break
            else:
                proposal = propose(self) if propose else None
                if proposal is None:
                    state = "no_proposal"
                    break
                self.try_revision(proposal, "model")
        self.report(state if self.ranking["failures"] else "passed")
