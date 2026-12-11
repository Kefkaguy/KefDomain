"""File-backed scene transactions. Each worker starts from an immutable checkpoint."""

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from time import monotonic

from src.spatial_constraints_host import score

ROOT = Path(__file__).resolve().parents[1]
MAX_CHECKPOINT_BYTES = 256 * 2**20


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
    pending.replace(path)


def failure(code, detail):
    return {"status": "rejected", "code": code, "detail": detail, "operation_index": None}


class Transactions:
    def __init__(self, blender, output, *, seconds, worker_seconds, executions):
        self.blender = blender
        self.output = output.resolve()
        self.deadline = monotonic() + seconds
        self.worker_seconds = worker_seconds
        self.maximum = executions
        self.started = 0
        self.accepted = None
        self.retired_ids = set()
        self.revision = 0
        self.geometry_contracts = {}
        self.support_rules = []
        self.span_rules = []
        self.contact_rules = []
        self.attachment_rules = []
        self.surface_attachment_rules = []
        self.alignment_rules = []
        self.export_snapshot = False
        self.timings = []

    def time_left(self):
        return max(0., self.deadline - monotonic())

    def budget(self):
        return {"worker_calls_remaining": self.maximum - self.started,
                "seconds_remaining": int(self.time_left())}

    def verify_checkpoint(self):
        if self.accepted and digest(self.accepted["file"]) != self.accepted["sha256"]:
            raise RuntimeError("Accepted checkpoint changed outside the transaction engine")

    def worker(self, job, source=None):
        if self.started >= self.maximum or self.time_left() <= 0:
            return failure("budget", "Worker call or time budget exhausted")
        self.verify_checkpoint()
        self.started += 1
        started_at = monotonic()
        if self.export_snapshot and job["mode"] != "ground":
            job = {**job, "export_snapshot": True}
        directory = self.output / f"candidate-{self.started:03d}"
        directory.mkdir()
        write_json(directory / "job.json", job)
        command = [str(self.blender), "--background", "--factory-startup", "--disable-autoexec"]
        if source:
            command.append(str(source))
        command.extend(["--python-exit-code", "19", "--python", str(ROOT / "scripts/spatial_worker.py"),
                        "--", str(directory / "job.json")])
        try:
            with (directory / "blender.log").open("wb") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=min(self.worker_seconds, self.time_left()),
                                         check=False, cwd=ROOT)
            if process.returncode != 0:
                raise RuntimeError(f"Blender exited {process.returncode}")
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            if result.get("status") not in {"accepted", "rejected"}:
                raise ValueError("Invalid worker result")
            if result["status"] == "accepted" and job["mode"] != "ground":
                for name in ("scene.blend", "preview.png"):
                    if (directory / name).stat().st_size == 0:
                        raise ValueError(f"Empty {name}")
                if (directory / "scene.blend").stat().st_size > MAX_CHECKPOINT_BYTES:
                    raise ValueError("Candidate checkpoint exceeds 256 MiB")
                result["parent_sha256"] = (self.accepted["sha256"] if self.accepted else None)
                result["checkpoint_sha256"] = digest(directory / "scene.blend")
                result["preview_sha256"] = digest(directory / "preview.png")
                if job.get("export_snapshot"):
                    snapshot_path = directory / "scene-snapshot.json"
                    if snapshot_path.stat().st_size > MAX_CHECKPOINT_BYTES:
                        raise ValueError("Spatial snapshot exceeds size limit")
                    result["snapshot_sha256"] = digest(snapshot_path)
        except subprocess.TimeoutExpired:
            result = failure("worker_timeout", "Blender exceeded the worker deadline")
        except (OSError, ValueError, RuntimeError) as exc:
            result = failure("worker_failed", str(exc))
        self.verify_checkpoint()
        result["directory"] = str(directory)
        result["elapsed_seconds"] = round(monotonic() - started_at, 3)
        self.timings.append({"worker": self.started, "mode": job["mode"],
                             "status": result["status"], "seconds": result["elapsed_seconds"]})
        write_json(directory / "host_result.json", result)
        return result

    def commit(self, result, revision):
        self.verify_checkpoint()
        directory = Path(result["directory"])
        scene_file = directory / "scene.blend"
        expected_parent = self.accepted["sha256"] if self.accepted else None
        if (result.get("status") != "accepted" or result.get("parent_sha256") != expected_parent
                or digest(scene_file) != result.get("checkpoint_sha256")
                or digest(directory / "preview.png") != result.get("preview_sha256")):
            raise RuntimeError("Candidate checkpoint lineage or content changed")
        if result.get("snapshot_sha256") and digest(directory / "scene-snapshot.json") != result["snapshot_sha256"]:
            raise RuntimeError("Candidate spatial snapshot changed")
        record = {"revision": revision, "parent_sha256": expected_parent,
                  "geometry_state": "contract_checked_intermediate" if result.get("geometry_contracts")
                                    else "intermediate_unverified",
                  "geometry_contracts": result.get("geometry_contracts", {}),
                  "checkpoint_sha256": result["checkpoint_sha256"],
                  "preview_sha256": result["preview_sha256"],
                  "scene": str(scene_file.relative_to(self.output)),
                  "preview": str((directory / "preview.png").relative_to(self.output))}
        write_json(self.output / "accepted.json", record)
        if self.accepted:
            old_ids = self.accepted["result"]["scene"]["objects"].keys()
            self.retired_ids.update(old_ids - result["scene"]["objects"].keys())
        self.accepted = {"file": scene_file, "preview": directory / "preview.png",
                         "sha256": record["checkpoint_sha256"], "result": result}
        self.revision = revision

    def initialize(self, source=None):
        if source and source.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("Source checkpoint exceeds 256 MiB")
        parent = digest(source) if source else None
        result = self.worker({"mode": "open" if source else "seed"}, source)
        if source and digest(source) != parent:
            raise RuntimeError("Source blend changed while it was being read")
        if result["status"] != "accepted":
            raise RuntimeError(f"Initialization failed: {result}")
        self.commit(result, 0)

    def execute(self, proposal, reference=None):
        if proposal["revision"] != self.revision:
            return failure("stale_revision", f"Expected revision {self.revision}")
        from src.procedural_mesh import InvalidFace
        from src.spatial_registry import decision

        try:
            proposal = decision(json.dumps(proposal),self.revision)
        except InvalidFace as exc:
            return {**failure(exc.code,str(exc)),"operation_index":getattr(exc,"operation_index",None)}
        except (ValueError,TypeError,KeyError) as exc:
            return failure("invalid_proposal",str(exc))
        if any(step["op"] in {"create", "mesh", "duplicate", "implicit_mesh"}
               and step["params"]["id"] in self.retired_ids for step in proposal["operations"]):
            return failure("retired_id", "A removed identifier cannot be reused in this run")
        spec = proposal.get("optimize")
        if spec and spec["samples"] > self.maximum - self.started:
            return failure("budget", "Too few remaining workers for the proposed search")
        if not spec:
            chosen = self.candidate(proposal)
        else:
            samples, ranked = [], []
            for index in range(spec["samples"]):
                if not self.time_left():
                    break
                value = spec["low"] + (spec["high"] - spec["low"]) * index / (spec["samples"] - 1)
                attempt = deepcopy(proposal)
                del attempt["optimize"]
                attempt["operations"][spec["operation_index"]]["params"][spec["parameter"]] = value
                result = self.candidate(attempt)
                row = {"value": value, "directory": result.get("directory"), "status": result["status"]}
                if result["status"] == "accepted":
                    try:
                        row["score"] = score(result, spec["objectives"], reference)
                    except ValueError as exc:
                        row.update(status="unscorable", detail=str(exc))
                    else:
                        ranked.append((row["score"], index, result))
                else:
                    row.update(code=result["code"], detail=result["detail"])
                samples.append(row)
            if not ranked:
                return {**failure("no_feasible_sample", "No feasible, scorable sample"), "samples": samples}
            _, index, chosen = min(ranked, key=lambda item: (item[0], item[1]))
            chosen["samples"] = samples
            chosen["chosen_sample"] = index
        if chosen["status"] == "accepted" and chosen["changes"]:
            if not self.time_left():
                return failure("budget", "Time budget expired before publication")
            self.commit(chosen, self.revision + 1)
        chosen["revision"] = self.revision
        return chosen

    def candidate(self, proposal):
        from src.procedural_mesh import InvalidFace, mesh_payload

        for index, step in enumerate(proposal["operations"]):
            if step["op"] in {"mesh", "replace_mesh"}:
                try:
                    mesh_payload(step["params"])
                except InvalidFace as exc:
                    return {**failure(exc.code, str(exc)), "operation_index": index}
        spans = list(self.span_rules)
        contacts = list(self.contact_rules)
        for step in proposal["operations"]:
            for rule in step["params"].get("span", []):
                if rule not in spans:
                    spans.append(rule)
                for side in ("start", "end"):
                    joint = {"objects": [rule["object"], rule[side]], "tolerance": rule["tolerance"]}
                    if joint not in contacts:
                        contacts.append(joint)
        return self.worker({"mode": "apply", "decision": proposal, "revision": self.revision,
                            "geometry_contracts": self.geometry_contracts,
                            "span_rules": spans,
                            "contact_rules": contacts,
                            "attachment_rules": self.attachment_rules,
                            "surface_attachment_rules": self.surface_attachment_rules,
                            "alignment_rules": self.alignment_rules,
                            "support_rules": self.support_rules},
                           self.accepted["file"])

    def ground(self, points):
        if digest(self.accepted["preview"]) != self.accepted["result"]["preview_sha256"]:
            return failure("stale_preview", "The calibrated preview changed before grounding")
        return self.worker({"mode": "ground", "camera": self.accepted["result"]["camera"],
                            "points": points}, self.accepted["file"])
