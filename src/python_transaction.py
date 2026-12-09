"""Reviewed Blender Python transactions, not an OS security sandbox."""

import shutil
import subprocess
from pathlib import Path

from src.spatial_transaction import MAX_CHECKPOINT_BYTES, ROOT, digest, failure, write_json


def check_candidate(before, after, retired):
    """Compare trusted measurements from independently opened checkpoints."""
    old, new = before["objects"], after["objects"]
    if retired.intersection(new):
        return failure("retired_id", "Candidate reused a retired object identity")
    if not any(row["type"] == "MESH" and row["evaluated"]["triangles"] > 0
               for row in new.values()):
        return failure("empty_surface", "Candidate contains no triangle mesh")
    changes = {}
    for name in sorted(old.keys() | new.keys()):
        a, b = old.get(name), new.get(name)
        if a == b:
            continue
        if b and b["type"] == "MESH":
            for label in ("base", "evaluated"):
                prior = a.get(label, {}) if a else {}
                for defect in ("degenerate_triangles", "collapsed_edges"):
                    if b[label][defect] > prior.get(defect, 0):
                        return failure("degenerate_geometry", f"{name} gained {label} {defect}")
        changes[name] = {"status": "modified" if a and b else "added" if b else "removed"}
    return {"status": "accepted", "changes": changes}


def execute_python(tx, code, work, maps=None, *, objects_path=None):
    """Run approved code on a copied checkpoint, then use the trusted inspection worker."""
    if tx.maximum - tx.started < 2 or not tx.time_left():
        return failure("budget", "Python execution and verification require two worker calls")
    tx.verify_checkpoint()
    tx.started += 1
    directory = Path(work) / f"python-{tx.started:03d}"
    directory.mkdir()
    source = directory / "input.blend"
    shutil.copyfile(tx.accepted["file"], source)
    script = directory / "proposal.py"
    script.write_text(code, encoding="utf-8")
    candidate = directory / "candidate.blend"
    map_copy = directory / "geometry.npz"
    if maps is not None:
        shutil.copyfile(maps, map_copy)
    object_copy = directory / "objects"
    if objects_path is not None:
        object_copy.mkdir()
        for name in ("scene_graph.json", "object_masks.npz"):
            shutil.copyfile(Path(objects_path) / name, object_copy / name)
    command = [str(tx.blender), "--background", "--factory-startup", "--disable-autoexec",
               str(source), "--python-exit-code", "19", "--python",
               str(ROOT / "scripts/python_worker.py"), "--", str(script), str(candidate),
               str(map_copy) if maps is not None else "",
               str(object_copy) if objects_path is not None else ""]
    try:
        with (directory / "python.log").open("wb") as log:
            process = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=min(tx.worker_seconds, tx.time_left()), check=False)
        if process.returncode != 0:
            with (directory / "python.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 3000))
                detail = log.read().decode("utf-8", errors="replace")
            return failure("python_failed", detail[-1800:])
        if not 0 < candidate.stat().st_size <= MAX_CHECKPOINT_BYTES:
            return failure("checkpoint_size", "Candidate checkpoint exceeds size limits")
        candidate_hash = digest(candidate)
    except subprocess.TimeoutExpired:
        return failure("worker_timeout", "Python modeling exceeded worker deadline")
    except OSError as exc:
        return failure("python_failed", str(exc))
    finally:
        tx.verify_checkpoint()
    result = tx.worker({"mode": "open"}, candidate)
    if digest(candidate) != candidate_hash:
        return failure("checkpoint_changed", "Candidate changed during verification")
    if result["status"] != "accepted":
        return result
    assessment = check_candidate(tx.accepted["result"]["scene"], result["scene"], tx.retired_ids)
    if assessment["status"] != "accepted":
        return assessment
    if not assessment["changes"]:
        if result["preview_sha256"] == tx.accepted["result"]["preview_sha256"]:
            return failure("no_change", "No measured or preview change")
        assessment["changes"]["preview"] = {"status": "modified"}
    if not tx.time_left():
        return failure("budget", "Time budget expired before publication")
    result["changes"] = assessment["changes"]
    result["operations"] = [{"index": 0, "operation": "python",
                             "affected": sorted(assessment["changes"])}]
    result["python_directory"] = str(directory)
    write_json(Path(result["directory"]) / "python_assessment.json", assessment)
    tx.commit(result, tx.revision + 1)
    result["revision"] = tx.revision
    return result
