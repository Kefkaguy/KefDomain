"""Repair a failed grounded bevel edit without repeating perception or reasoning."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edit_grounded_scene import load_evidence

from src.model_runtime import owned_server, require_free_port, server_command


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-edit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True)
    args = parser.parse_args()
    failed = args.failed_edit.resolve(strict=True)
    prior = read_json(failed / "grounded_edit_report.json")
    if (
        prior.get("status") != "failed"
        or prior.get("selected_operation") != "bevel"
        or not (failed / "model_response.json").is_file()
    ):
        parser.error("Expected a failed grounded bevel with a saved proposal.")
    triad = Path(prior["triad"]).resolve(strict=True)
    load_evidence(triad)
    exe = shutil.which(args.server_exe)
    if exe is None:
        parser.error("llama-server not found.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    require_free_port()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    edit = output / "edit"
    path = output / "repair_report.json"
    command = server_command(exe, args.server_model)
    report = {
        "status": "starting", "prior_edit": str(failed), "triad": str(triad),
        "perception_reused": True, "reasoning_reused": True,
        "server_command": command, "stage_seconds": {},
    }

    def save():
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    save()
    try:
        print("Reusing completed perception and grounding. Starting owned Qwen.", flush=True)
        start = perf_counter()
        with owned_server(command, output / "server.log", ROOT) as process:
            report["owned_server_pid"] = process.pid
            report["stage_seconds"]["server_startup"] = round(perf_counter() - start, 3)
            report["status"] = "repairing"
            save()
            start = perf_counter()
            with (output / "editing.log").open("wb") as log:
                subprocess.run(
                    [
                        sys.executable, "-u", str(ROOT / "scripts" / "edit_grounded_scene.py"),
                        "--run", str(triad), "--blender", str(blender),
                        "--target", prior["target"], "--goal", prior["goal"],
                        "--operation", "bevel", "--repair-from", str(failed),
                        "--output", str(edit),
                    ],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2400,
                )
            report["stage_seconds"]["repair"] = round(perf_counter() - start, 3)
            result = read_json(edit / "grounded_edit_report.json")
            if result.get("status") != "completed":
                raise ValueError("Repair did not complete.")
            report.update(
                proposal_attempts=result["proposal_attempts"],
                verification=result["verification"], candidate=result["candidate"],
                candidate_view=result["candidate_view"],
                source_unchanged=result["source_unchanged"],
            )
        report.update(status="completed", owned_server_stopped=True)
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        save()
        print(f"Repair report: {path}", flush=True)
        raise
    save()
    print(json.dumps(report, indent=2), flush=True)
    print(f"Repair report: {path}", flush=True)


if __name__ == "__main__":
    main()
