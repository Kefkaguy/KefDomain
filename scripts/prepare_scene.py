"""Create and inspect a new generic asset under one managed reasoning server."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_runtime import owned_server, require_free_port, server_command


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True)
    args = parser.parse_args()
    if not 1 <= len(args.goal.strip()) <= 1000:
        parser.error("Invalid goal length.")
    exe = shutil.which(args.server_exe)
    if exe is None:
        parser.error("llama-server not found; provide --server-exe.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    require_free_port()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    creation, inspection = output / "creation", output / "inspection"
    command = server_command(exe, args.server_model)
    report = {"status": "starting", "goal": args.goal, "server_command": command,
              "stage_seconds": {}, "semantic_accuracy_verified": False}
    path = output / "preparation_report.json"

    def save():
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def stage(name, script, arguments):
        report["status"] = name
        save()
        log_path = output / f"{name}.log"
        print(f"{name}: see {log_path}", flush=True)
        start = perf_counter()
        try:
            with log_path.open("wb") as log:
                subprocess.run(
                    [sys.executable, "-u", str(ROOT / "scripts" / script), *arguments],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=True,
                )
        finally:
            report["stage_seconds"][name] = round(perf_counter() - start, 3)
            save()

    save()
    try:
        print("Starting owned Qwen server for new scene construction.", flush=True)
        start = perf_counter()
        with owned_server(command, output / "server.log", ROOT) as process:
            report["stage_seconds"]["server_startup"] = round(perf_counter() - start, 3)
            report["owned_server_pid"] = process.pid
            stage(
                "creation", "create_generic_scene.py",
                ["--blender", str(blender), "--goal", args.goal, "--output", str(creation)],
            )
            created = read_json(creation / "creation_report.json")
            if created["status"] != "completed":
                raise ValueError("Scene creation did not complete.")
            scene = creation / "scene"
            stage(
                "inspection", "inspect_generic_scene.py",
                ["--run", str(scene), "--blender", str(blender), "--output", str(inspection),
                 "--goal", "Identify the most informative view and review the visible parts."],
            )
            inspected = read_json(inspection / "inspection_report.json")
            if inspected["status"] != "completed":
                raise ValueError("Scene inspection did not complete.")
            report.update(
                scene=str(scene), inspection=str(inspection), review=inspected["review"],
                object_count=created["validation"]["object_count"],
                contact_sheet=str(inspection / "contact_sheet.png"),
            )
        report.update(status="completed", owned_server_stopped=True)
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        save()
        print(f"Preparation report: {path}", flush=True)
        raise
    save()
    print(json.dumps(report, indent=2), flush=True)
    print(f"Preparation report: {path}", flush=True)


if __name__ == "__main__":
    main()
