"""Run perception, local reasoning and a grounded edit with a managed model handoff."""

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
from src.spatial_inspection import VIEW_NAMES


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def stage(name, script, arguments, output, report, *, timeout):
    report["status"] = name
    write_json(output / "task_report.json", report)
    log_path = output / f"{name}.log"
    print(f"{name}: see {log_path}", flush=True)
    started = perf_counter()
    try:
        with log_path.open("wb") as log:
            subprocess.run(
                [sys.executable, "-u", str(ROOT / "scripts" / script), *arguments],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout,
            )
    finally:
        report["stage_seconds"][name] = round(perf_counter() - started, 3)
        write_json(output / "task_report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--view", choices=VIEW_NAMES, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True, help="Existing llama.cpp -hf model spec.")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--operation", choices=("primitive", "bevel", "auto"), default="primitive")
    parser.add_argument("--expect-operation", choices=("primitive", "bevel", "unsupported"))
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--expect-id")
    parser.add_argument("--expect-axis", choices=("x", "y", "z"))
    parser.add_argument("--expect-factor", type=float)
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned Molmo code and pass --trust-remote-code explicitly.")
    if (args.expect_axis is None) != (args.expect_factor is None):
        parser.error("Supply both resize expectation options or neither.")
    if not 1 <= len(args.target.strip()) <= 120 or not 1 <= len(args.goal.strip()) <= 1000:
        parser.error("Invalid target or goal length.")
    if args.operation == "bevel" and args.expect_axis is not None:
        parser.error("Resize expectations cannot be combined with bevel.")
    if args.expect_operation is not None and args.operation != "auto":
        parser.error("Operation expectation is only for automatic tool selection.")
    if args.color_only and (args.operation == "bevel" or args.expect_axis is not None):
        parser.error("Color-only mode cannot be combined with bevel or resize.")
    exe = shutil.which(args.server_exe)
    if exe is None:
        parser.error("llama-server not found; provide --server-exe.")
    inspection = args.inspection.resolve(strict=True)
    if read_json(inspection / "inspection_report.json").get("status") != "completed":
        parser.error("Use a completed calibrated inspection.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    require_free_port()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    triad = output / "triad"
    edit = output / "edit"
    command = server_command(exe, args.server_model)
    report = {
        "status": "starting", "inspection": str(inspection), "target": args.target,
        "goal": args.goal, "operation": args.operation,
        "server_command": command, "stage_seconds": {},
        "triad": str(triad), "edit": str(edit), "server_managed": False,
        "semantic_accuracy_verified": False,
    }
    path = output / "task_report.json"
    write_json(path, report)
    try:
        stage(
            "perception", "triad_inspect.py",
            ["perceive", "--inspection", str(inspection), "--view", args.view,
             "--target", args.target, "--output", str(triad), "--blender", str(blender),
             "--trust-remote-code"],
            output, report, timeout=900,
        )
        perception = read_json(triad / "pipeline_report.json")
        if perception["status"] != "ready_for_reasoning":
            raise RuntimeError("Perception did not reach the expected handoff state.")
        report["grounding_summary"] = perception["grounding_summary"]
        grounding = read_json(triad / "grounded_review.json")
        tasks = grounding["tasks"]
        if len(tasks) != 1 or tasks[0]["target"] != args.target:
            raise ValueError("Unexpected perception targets.")
        ids = {p.get("object_id") for p in tasks[0]["points"]}
        if len(ids) != 1 or None in ids:
            report["status"] = "blocked_unresolved"
            write_json(path, report)
            print("Unresolved or ambiguous target. Edit blocked before starting Qwen.", flush=True)
            print(f"Task report: {path}", flush=True)
            return
        if args.expect_id is not None and ids != {args.expect_id}:
            report["status"] = "blocked_target_mismatch"
            write_json(path, report)
            print("Grounded ID differs from the planned target; no edit executed.", flush=True)
            return
        report["status"] = "starting_owned_server"
        write_json(path, report)
        print("Molmo process exited. Starting owned Qwen server.", flush=True)
        started = perf_counter()
        with owned_server(command, output / "server.log", ROOT) as process:
            report["stage_seconds"]["server_startup"] = round(perf_counter() - started, 3)
            report["server_managed"] = True
            report["owned_server_pid"] = process.pid
            stage(
                "reasoning", "triad_inspect.py", ["reason", "--run", str(triad)],
                output, report, timeout=900,
            )
            reasoning = read_json(triad / "pipeline_report.json")
            if reasoning["status"] != "completed":
                raise RuntimeError("Grounded reasoning did not complete.")
            findings = reasoning["interpretation"]["findings"]
            if len(findings) != 1 or findings[0]["object_id"] == "unresolved":
                report["status"] = "blocked_unresolved"
            else:
                extra = []
                if args.expect_axis is not None:
                    extra = ["--expect-axis", args.expect_axis,
                             "--expect-factor", str(args.expect_factor)]
                if args.expect_operation is not None:
                    extra.extend(["--expect-operation", args.expect_operation])
                if args.color_only:
                    extra.append("--color-only")
                if args.expect_id is not None:
                    extra.extend(["--expect-id", args.expect_id])
                stage(
                    "editing", "edit_grounded_scene.py",
                    ["--run", str(triad), "--blender", str(blender),
                     "--target", args.target, "--goal", args.goal, "--output", str(edit),
                     "--operation", args.operation, *extra],
                    output, report, timeout=1500,
                )
                result = read_json(edit / "grounded_edit_report.json")
                report["selected_operation"] = result.get("selected_operation")
                if "tool_route" in result:
                    report["tool_route"] = result["tool_route"]
                if result["status"] == "blocked_unsupported":
                    report.update(status="blocked_unsupported", source_unchanged=True)
                elif result["status"] == "completed":
                    report.update(
                        status="completed", verification=result["verification"],
                        candidate=result["candidate"], candidate_view=result["candidate_view"],
                        source_unchanged=result["source_unchanged"],
                    )
                else:
                    raise RuntimeError("Grounded edit did not complete.")
        report["owned_server_stopped"] = True
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Task report: {path}", flush=True)
        raise
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Task report: {path}", flush=True)


if __name__ == "__main__":
    main()
