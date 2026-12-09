"""Decompose a color-design goal and execute up to three sequential grounded edits."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, write_json
from edit_grounded_scene import check_hashes, digest, read_json

from src.color_workflow import color_plan_schema, validate_color_plan
from src.model_runtime import owned_server, require_free_port, server_command
from src.scene_plan import validate_scene
from src.spatial_inspection import VIEW_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", choices=VIEW_NAMES, required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--expect-ids", nargs="+")
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned Molmo code and explicitly pass --trust-remote-code.")
    if not 1 <= len(args.goal.strip()) <= 1000:
        parser.error("Goal length must be 1 to 1000 characters.")
    source = args.run.resolve(strict=True)
    original = read_json(source / "report.json")
    if original.get("passed") is not True or original.get("completed") is not True:
        parser.error("Use a completed validated scene.")
    plan = validate_scene(json.dumps(original["plan"]))
    ids = [o["id"] for o in plan["objects"]]
    if args.expect_ids is not None and (
        len(args.expect_ids) != len(set(args.expect_ids))
        or not 1 <= len(args.expect_ids) <= 3
        or not set(args.expect_ids).issubset(ids)
    ):
        parser.error("Expected IDs must be one to three distinct known objects.")
    exe = shutil.which(args.server_exe)
    if exe is None:
        parser.error("llama-server not found.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    require_free_port()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "workflow_report.json"
    hashes = {name: digest(source / name) for name in ("report.json", "scene.blend", "hero.png")}
    command = server_command(exe, args.server_model)
    report = {
        "status": "starting", "goal": args.goal, "source": str(source),
        "source_hashes": hashes, "stage_seconds": {}, "completed_steps": [],
        "semantic_accuracy_verified": False, "artistic_quality_verified": False,
    }

    def stage(name, script, arguments, timeout):
        report["status"] = name
        write_json(path, report)
        log_path = output / f"{name}.log"
        print(f"{name}: see {log_path}", flush=True)
        started = perf_counter()
        try:
            with log_path.open("wb") as log:
                subprocess.run(
                    [sys.executable, "-u", str(ROOT / "scripts" / script), *arguments],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True,
                )
        finally:
            report["stage_seconds"][name] = round(perf_counter() - started, 3)
            write_json(path, report)

    def calibrate(scene, inspection, name):
        stage(
            name, "prepare_revision.py",
            ["--run", str(scene), "--output", str(inspection), "--blender", str(blender)], 400,
        )
        inspected = read_json(inspection / "inspection_report.json")
        if inspected.get("status") != "completed":
            raise ValueError("Revision calibration did not complete.")
        check_hashes(scene, inspected["source_hashes"])
        facts_path = Path(inspected["measurements"])
        facts = read_json(facts_path)
        view = facts["views"][args.view]
        image = facts_path.parent / view["image"]
        if digest(image) != view["sha256"]:
            raise ValueError("Calibrated view hash mismatch.")
        return facts, image

    write_json(path, report)
    try:
        inspection = output / "initial_inspection"
        baseline, image = calibrate(source, inspection, "initial_calibration")
        check_hashes(source, hashes)
        evidence = [
            {"id": o["id"], "primitive": o["primitive"], "color": o["color"],
             "dimensions": o["dimensions"], "location": o["location"]}
            for o in plan["objects"]
        ]
        report["status"] = "planning"
        write_json(path, report)
        started = perf_counter()
        print("Qwen is decomposing the color-design goal.", flush=True)
        with owned_server(command, output / "planning_server.log", ROOT):
            response = ask(
                image,
                "Decompose this color-only design goal into one to three distinct existing "
                "object edits. Each step must have a known object_id, a visually descriptive "
                "target phrase for the perception model, and a concise color-only goal. "
                "Preserve every other attribute and object. No geometry or new objects. "
                "Only select objects requested by the user. The render is the chosen view. "
                "Only choose visible objects. "
                f"User goal: {args.goal}. Object specifications: {json.dumps(evidence)}.",
                color_plan_schema(ids),
                system="You are a spatial design task planner. Return only the structured plan.",
                max_tokens=900,
            )
            write_json(output / "plan_response.json", response)
            steps = validate_color_plan(answer(response), ids, args.expect_ids)
        report["stage_seconds"]["planning"] = round(perf_counter() - started, 3)
        report["plan"] = steps
        write_json(path, report)
        check_hashes(source, hashes)
        print(json.dumps(steps, indent=2), flush=True)
        current = source
        for i, step in enumerate(steps["steps"], 1):
            destination = output / f"step-{i:02d}"
            stage(
                f"edit_{i:02d}", "run_grounded_task.py",
                [
                    "--inspection", str(inspection), "--view", args.view,
                    "--target", step["target"], "--goal", step["goal"],
                    "--operation", "auto", "--expect-operation", "primitive", "--color-only",
                    "--expect-id", step["object_id"], "--output", str(destination),
                    "--blender", str(blender), "--server-exe", exe,
                    "--server-model", args.server_model, "--trust-remote-code",
                ],
                3600,
            )
            result = read_json(destination / "task_report.json")
            if result.get("status") != "completed":
                raise ValueError(f"Step {i} stopped: {result.get('status')}")
            if result["verification"]["authorized_id"] != step["object_id"]:
                raise ValueError("Executed target differs from planned target.")
            if not result["verification"]["color_only"]["all_mesh_fingerprints_unchanged"]:
                raise ValueError("Geometry lock failed.")
            current = Path(result["candidate"])
            report["completed_steps"].append({
                "object_id": step["object_id"], "task_report": str(destination / "task_report.json"),
                "candidate": str(current), "verification": result["verification"],
            })
            write_json(path, report)
            if i < len(steps["steps"]):
                inspection = output / f"inspection-{i:02d}"
                calibrate(current, inspection, f"calibrate_{i:02d}")
        final = read_json(current / "report.json")
        initial_fingerprints = {o["id"]: o["mesh_fingerprint"] for o in baseline["objects"]}
        final_fingerprints = {o["id"]: o["mesh_fingerprint"] for o in final["objects"]}
        if final_fingerprints != initial_fingerprints:
            raise ValueError("End-to-end geometry fingerprint comparison failed.")
        changed = {s["object_id"] for s in steps["steps"]}
        old_specs = {o["id"]: o for o in plan["objects"]}
        new_specs = {o["id"]: o for o in final["plan"]["objects"]}
        if set(old_specs) != set(new_specs):
            raise ValueError("End-to-end object set changed.")
        for name in ids:
            old, new = old_specs[name], new_specs[name]
            if any(old[k] != new[k] for k in old if k != "color"):
                raise ValueError("End-to-end noncolor attribute changed.")
            if (old["color"] != new["color"]) != (name in changed):
                raise ValueError("End-to-end changed colors differ from the plan.")
        check_hashes(source, hashes)
        report.update(
            status="completed", candidate=str(current), source_unchanged=True,
            all_mesh_fingerprints_unchanged=True,
            changed_color_ids=sorted(changed),
            color_changes={
                name: {"before": old_specs[name]["color"], "after": new_specs[name]["color"]}
                for name in sorted(changed)
            },
        )
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Workflow report: {path}", flush=True)
        raise
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Workflow report: {path}", flush=True)


if __name__ == "__main__":
    main()
