"""Use visual feedback and measured geometry to edit an existing primitive assembly."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, write_json

from src.scene_edit import EDIT_SCHEMA, apply_scene_edit
from src.scene_plan import validate_scene

SYSTEM = (
    "You are an editable 3D scene modeling agent. Use the image for artistic judgment "
    "and Blender's measured geometry for spatial facts. All coordinates use Z up; "
    "the original studio camera views from (4,-6,3). Camera direction is not semantic front. "
    "Dimensions are full local extents before rotation, not scale factors. "
    "Object origins are centered in the local bounding box. Euler angles are degrees. "
    "Colors are linear RGB 0 to 1. Allowed primitives: box, sphere, cylinder, cone."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Directory with scene.blend.")
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--goal", required=True)
    args = parser.parse_args()
    if not 1 <= len(args.goal) <= 1000:
        parser.error("Goal length must be 1 to 1000 characters.")
    source = args.run.resolve(strict=True)
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    original = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if original.get("passed") is not True or original.get("completed") is not True:
        raise ValueError("Expected a completed, validated generic scene.")
    plan = validate_scene(json.dumps(original["plan"]))
    source_files = ("scene.blend", "hero.png", "report.json")
    hashes = {name: digest(source / name) for name in source_files}
    base = ROOT / "outputs" / "generic_edits"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    report_path = output / "edit_report.json"
    report = {
        "status": "planning", "goal": args.goal, "source": str(source),
        "source_sha256": hashes, "source_plan": plan,
        "artistic_improvement_verified": False,
    }
    write_json(report_path, report)
    try:
        evidence = [
            {
                "id": o["id"],
                "aabb": [
                    [round(x, 4) for x in o[key]]
                    for key in ("world_aabb_min", "world_aabb_max")
                ],
            }
            for o in original["objects"]
        ]
        prompt = (
            "Inspect the render and fix the requested design problem. Use the current object IDs "
            "and the measured world-space bounds. Work in a consistent relative scale. "
            "Return JSON with upsert (full object specs for objects to change or add), "
            "remove (existing IDs to delete, empty if none), and reason. "
            "Leave untouched objects out of upsert. Every upsert requires id, primitive, "
            "location, dimensions, rotation_deg and color. Maximum 32 total scene objects. "
            "Keep contacting parts aligned and avoid floating components or accidental overlaps. "
            "Do not output code. "
            f"Goal: {args.goal}. Current objects: "
            f"{json.dumps(plan['objects'], separators=(',', ':'))}. "
            f"Measured world AABBs (min,max): {json.dumps(evidence, separators=(',', ':'))}."
        )
        print("Qwen is inspecting the existing render and measured geometry.", flush=True)
        result = ask(source / "hero.png", prompt, EDIT_SCHEMA, system=SYSTEM, max_tokens=1800)
        write_json(output / "model_response.json", result)
        target, changes = apply_scene_edit(plan, answer(result))
        write_json(output / "plan.json", target)
        report.update(status="executing", target_plan=target, changes=changes)
        write_json(report_path, report)
        print(json.dumps({"changes": changes, "plan": target}, indent=2), flush=True)
        destination = output / "candidate"
        print("Blender is editing the saved scene in an isolated process.", flush=True)
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(ROOT / "scripts" / "build_scene.py"),
                 "--", "--plan", str(output / "plan.json"), "--output-dir", str(destination),
                 "--source-dir", str(source)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        measured = json.loads((destination / "report.json").read_text(encoding="utf-8"))
        if measured.get("passed") is not True or measured.get("completed") is not True:
            raise ValueError("Candidate did not pass basic geometry validation.")
        if measured["plan"] != target or measured["execution"] != "edit_saved_scene":
            raise ValueError("Candidate report does not match the approved edit.")
        if any(digest(source / name) != expected for name, expected in hashes.items()):
            raise ValueError("Source artifacts changed during the edit.")
        report.update(
            status="geometry_validated", candidate=str(destination), validation=measured,
            source_unchanged=True,
        )
        write_json(report_path, report)
        print("Geometry validated. Qwen is inspecting the edited scene.", flush=True)
        review = ask(
            destination / "hero.png",
            "Review the actual edited scene against the requested design goal. "
            "Identify remaining artistic or spatial concerns. You see only the edited render; "
            "do not assert comparative improvement or structural safety. "
            f"Goal: {args.goal}.",
            system=SYSTEM,
        )
        write_json(output / "review_response.json", review)
        report.update(status="completed", visual_review=answer(review))
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(report_path, report)
        print(f"Edit report: {report_path}", flush=True)
        raise
    write_json(report_path, report)
    print(json.dumps({
        "status": report["status"], "changes": changes,
        "source_unchanged": report["source_unchanged"], "visual_review": report["visual_review"],
        "candidate": str(destination),
    }, indent=2), flush=True)
    print(f"Edit report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
