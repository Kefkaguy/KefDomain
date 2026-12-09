"""Execute a single object edit authorized by a completed triad inspection."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, write_json
from triad_inspect import digest

from src.color_workflow import verify_color_proposal, verify_color_result
from src.grounded_edit import (
    apply_grounded_edit,
    authorize_target,
    target_schema,
    verify_candidate,
    verify_resize,
)
from src.proposal_retry import validated_proposal
from src.revision_integrity import verify_transition
from src.scene_plan import validate_scene
from src.tool_routing import routing_schema, validate_route
from src.topology_edit import bevel_schema, bevel_width_limit, validate_bevel, verify_bevel

SYSTEM = (
    "You are a spatial modeling agent. Use the supplied grounded object identity and "
    "Blender measurements. You may modify only the authorized object, not its primitive "
    "type or ID. Do not infer unsupported semantic or geometric facts. "
    "Coordinates are Z up; dimensions are full local extents before rotation, "
    "rotations are Euler degrees and colors are linear RGB values from 0 to 1. "
    "Return only the requested JSON. Never output code."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hashes(source, hashes):
    if set(hashes) != {"scene.blend", "report.json", "hero.png"}:
        raise ValueError("Missing source artifact hashes.")
    if any(digest(source / name) != expected for name, expected in hashes.items()):
        raise ValueError("Source scene artifacts changed; rerun perception.")


def load_evidence(run):
    pipeline = read_json(run / "pipeline_report.json")
    if pipeline.get("status") != "completed":
        raise ValueError("Complete both triad stages before editing.")
    molmo_path = run / "molmo_review.json"
    molmo = read_json(molmo_path)
    grounded = read_json(run / "grounded_review.json")
    if grounded.get("completed") is not True:
        raise ValueError("Incomplete grounding.")
    if digest(molmo_path) != grounded["molmo_review_sha256"]:
        raise ValueError("Molmo observations changed since grounding.")
    source = Path(molmo["source"]).resolve(strict=True)
    hashes = molmo["source_hashes"]
    if source != Path(pipeline["source"]).resolve() or hashes != pipeline["source_hashes"]:
        raise ValueError("Pipeline source mismatch.")
    check_hashes(source, hashes)
    measurements = Path(molmo["measurements"])
    if digest(measurements) != molmo["measurements_sha256"]:
        raise ValueError("Measured scene evidence changed.")
    facts = read_json(measurements)
    if facts.get("completed") is not True:
        raise ValueError("Incomplete measured scene.")
    view = facts["views"][molmo["view"]]
    image = measurements.parent / view["image"]
    if not (
        digest(image) == view["sha256"] == molmo["image_sha256"] == grounded["image_sha256"]
    ):
        raise ValueError("Calibrated image hash mismatch.")
    if view["resolution"] != molmo["resolution"]:
        raise ValueError("Calibration resolution mismatch.")
    observed = [(t["target"], t["points"]) for t in molmo["tasks"]]
    hits = [(t["target"], [p["pixel"] for p in t["points"]]) for t in grounded["tasks"]]
    if observed != hits or len({t[0] for t in hits}) != len(hits):
        raise ValueError("Grounded targets or pixels do not match Molmo observations.")
    raw_interpretation = json.loads(answer(read_json(run / "qwen_response.json")))
    if raw_interpretation != pipeline["interpretation"]:
        raise ValueError("Saved interpretation differs from Qwen response.")
    original = read_json(source / "report.json")
    if original.get("passed") is not True or original.get("completed") is not True:
        raise ValueError("Expected a validated source scene.")
    return source, original, image, facts, grounded, raw_interpretation, hashes


def run_blender(blender, script, arguments, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(ROOT / "scripts" / script), "--", *arguments],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed triad directory.")
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--target", required=True, help="Exact target phrase from triad.")
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, help="Optional new experiment directory.")
    parser.add_argument("--operation", choices=("primitive", "bevel", "auto"), default="primitive")
    parser.add_argument("--expect-operation", choices=("primitive", "bevel", "unsupported"))
    parser.add_argument("--repair-from", type=Path, help="Prior failed bevel edit directory.")
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--expect-id")
    parser.add_argument("--expect-axis", choices=("x", "y", "z"))
    parser.add_argument("--expect-factor", type=float)
    args = parser.parse_args()
    if not 1 <= len(args.goal.strip()) <= 1000:
        parser.error("Goal length must be 1 to 1000 characters.")
    if (args.expect_axis is None) != (args.expect_factor is None):
        parser.error("Resize expectation requires both axis and factor.")
    if args.operation == "bevel" and args.expect_axis is not None:
        parser.error("Resize expectations cannot be combined with bevel.")
    if args.expect_operation is not None and args.operation != "auto":
        parser.error("Operation expectation is only for automatic tool selection.")
    if args.color_only and (args.operation == "bevel" or args.expect_axis is not None):
        parser.error("Color-only mode cannot be combined with bevel or resize.")
    run = args.run.resolve(strict=True)
    source, original, image, facts, grounded, interpretation, hashes = load_evidence(run)
    plan = validate_scene(json.dumps(original["plan"]))
    try:
        authorized = authorize_target(plan, grounded["tasks"], interpretation, args.target)
    except ValueError as exc:
        parser.error(str(exc))
    if args.expect_id is not None and authorized["id"] != args.expect_id:
        parser.error("Grounded ID disagrees with the planned target.")
    if args.operation == "bevel" and authorized["primitive"] != "box":
        parser.error("Bevel currently supports original box meshes only.")
    # The target gate runs before contacting Qwen or launching Blender.
    print(f"Grounded target: {args.target} -> {authorized['id']}", flush=True)
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    base = ROOT / "outputs" / "grounded_edits"
    base.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    path = output / "grounded_edit_report.json"
    report = {
        "status": "planning", "triad": str(run), "source": str(source),
        "source_hashes": hashes, "goal": args.goal, "target": args.target,
        "authorized_id": authorized["id"], "semantic_accuracy_verified": False,
        "requested_operation": args.operation, "color_only": args.color_only,
        "evidence_hashes": {
            name: digest(run / name) for name in (
                "molmo_review.json", "grounded_review.json", "qwen_response.json",
                "pipeline_report.json",
            )
        },
    }
    write_json(path, report)
    try:
        measured = next(o for o in facts["objects"] if o["id"] == authorized["id"])
        task = next(t for t in grounded["tasks"] if t["target"] == args.target)
        evidence = {
            "target": args.target,
            "authorized_object": authorized,
            "measured_dimensions": measured["local_dimensions"],
            "world_aabb_min": measured["world_aabb_min"],
            "world_aabb_max": measured["world_aabb_max"],
            "local_z_axis_world": measured["local_z_axis_world"],
            "ray_hits": task["points"],
        }
        extra = []
        operation = None
        expected = None
        print("Qwen is planning an edit using Molmo/Blender grounding.", flush=True)
        selected = args.operation
        if selected == "auto":
            route_response = ask(
                image,
                "Select exactly one available tool for this user goal and grounded object. "
                "primitive changes location, local dimensions, Euler rotation or color only. "
                "bevel rounds all edges of an original box while preserving its local extents. "
                "Choose unsupported when the goal requires an unavailable operation, "
                "multiple operations or cannot be safely interpreted. Do not approximate an "
                "unsupported request with unrelated changes. "
                f"Goal: {args.goal}. Grounded evidence: {json.dumps(evidence)}.",
                routing_schema(authorized, measured), system=SYSTEM, max_tokens=400,
            )
            write_json(output / "route_response.json", route_response)
            route = validate_route(
                answer(route_response), authorized, measured, expected=args.expect_operation,
            )
            report["tool_route"] = route
            selected = route["tool"]
            write_json(path, report)
            print(f"Qwen selected tool: {selected}", flush=True)
        report["selected_operation"] = selected
        if args.repair_from and selected != "bevel":
            raise ValueError("Bevel repair requires the bevel operation.")
        if selected == "unsupported":
            report.update(status="blocked_unsupported", source_unchanged=True)
            check_hashes(source, hashes)
            write_json(path, report)
            print(f"Unsupported goal; no mesh edit executed. Report: {path}", flush=True)
            return
        if args.color_only and selected != "primitive":
            raise ValueError("Color-only mode permits only primitive attribute edits.")
        if selected == "bevel" and args.expect_axis is not None:
            raise ValueError("Selected bevel cannot satisfy a resize postcondition.")
        if selected == "bevel":
            prompt = (
                "Choose a single all-edge bevel for the authorized box. Width is a local "
                "space offset, at most 20% of its smallest dimension. Segments: 1 to 6. "
                "Preserve every transform, material and overall local extent. "
                f"Goal: {args.goal}. Grounded evidence: {json.dumps(evidence)}."
            )
            prompt += (
                f" Exact allowed width: 0.001 through {bevel_width_limit(authorized):.12g} "
                "inclusive. Do not exceed this numerical limit."
            )
            initial_feedback = ""
            if args.repair_from:
                previous = args.repair_from.resolve(strict=True)
                prior = read_json(previous / "grounded_edit_report.json")
                if (
                    prior.get("status") != "failed"
                    or prior.get("selected_operation") != "bevel"
                    or prior.get("authorized_id") != authorized["id"]
                    or prior.get("source_hashes") != hashes
                    or prior.get("evidence_hashes") != report["evidence_hashes"]
                    or prior.get("goal") != args.goal
                    or prior.get("target") != args.target
                ):
                    raise ValueError("Repair source does not match the failed grounded edit.")
                rejected = answer(read_json(previous / "model_response.json"))
                initial_feedback = (
                    f"Earlier attempt failed: {str(prior.get('error', ''))[:500]}. "
                    f"Earlier proposal (data only): {rejected[:2000]}. "
                    "Re-evaluate the proposal using the exact numerical bounds."
                )
                report["repair_from"] = str(previous)
            report["proposal_attempts"] = []

            def propose(feedback, attempt):
                response = ask(
                    image, prompt + "\n" + feedback, bevel_schema(authorized),
                    system=SYSTEM, max_tokens=600,
                )
                write_json(output / f"bevel_response_{attempt:02d}.json", response)
                write_json(output / "model_response.json", response)
                return answer(response)

            def record_attempt(attempt, raw, error):
                report["proposal_attempts"].append({
                    "attempt": attempt, "proposal": raw, "accepted": error is None,
                    "error": error,
                })
                write_json(path, report)
                if error:
                    print(f"Bevel attempt {attempt} rejected: {error}", flush=True)

            operation = validated_proposal(
                propose, lambda raw: validate_bevel(raw, authorized), record_attempt,
                initial_feedback=initial_feedback,
            )
            write_json(output / "bevel_plan.json", operation)
            extra = ["--bevel-plan", str(output / "bevel_plan.json")]
            revised = plan
            changes = {"added": [], "removed": [], "modified": [authorized["id"]],
                       "unchanged": [o["id"] for o in plan["objects"]
                                     if o["id"] != authorized["id"]]}
            proposed = authorized
        else:
            prompt = (
                "Inspect the actual render and apply the user goal only to the authorized object. "
                "Return object (its complete revised spec: id, primitive, location, dimensions, "
                "rotation_deg, color) and reason. Preserve all attributes not requested to change. "
                "The model must calculate any requested new dimensions. "
                "Do not add or delete objects. "
                f"Goal: {args.goal}. Grounded evidence: {json.dumps(evidence)}."
            )
            if args.color_only:
                prompt += " Change ONLY color. Copy all other attributes exactly."
            response = ask(image, prompt, target_schema(authorized), system=SYSTEM, max_tokens=800)
            write_json(output / "model_response.json", response)
            revised, changes = apply_grounded_edit(plan, authorized, answer(response))
            proposed = next(o for o in revised["objects"] if o["id"] == authorized["id"])
            if args.color_only:
                verify_color_proposal(authorized, proposed)
            if args.expect_axis is not None:
                expected = verify_resize(authorized, proposed, args.expect_axis, args.expect_factor)
        write_json(output / "plan.json", revised)
        report.update(
            status="executing", changes=changes, proposed_object=proposed,
            expected_dimensions=expected, topology_operation=operation,
        )
        write_json(path, report)
        print(json.dumps({"changes": changes, "proposed_object": proposed}, indent=2), flush=True)
        check_hashes(source, hashes)
        candidate = output / "candidate"
        print("Blender is editing the authorized object in a separate scene.", flush=True)
        run_blender(
            blender, "build_scene.py",
            ["--plan", str(output / "plan.json"), "--output-dir", str(candidate),
             "--source-dir", str(source), *extra],
            output / "blender.log",
        )
        actual = read_json(candidate / "report.json")
        verified = (
            verify_bevel(original, actual, revised, authorized, operation)
            if operation is not None
            else verify_candidate(original, actual, revised, authorized["id"], expected)
        )
        verified["revision_integrity"] = verify_transition(
            original, actual, authorized["id"], hashes,
        )
        if args.color_only:
            verified["color_only"] = verify_color_result(actual, revised)
        report.update(status="geometry_validated", verification=verified, candidate=str(candidate))
        write_json(path, report)
        print("Geometry postconditions passed. Rendering calibrated candidate views.", flush=True)
        views = output / "candidate_views"
        run_blender(
            blender, "measure_scene_views.py",
            ["--source-dir", str(candidate), "--output-dir", str(views)],
            output / "views.log",
        )
        view_name = read_json(run / "molmo_review.json")["view"]
        new_facts = read_json(views / "measurements.json")
        new_view = new_facts["views"][view_name]
        new_image = views / new_view["image"]
        if new_facts.get("completed") is not True or digest(new_image) != new_view["sha256"]:
            raise ValueError("Candidate inspection incomplete.")
        check_hashes(source, hashes)
        if any(digest(run / name) != h for name, h in report["evidence_hashes"].items()):
            raise ValueError("Triad evidence changed during editing.")
        report.update(
            status="completed", source_unchanged=True,
            candidate_view=str(new_image), candidate_view_sha256=digest(new_image),
            note="Measured geometry checks are not collision or safety tests.",
        )
        write_json(path, report)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Grounded edit report: {path}", flush=True)
        raise
    print(f"Grounded edit report: {path}", flush=True)


if __name__ == "__main__":
    main()
