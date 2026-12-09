"""Run up to three model-directed artistic revisions, preserving the selected scene."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_forest_refinement import make_sheet
from direct_forest_revision import answer, ask, read_run, write_json

from src.art_director import ART_SCHEMA, validate_art_plan
from src.visual_audit import AUDIT_SCHEMA, counterbalanced_result, parse_preference


def signature(spec):
    return json.dumps(asdict(spec), sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--iterations", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--goal", default="Improve the planet as a cohesive low-poly forest world.")
    args = parser.parse_args()
    if not 1 <= len(args.goal) <= 1000:
        parser.error("Goal length must be 1 to 1000 characters.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    source = args.run.resolve(strict=True)
    _, current = read_run(source)
    best = source
    seen = {signature(current)}
    base = ROOT / "outputs" / "refinement"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    report_path = output / "refinement_report.json"
    report = {
        "status": "running", "source": str(source), "selected": str(best),
        "goal": args.goal, "iteration_limit": args.iterations,
        "selection_method": "neutral counterbalanced preference, gated by basic geometry validation",
        "artistic_improvement_verified": False, "iterations": [],
    }
    write_json(report_path, report)
    feedback = "No comparison feedback yet."
    try:
        for i in range(1, args.iterations + 1):
            work = output / f"iteration-{i:02d}"
            work.mkdir()
            entry = {
                "iteration": i, "status": "planning", "previous": str(best),
                "previous_spec": asdict(current),
            }
            report["iterations"].append(entry)
            write_json(report_path, report)
            print(f"Iteration {i}: Qwen is planning from the selected render.", flush=True)
            prompt = (
                "Inspect the attached render. Propose one artistically meaningful revision. "
                "Return all seven editable settings and a short reason. "
                "tree_count: integer 20 to 150; relief: number 0 to 0.12 (radius fraction); "
                "terrain_style: rolling or alpine (sharper ridges, rocky elevations); "
                "distribution: uniform or groves; tree_style: classic or varied; "
                "palette: green or autumn; lighting: soft or cinematic. "
                "Do not invent unsupported tools. Preserve settings that need no change. "
                "At least one setting must change. Avoid previously tried specifications. "
                f"Current: {signature(current)}. Goal: {args.goal}. "
                f"Previous advisory feedback: {feedback[:1200]}"
            )
            planned = ask(best / "hero.png", prompt, ART_SCHEMA)
            write_json(work / "plan_response.json", planned)
            proposed, reason = validate_art_plan(current, answer(planned))
            if signature(proposed) in seen:
                entry.update(status="skipped_repeat", rationale=reason)
                feedback = "The previous proposal repeated an earlier configuration. Try a new one."
                write_json(report_path, report)
                continue
            seen.add(signature(proposed))
            entry.update(status="executing", proposed_spec=asdict(proposed), rationale=reason)
            write_json(work / "spec.json", asdict(proposed))
            write_json(report_path, report)
            candidate = work / "candidate"
            print(f"Iteration {i}: running Blender.", flush=True)
            with (work / "blender.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                     "--python", str(ROOT / "scripts" / "generate_forest_planet.py"),
                     "--", "--spec", str(work / "spec.json"), "--output-dir", str(candidate)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
                )
            metrics, actual = read_run(candidate)
            if actual != proposed or metrics["tree_count"] != proposed.tree_count:
                raise ValueError("Generated scene does not match validated specification.")
            entry.update(status="reviewing", candidate=str(candidate), validation=metrics)
            write_json(report_path, report)
            trials = []
            entry["comparison_trials"] = trials
            prompt = (
                "Compare the two labeled renders LEFT and RIGHT. Neither is identified as newer. "
                "Choose left, right, or tie by visual quality and the artistic goal. "
                "Judge visible composition, silhouette, lighting, palette and terrain coherence. "
                "Do not reward novelty or infer geometric defects without evidence. "
                f"Goal: {args.goal}. Return JSON with preferred and reason."
            )
            for order, left, right in (
                ("forward", best, candidate), ("reverse", candidate, best),
            ):
                sheet = work / f"comparison-{order}.png"
                make_sheet(left / "hero.png", right / "hero.png", sheet)
                print(f"Iteration {i}: Qwen is reviewing {order} order.", flush=True)
                response = ask(sheet, prompt, AUDIT_SCHEMA)
                write_json(work / f"review-{order}-response.json", response)
                preference = parse_preference(answer(response))
                trials.append({
                    "order": order,
                    "image_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
                    **preference,
                })
                write_json(report_path, report)
            outcome = counterbalanced_result(*(trial["preferred"] for trial in trials))
            accepted = outcome["consensus"] == "candidate"
            if accepted:
                best, current = candidate, actual
            review = {
                "preferred": outcome["consensus"],
                "reason": "Forward: " + trials[0]["reason"] + " Reverse: " + trials[1]["reason"],
            }
            entry.update(
                status="reviewed", review=review, comparison_outcome=outcome,
                accepted=accepted, selected=str(best),
            )
            feedback = (
                f"Counterbalanced review: {outcome['consensus']}. "
                f"Forward preference ({outcome['forward_identity']}): {trials[0]['reason']} "
                f"Reverse preference ({outcome['reverse_identity']}): {trials[1]['reason']}"
            )
            report["selected"] = str(best)
            write_json(report_path, report)
            print(json.dumps({
                "iteration": i, "accepted": accepted, "review": review, "selected": str(best),
            }, indent=2), flush=True)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(report_path, report)
        print(f"Refinement report: {report_path}", flush=True)
        raise
    write_json(report_path, report)
    print(f"Selected scene: {best}", flush=True)
    print(f"Refinement report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
