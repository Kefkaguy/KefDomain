"""Run up to three model-directed artistic revisions, preserving the selected scene."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, read_run, write_json
from src.art_director import ART_SCHEMA, validate_art_plan
from src.revision_policy import REVIEW_SCHEMA, validate_review


def comparison(previous, candidate, destination):
    """Keep a single image request within the existing multimodal context budget."""
    sheet = Image.new("RGB", (768, 416), (22, 28, 38))
    draw = ImageDraw.Draw(sheet)
    for index, (path, label) in enumerate(((previous, "PREVIOUS"), (candidate, "CANDIDATE"))):
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), (384, 384))
            x = 384 * index + (384 - tile.width) // 2
            sheet.paste(tile, (x, 32 + (384 - tile.height) // 2))
        draw.text((index * 384 + 12, 9), label, fill="white")
    sheet.save(destination)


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
        "selection_method": "subjective model preference, gated by basic geometric validation",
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
            sheet = work / "comparison.png"
            comparison(best / "hero.png", candidate / "hero.png", sheet)
            entry["comparison_sha256"] = hashlib.sha256(sheet.read_bytes()).hexdigest()
            print(f"Iteration {i}: Qwen is comparing both renders.", flush=True)
            reviewed = ask(
                sheet,
                "Compare the two labeled renders, PREVIOUS (left) and CANDIDATE (right). "
                "Choose previous, candidate or tie based on the artistic goal, not novelty alone. "
                "Explain visible differences and suggest one supported next adjustment. "
                "Do not infer geometric faults solely from apparent orientation. "
                f"Goal: {args.goal}. Return JSON with preferred, reason and next_change.",
                REVIEW_SCHEMA,
            )
            write_json(work / "review_response.json", reviewed)
            review = validate_review(answer(reviewed))
            accepted = review["preferred"] == "candidate"
            if accepted:
                best, current = candidate, actual
            entry.update(status="reviewed", review=review, accepted=accepted, selected=str(best))
            feedback = review["reason"] + " Next: " + review["next_change"]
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
