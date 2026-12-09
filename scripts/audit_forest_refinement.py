"""Audit prior visual selections in both presentation orders, without Blender rerenders."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, read_run, write_json

from src.visual_audit import AUDIT_SCHEMA, counterbalanced_result, parse_preference


def make_sheet(left, right, destination):
    sheet = Image.new("RGB", (768, 416), (22, 28, 38))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate((left, right)):
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), (384, 384))
        x = 384 * index + (384 - tile.width) // 2
        sheet.paste(tile, (x, 32 + (384 - tile.height) // 2))
        draw.text((384 * index + 12, 9), ("LEFT", "RIGHT")[index], fill="white")
    sheet.save(destination)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    source = args.run.resolve(strict=True)
    original_report = source / "refinement_report.json"
    original = json.loads(original_report.read_text(encoding="utf-8"))
    if original.get("status") != "completed":
        raise ValueError("Expected completed refinement run.")
    reviewed = [item for item in original["iterations"] if item["status"] == "reviewed"]
    if not 1 <= len(reviewed) <= 3:
        raise ValueError("Expected one to three completed comparisons.")
    base = ROOT / "outputs" / "visual_audits"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    path = output / "audit_report.json"
    report = {
        "status": "running", "source": str(source),
        "source_report_sha256": digest(original_report),
        "goal": original["goal"], "comparisons": [],
        "method": "Same model, neutral labels, two presentation orders, no prior review shown.",
        "independent_quality_benchmark": False,
    }
    write_json(path, report)
    prompt = (
        "Compare the two labeled renders LEFT and RIGHT. Neither is identified as newer. "
        "Choose left, right, or tie by visual quality and the artistic goal. "
        "Judge visible composition, silhouette, lighting, palette, and terrain coherence. "
        "Do not reward novelty or infer geometric defects without evidence. "
        f"Goal: {original['goal']}. Return JSON with preferred and reason."
    )
    try:
        for item in reviewed:
            index = item["iteration"]
            work = output / f"iteration-{index:02d}"
            work.mkdir()
            previous = Path(item["previous"])
            candidate = Path(item["candidate"])
            _, prior_spec = read_run(previous)
            _, new_spec = read_run(candidate)
            left, right = previous / "hero.png", candidate / "hero.png"
            entry = {
                "iteration": index, "original_preference": item["review"]["preferred"],
                "originally_accepted": item["accepted"],
                "previous_spec": item["previous_spec"], "candidate_spec": item["proposed_spec"],
                "previous_image_sha256": digest(left), "candidate_image_sha256": digest(right),
                "status": "reviewing", "trials": [],
            }
            if prior_spec == new_spec:
                raise ValueError("The two scene specifications are identical.")
            report["comparisons"].append(entry)
            write_json(path, report)
            for order, first, second in (("forward", left, right), ("reverse", right, left)):
                sheet = work / f"{order}.png"
                make_sheet(first, second, sheet)
                print(f"Iteration {index}: {order} visual audit.", flush=True)
                result = ask(sheet, prompt, AUDIT_SCHEMA)
                write_json(work / f"{order}_response.json", result)
                preference = parse_preference(answer(result))
                entry["trials"].append({
                    "order": order, "image_sha256": digest(sheet), **preference,
                })
                write_json(path, report)
            outcome = counterbalanced_result(*(trial["preferred"] for trial in entry["trials"]))
            entry.update(status="completed", **outcome)
            entry["original_selection_supported"] = outcome["consensus"] == item["review"]["preferred"]
            write_json(path, report)
            print(json.dumps({
                "iteration": index, **outcome,
                "original_selection_supported": entry["original_selection_supported"],
            }, indent=2), flush=True)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Audit report: {path}", flush=True)
        raise
    write_json(path, report)
    print(f"Audit report: {path}", flush=True)


if __name__ == "__main__":
    main()
