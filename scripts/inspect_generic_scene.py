"""Ask the local model to inspect multiple views with measured object axes."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, write_json

from src.spatial_inspection import REVIEW_SCHEMA, VIEW_NAMES, validate_inspection


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, help="Optional new experiment directory.")
    args = parser.parse_args()
    if not 1 <= len(args.goal) <= 1000:
        parser.error("Goal must contain 1 to 1000 characters.")
    source = args.run.resolve(strict=True)
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    hashes = {name: digest(source / name) for name in ("scene.blend", "report.json", "hero.png")}
    base = ROOT / "outputs" / "generic_inspections"
    base.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    path = output / "inspection_report.json"
    report = {
        "status": "measuring", "source": str(source), "source_hashes": hashes,
        "goal": args.goal, "semantic_correctness_verified": False,
    }
    write_json(path, report)
    try:
        measured = output / "views"
        print("Blender is measuring object axes and rendering four views.", flush=True)
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(ROOT / "scripts" / "measure_scene_views.py"),
                 "--", "--source-dir", str(source), "--output-dir", str(measured)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        facts = json.loads((measured / "measurements.json").read_text(encoding="utf-8"))
        if facts.get("completed") is not True or set(facts["views"]) != set(VIEW_NAMES):
            raise ValueError("Incomplete spatial inspection.")
        sheet = Image.new("RGB", (768, 816), (22, 28, 38))
        draw = ImageDraw.Draw(sheet)
        for i, name in enumerate(VIEW_NAMES):
            image = measured / facts["views"][name]["image"]
            if digest(image) != facts["views"][name]["sha256"]:
                raise ValueError("View hash mismatch.")
            x, y = (i % 2) * 384, (i // 2) * 408
            draw.text((x + 10, y + 5), name, fill="white")
            with Image.open(image) as tile:
                sheet.paste(tile.convert("RGB"), (x, y + 24))
        image = output / "contact_sheet.png"
        sheet.save(image)
        evidence = [
            {
                "id": obj["id"],
                "dims": [round(v, 4) for v in obj["local_dimensions"]],
                "center": [round(v, 4) for v in obj["world_center"]],
                "z_axis": [round(v, 4) for v in obj["local_z_axis_world"]],
                "z_minus": [round(v, 4) for v in obj["local_z_minus_world"]],
                "z_plus": [round(v, 4) for v in obj["local_z_plus_world"]],
            }
            for obj in facts["objects"]
        ]
        # The first benchmark is intentionally small to fit the local model context.
        if len(evidence) > 12:
            raise ValueError("Initial multi-view review supports at most 12 objects.")
        report.update(status="reviewing", measurements=str(measured / "measurements.json"))
        write_json(path, report)
        print("Qwen is inspecting four views and the measured axes.", flush=True)
        result = ask(
            image,
            "Review all four views. Camera labels specify world-side viewpoints, not semantic "
            "front or rear. Pick the view that best presents the object. Use the measured "
            "local Z endpoints to interpret tilt, not image perspective. Compare relative "
            "positions of relevant parts. Report findings using exact supplied IDs. "
            "Separate visible appearance from measured geometry. Do not claim collision, "
            "contact or structural safety. Return preferred_view, findings and reason. "
            f"Goal: {args.goal}. Measured objects: {json.dumps(evidence, separators=(',', ':'))}.",
            REVIEW_SCHEMA,
            system="You are a spatial modeling reviewer. Blender measurements are authoritative.",
            max_tokens=900,
        )
        write_json(output / "model_response.json", result)
        review = validate_inspection(answer(result), [obj["id"] for obj in evidence])
        if any(digest(source / name) != expected for name, expected in hashes.items()):
            raise ValueError("Source files changed.")
        report.update(
            status="completed", review=review, source_unchanged=True,
            contact_sheet_sha256=digest(image),
        )
        write_json(path, report)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Inspection report: {path}", flush=True)
        raise
    print(f"Inspection report: {path}", flush=True)


if __name__ == "__main__":
    main()
