"""Calibrate fresh views of a saved candidate without loading an AI model."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edit_grounded_scene import check_hashes, digest, read_json, run_blender, write_json

from src.spatial_inspection import VIEW_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Saved candidate scene directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    args = parser.parse_args()
    source = args.run.resolve(strict=True)
    original = read_json(source / "report.json")
    if original.get("passed") is not True or original.get("completed") is not True:
        parser.error("Expected a validated, completed scene.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    hashes = {name: digest(source / name) for name in ("scene.blend", "report.json", "hero.png")}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "inspection_report.json"
    report = {
        "status": "measuring", "source": str(source), "source_hashes": hashes,
        "semantic_correctness_verified": False, "model_review_performed": False,
    }
    write_json(path, report)
    try:
        measured = output / "views"
        run_blender(
            blender, "measure_scene_views.py",
            ["--source-dir", str(source), "--output-dir", str(measured)],
            output / "blender.log",
        )
        facts_path = measured / "measurements.json"
        facts = read_json(facts_path)
        if facts.get("completed") is not True or set(facts["views"]) != set(VIEW_NAMES):
            raise ValueError("Incomplete calibrated views.")
        for view in facts["views"].values():
            if digest(measured / view["image"]) != view["sha256"]:
                raise ValueError("View hash mismatch.")
        check_hashes(source, hashes)
        report.update(status="completed", measurements=str(facts_path), source_unchanged=True)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        raise
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
