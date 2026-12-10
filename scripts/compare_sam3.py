"""Run SAM3 against the exact image and MoGe data of a saved SAM2 run."""

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from sam_geometry import observe_sam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reference_reconstruction import load_evidence
from src.spatial_transaction import write_json

PLANET_CONCEPTS = [
    {"label": "miniature tree", "shape": "upright foliage crown"},
    {"label": "grassy terrain", "shape": "surface region"},
    {"label": "sandy terrain", "shape": "surface region"},
    {"label": "ocean", "shape": "spherical surface"},
    {"label": "miniature planet", "shape": "spherical object"},
]


def summary(graph, overlay):
    counts = Counter(row["label"] for row in graph["instances"])
    return {"provider": graph["provider"], "checkpoint": graph["checkpoint"],
            "label_counts": dict(counts), "overlay": str(overlay),
            "peak_reserved_gib": graph.get("peak_reserved_gib")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Saved SAM2/MoGe run.")
    parser.add_argument("--output", required=True, type=Path, help="New SAM3 evidence directory.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="CUDA Python executable with Transformers SAM3 support.")
    parser.add_argument("--planet-prompts", action="store_true",
                        help="Use focused terrain and foliage prompts instead of the saved inventory.")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Optional crop of the MoGe-aligned image in original pixels.")
    args = parser.parse_args()
    try:
        source = args.source.resolve(strict=True)
        python = args.python.resolve(strict=True)
        evidence = load_evidence(source)
        baseline = json.loads((source / "sam/scene_graph.json").read_text(encoding="utf-8"))
        if baseline["provider"] != "sam2":
            raise ValueError("Expected a saved SAM2 baseline")
        inventory = json.loads((source / "sam/inventory.json").read_text(encoding="utf-8"))
        concepts = PLANET_CONCEPTS if args.planet_prompts else inventory["concepts"]
        if args.crop:
            left, top, right, bottom = args.crop
            height, width = evidence.valid.shape
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("Crop must be a nonempty rectangle inside the aligned image")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "moge").mkdir()
        image, maps = output / "moge/input.png", output / "moge/geometry.npz"
        shutil.copyfile(source / "moge/input.png", image)
        shutil.copyfile(source / "moge/geometry.npz", maps)
        report_path = output / "mask_comparison.json"
        report = {"status": "running", "source": str(source), "source_hashes": evidence.provenance,
                  "baseline": summary(baseline, source / "sam/instances.png"),
                  "concepts": concepts, "crop_xyxy_exclusive": args.crop,
                  "comparison": "focused probe" if args.planet_prompts or args.crop else "same concepts",
                  "note": "Counts measure detections. Review the overlays against the reference."}
        write_json(report_path, report)
        try:
            candidate = observe_sam(python, image, maps, concepts, output / "sam", 900,
                                    backend="sam3", crop=args.crop)
            report.update(status="completed", candidate=summary(candidate, "sam/instances.png"))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            detail = f"SAM3 failed. See {output / 'sam/sam.log'}"
            report.update(status="failed", error=str(exc), log="sam/sam.log")
            raise RuntimeError(detail) from exc
        finally:
            write_json(report_path, report)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Mask comparison: {report_path}")


if __name__ == "__main__":
    main()
