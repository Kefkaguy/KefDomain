"""Find tree boxes with Grounding DINO and replay saved evidence with SAM2."""

import argparse
import json
import shutil
import subprocess
import sys
from math import ceil, floor
from pathlib import Path

from PIL import Image
from sam_geometry import observe_sam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reference_reconstruction import load_evidence
from src.spatial_transaction import write_json

CHECKPOINT = "IDEA-Research/grounding-dino-tiny"


def views(crop, tiled):
    yield crop
    if tiled:
        x0, y0, x1, y1 = crop
        w, h = x1 - x0, y1 - y0
        for y in (y0, y0 + h // 4, y1 - h // 2):
            for x in (x0, x0 + w // 4, x1 - w // 2):
                yield (x, y, x + w // 2, y + h // 2)


def detect(image, crop, terms, threshold, *, tiled=False):
    import torch
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(CHECKPOINT, token=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        CHECKPOINT, token=False, use_safetensors=True).to(device).eval()
    rows = []
    for area in views(crop, tiled):
        view = image.crop(area)
        inputs = processor(images=view, text=[terms], return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=threshold, text_threshold=.18,
            target_sizes=[(view.height, view.width)])[0]
        for coords, score, phrase in zip(result["boxes"].tolist(), result["scores"].tolist(),
                                         result["text_labels"], strict=True):
            x0, y0, x1, y1 = coords
            if area != crop and (x0 < 2 or y0 < 2 or x1 > view.width - 2 or y1 > view.height - 2):
                continue
            box = [max(area[0], floor(x0) + area[0]), max(area[1], floor(y0) + area[1]),
                   min(area[2], ceil(x1) + area[0]), min(area[3], ceil(y1) + area[1])]
            if (4 <= box[2] - box[0] <= (crop[2] - crop[0]) / 3
                    and 4 <= box[3] - box[1] <= (crop[3] - crop[1]) / 3):
                rows.append({"box": box, "score": score, "phrase": phrase, "view": area})
    if not rows:
        return []
    retained = nms(torch.tensor([r["box"] for r in rows], dtype=torch.float32),
                   torch.tensor([r["score"] for r in rows]), .4)
    return [rows[i] for i in retained.tolist()[:40]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Saved SAM2/MoGe run.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sam-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--crop", type=int, nargs=4, required=True,
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--tiles", action="store_true", help="Also scan nine overlapping crops.")
    parser.add_argument("--phrase", action="append", help="Detector phrase; repeat for alternatives.")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be in (0, 1]")
    source, output = args.source.resolve(), args.output.resolve()
    evidence = load_evidence(source)
    height, width = evidence.valid.shape
    x0, y0, x1, y1 = args.crop
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        parser.error("Crop must lie within the saved MoGe image")
    inventory = json.loads((source / "sam/inventory.json").read_text(encoding="utf-8"))
    if not any(row["label"] == "trees" for row in inventory["concepts"]):
        parser.error("Saved inventory must include a 'trees' concept")
    output.mkdir(parents=True, exist_ok=False)
    (output / "moge").mkdir()
    image, maps = output / "moge/input.png", output / "moge/geometry.npz"
    shutil.copyfile(source / "moge/input.png", image)
    shutil.copyfile(source / "moge/geometry.npz", maps)
    terms = args.phrase or ["tree", "miniature conifer", "bushy tree"]
    with Image.open(image) as opened:
        detections = detect(opened.convert("RGB"), args.crop, terms, args.threshold, tiled=args.tiles)
    write_json(output / "tree_boxes.json", {"checkpoint": CHECKPOINT, "phrases": terms,
               "crop": args.crop, "tiles": args.tiles, "threshold": args.threshold, "detections": detections})
    if not detections:
        parser.exit(1, "Grounding DINO returned no eligible tree boxes\n")
    print(f"Grounding DINO found {len(detections)} candidate tree boxes", flush=True)
    import torch

    torch.cuda.empty_cache()
    points = {label: rows for label, rows in inventory["instance_points"].items() if label != "trees"}
    try:
        graph = observe_sam(args.sam_python, image, maps, inventory["concepts"], output / "sam", 600,
                            points=points, boxes={"trees": [row["box"] for row in detections]})
    except subprocess.SubprocessError:
        parser.exit(1, f"SAM2 failed. See {output / 'sam/sam.log'}\n")
    count = sum(row["label"] == "trees" or "trees" in row["aliases"] for row in graph["instances"])
    print(f"SAM2 retained {count} tree masks. Overlay: {output / 'sam/instances.png'}")


if __name__ == "__main__":
    main()
