"""Probe box output availability and two-view pointing with the pinned Molmo model."""

import argparse
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "allenai/Molmo3-4B"
REVISION = "652d8f8166420a34bab1cde0a841290eb1c43f4d"


def finite_vector(value, length):
    return (
        isinstance(value, (list, tuple)) and len(value) == length
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)
    )


def box_summary(answer):
    boxes = [
        c for item in answer.get("multi_modal", [])
        if item.get("type") == "bounding_boxes_3d"
        for c in item.get("coordinates", [])
    ]
    usable = [
        b for b in boxes
        if finite_vector(b.get("center"), 3)
        and b["center"][2] > 0
        and finite_vector(b.get("size"), 3)
        and all(v > 0 for v in b["size"])
    ]
    return {
        "returned_boxes": len(boxes),
        "boxes_with_finite_center_and_positive_size": len(usable),
        "centers_and_sizes": [
            {"center": b["center"], "size": b["size"]} for b in usable
        ],
        "rotation_validated": False,
    }


def point_summary(answer, images):
    points = [
        c for item in answer.get("multi_modal", [])
        if item.get("type") == "points"
        for c in item.get("coordinates", [])
    ]
    matches = {}
    for p in points:
        index = p.get("mm_ix")
        if not isinstance(index, int) or not 0 <= index < len(images):
            continue
        w, h = images[index].size
        if not finite_vector([p.get("x"), p.get("y")], 2):
            continue
        # The orthographic smoke-test sphere is centered and has radius 1,
        # with scale 2.8. Use a conservative interior radius of 0.25 W.
        distance = math.hypot(p["x"] - w / 2, p["y"] - h / 2)
        if 0 <= p["x"] < w and 0 <= p["y"] < h and distance <= 0.25 * w:
            matches.setdefault(index, []).append(round(distance, 3))
    return {
        "returned_points": len(points),
        "matched_view_indices": sorted(matches),
        "distances_to_image_center_px": matches,
        "both_views_pointed": len(matches) == len(images),
        "note": "Same centered sphere in two views; not exact surface correspondence.",
    }


def load_image(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path, required=True)
    parser.add_argument("--coffee", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review the pinned upstream code before enabling remote code.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required.")
    coffee = load_image(args.coffee)
    scene = load_image(args.fixture / "scene.png")
    views = [load_image(args.smoke_run / f"{v}.png") for v in ("front", "side")]
    if scene.size != (512, 512) or any(v.size != (512, 512) for v in views):
        raise ValueError("Unexpected fixture resolution.")
    base = Path("outputs/molmo_boxes_multiview")
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    report = {"model": MODEL, "revision": REVISION, "tasks": []}
    path = output / "report.json"
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    # Square image, horizontal sensor fit, square pixels; effective VFOV = HFOV.
    fov = math.degrees(2 * math.atan(36 / (2 * 35)))
    tasks = [
        ("coffee_box", [coffee], "Find the 3D boxes for cup.", "box"),
        ("red_box", [scene],
         f"Find the 3D boxes for red cube, vfov={fov:.2f} and hfov={fov:.2f}.", "box"),
        ("blue_box", [scene],
         f"Find the 3D boxes for blue cube, vfov={fov:.2f} and hfov={fov:.2f}.", "box"),
        ("two_view_point", views,
         "Point to the green sphere in each of the two images.", "point"),
    ]
    for name, images, prompt, kind in tasks:
        messages = [{"role": "user", "content": [
            *({"type": "image"} for _ in images), {"type": "text", "text": prompt},
        ]}]
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            inputs = processor.apply_chat_template(
                messages, images=images, tokenize=True,
            ).to("cuda")
            result = model.generate(
                **inputs, max_new_tokens=256, do_sample=False, return_dict_in_generate=True,
            )
            ids = result.sequences[0, inputs["input_ids"].shape[1]:]
            answer = processor.decode(ids, result.grounding[0], images=images)
        torch.cuda.synchronize()
        entry = {
            "task": name, "prompt": prompt,
            "seconds": round(perf_counter() - start, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "answer": answer,
            "metrics": box_summary(answer) if kind == "box" else point_summary(answer, images),
        }
        report["tasks"].append(entry)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(entry, indent=2), flush=True)
        del inputs, result, ids
    print(f"Report: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
