"""Probe Molmo depth and normals at Blender ray-cast reference points."""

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
POINT_TOLERANCE_PX = 8.0


def angle_degrees(a, b):
    denominator = math.sqrt(sum(v * v for v in a) * sum(v * v for v in b))
    if not denominator or not math.isfinite(denominator):
        raise ValueError("Invalid normal vector.")
    cosine = sum(x * y for x, y in zip(a, b, strict=True)) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def evaluate(answer, sample, kind, size):
    coords = [
        c
        for item in answer.get("multi_modal", [])
        if item.get("type") == kind
        for c in item.get("coordinates", [])
    ]
    if len(coords) != 1:
        return {"valid": False, "error": f"Expected one grounded point; got {len(coords)}."}
    c = coords[0]
    try:
        if c.get("mm_ix", 0) != 0:
            raise ValueError("Unexpected image index.")
        x, y = float(c["x"]), float(c["y"])
        w, h = size
        offset = math.hypot(x - sample["x_norm"] * w, y - sample["y_norm"] * h)
        if not math.isfinite(offset) or not (0 <= x < w and 0 <= y < h):
            raise ValueError("Invalid point coordinates.")
        if offset > POINT_TOLERANCE_PX:
            return {"valid": False, "point_offset_px": offset, "error": "Point mismatch."}
        result = {"valid": True, "point_offset_px": offset}
        if kind == "points_3d":
            depth = float(c["depth"])
            if not math.isfinite(depth) or depth <= 0:
                raise ValueError("Invalid or missing depth.")
            z = sample["depth_z_m"]
            ray = sample["ray_distance_m"]
            result.update(
                predicted_depth_m=depth,
                reference_z_m=z,
                reference_ray_m=ray,
                absolute_error_vs_z_m=abs(depth - z),
                relative_error_vs_z=abs(depth - z) / z,
                absolute_error_vs_ray_m=abs(depth - ray),
            )
        else:
            normal = [float(c[key]) for key in ("nx", "ny", "nz")]
            if not all(math.isfinite(v) for v in normal):
                raise ValueError("Nonfinite normal.")
            result.update(
                predicted_normal=normal,
                reference_normal=sample["normal_camera_cv"],
                normal_length=math.sqrt(sum(v * v for v in normal)),
                angular_error_deg=angle_degrees(normal, sample["normal_camera_cv"]),
            )
        return result
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"valid": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned upstream code before enabling remote code.")
    fixture = args.fixture.resolve()
    truth = json.loads((fixture / "ground_truth.json").read_text(encoding="utf-8"))
    with Image.open(fixture / "scene.png") as source:
        image = source.convert("RGB")
    if list(image.size) != truth["resolution"]:
        raise ValueError("Image resolution does not match ground truth.")
    if truth["camera_coordinates"] != "x right, y down, z forward":
        raise ValueError("Unexpected camera convention.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable.")
    root = Path(__file__).resolve().parents[1]
    base = root / "outputs" / "molmo_3d"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    start = perf_counter()
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    torch.cuda.synchronize()
    report = {
        "model": MODEL, "revision": REVISION, "precision": "bfloat16",
        "fixture": fixture.name, "load_seconds": round(perf_counter() - start, 3),
        "point_tolerance_px": POINT_TOLERANCE_PX,
        "depth_convention": "Unconfirmed upstream; both z and ray references reported.",
        "tasks": [],
    }
    path = output / "report.json"
    for sample in truth["samples"]:
        points = {"type": "points", "coordinates": [{
            "mm_ix": 0, "x_norm": sample["x_norm"], "y_norm": sample["y_norm"],
        }]}
        tag, grounding = processor.encode_document(points, images=[image])
        for kind, prompt in (
            ("points_3d", f"Estimate the depth at {tag}."),
            ("points_normal", f"Give the surface normal at {tag}."),
        ):
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": prompt},
            ], "grounding": grounding}]
            with torch.inference_mode():
                inputs = processor.apply_chat_template(
                    messages, images=[image], tokenize=True,
                ).to("cuda")
                generated = model.generate(
                    **inputs, max_new_tokens=128, do_sample=False,
                    return_dict_in_generate=True,
                )
                ids = generated.sequences[0, inputs["input_ids"].shape[1]:]
                answer = processor.decode(ids, generated.grounding[0], images=[image])
            torch.cuda.synchronize()
            entry = {
                "object": sample["object"], "kind": kind,
                "seconds": round(perf_counter() - start, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "answer": answer,
                "metrics": evaluate(answer, sample, kind, image.size),
            }
            report["tasks"].append(entry)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(entry, indent=2), flush=True)
            del inputs, generated, ids
    depths = {
        t["object"]: t["metrics"]["predicted_depth_m"]
        for t in report["tasks"] if t["kind"] == "points_3d" and t["metrics"]["valid"]
    }
    if {"red_cube", "blue_cube"} <= depths.keys():
        report["depth_order_correct"] = depths["red_cube"] < depths["blue_cube"]
        report["predicted_far_near_ratio"] = depths["blue_cube"] / depths["red_cube"]
        references = {s["object"]: s for s in truth["samples"]}
        report["reference_z_ratio"] = (
            references["blue_cube"]["depth_z_m"] / references["red_cube"]["depth_z_m"]
        )
    report["valid_tasks"] = sum(t["metrics"]["valid"] for t in report["tasks"])
    report["all_outputs_valid"] = report["valid_tasks"] == len(report["tasks"])
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))
    print(f"Report: {path}", flush=True)
    return 0 if report["all_outputs_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
