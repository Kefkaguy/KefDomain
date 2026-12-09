"""Run a first visual review of a generated forest planet using the pinned Molmo model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "allenai/Molmo3-4B"
REVISION = "652d8f8166420a34bab1cde0a841290eb1c43f4d"



def spatial_pixel_samples(image, limit=5):
    """Select spread-out image pixels; foreground is only a border-contrast heuristic."""
    from statistics import median

    w, h = image.size
    small = image.copy()
    small.thumbnail((128, 128), Image.Resampling.BILINEAR)
    sw, sh = small.size
    pixels = list(small.getdata())
    if min(sw, sh) < 5:
        return [{"x": w // 2, "y": h // 2}], "image_center_unverified"
    border = [pixels[y * sw + x] for y in range(sh) for x in range(sw)
              if x in (0, sw - 1) or y in (0, sh - 1)]
    bg = tuple(median(p[c] for p in border) for c in range(3))
    distances = [max(abs(p[c] - bg[c]) for c in range(3)) for p in pixels]
    border_dist = sorted(max(abs(p[c] - bg[c]) for c in range(3)) for p in border)
    noise = border_dist[int(0.9 * (len(border_dist) - 1))]
    threshold = max(12, noise + 8)
    # Prefer interiors, not mixed foreground/background pixels along silhouettes.
    candidates = [(x, y) for y in range(2, sh - 2) for x in range(2, sw - 2)
                  if all(distances[(y + dy) * sw + x + dx] > threshold
                         for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)))]
    if noise <= 20 and len(candidates) >= limit:
        source = "border_contrast_candidates_unverified"
        cx = sum(x for x, _ in candidates) / len(candidates)
        cy = sum(y for _, y in candidates) / len(candidates)
        selected = [min(candidates, key=lambda p: (p[0] - cx)**2 + (p[1] - cy)**2)]
        while len(selected) < limit:
            point = max(candidates, key=lambda p: min(
                (p[0] - q[0])**2 + (p[1] - q[1])**2 for q in selected))
            if point in selected:
                break
            selected.append(point)
        result = [{"x": min(w - 1, int((x + 0.5) * w / sw)),
                   "y": min(h - 1, int((y + 0.5) * h / sh))} for x, y in selected]
    else:
        source = "grid_candidates_unverified"
        result = [{"x": min(w - 1, int(x * w)), "y": min(h - 1, int(y * h))}
                  for x, y in ((0.5, 0.5), (0.3, 0.3), (0.7, 0.3),
                               (0.3, 0.7), (0.7, 0.7))][:limit]
    return result, source


def spatial_numeric_samples(answer, kind, width, height):
    """Keep valid decoded coordinates. Do not infer missing depth or match by order."""
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    expected = "points_3d" if kind == "depth" else "points_normal"
    output = []
    for element in answer.get("multi_modal", []):
        if element.get("type") != expected:
            continue
        for p in element.get("coordinates", []):
            x, y = p.get("x"), p.get("y")
            if p.get("mm_ix") != 0 or not all(finite(v) for v in (x, y)):
                continue
            if not (0 <= x < width and 0 <= y < height):
                continue
            row = {"x": round(x, 3), "y": round(y, 3)}
            if kind == "depth":
                z = p.get("depth")
                if not finite(z) or z <= 0:
                    continue
                row["estimated_depth_m"] = round(z, 6)
            else:
                normal = [p.get(k) for k in ("nx", "ny", "nz")]
                if not all(finite(v) for v in normal):
                    continue
                if not 0.5 <= math.sqrt(sum(v*v for v in normal)) <= 1.5:
                    continue
                row["estimated_normal_camera"] = [round(v, 5) for v in normal]
            output.append(row)
    return output[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--run", type=Path)
    source_group.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, help="New observation JSON path for a reference.")
    parser.add_argument("--caption-prompt", default="Describe the planet, trees, terrain, colors and lighting.")
    parser.add_argument("--point-prompt", default="Point to five distinct visible trees on the planet.")
    parser.add_argument("--input-kind", choices=("reference", "viewport"))
    parser.add_argument("--spatial-evidence", action="store_true",
                        help="Collect sampled reference depth and normals.")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned model code before enabling remote code.")
    if args.input_kind and not args.reference:
        parser.error("--input-kind requires --reference.")
    if args.reference:
        if args.output is None:
            parser.error("Reference perception requires --output.")
        source = args.reference.resolve(strict=True)
        path = args.output.resolve()
        if path.exists() or path == source:
            parser.error("Reference observation output must be new.")
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        if args.output is not None:
            parser.error("--output is only for reference perception.")
        run = args.run.resolve(strict=True)
        baseline = json.loads((run / "report.json").read_text(encoding="utf-8"))
        if not baseline.get("passed") or not baseline.get("completed"):
            raise ValueError("A completed, validated generation run is required.")
        source = run / "hero.png"
        path = run / "visual_review.json"
    with Image.open(source) as img:
        image = img.convert("RGB")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable.")
    free, _ = torch.cuda.mem_get_info()
    if free < 11 * 2**30:
        raise RuntimeError("Insufficient free VRAM; stop llama-server before running Molmo.")
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    report = {
        "schema_version": 1, "source": "molmo_estimated_observations",
        "model": MODEL, "revision": REVISION, "image": source.name,
        "image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "resolution": list(image.size), "tasks": [], "points": [],
        "input_kind": args.input_kind or ("reference" if args.reference else "generated_render"),
    }
    tasks = [
        ("caption", args.caption_prompt, 256, None),
        ("point", args.point_prompt, 256, None),
    ]
    if args.spatial_evidence:
        samples, source_kind = spatial_pixel_samples(image)
        report["spatial_evidence"] = {
            "pixel_samples": samples, "sample_source": source_kind,
            "depth": [], "normal": [],
            "depth_status": "not_requested", "normal_status": "not_requested",
        }
        # Viewports have calibrated Blender raycasts; never estimate their depth with Molmo.
        if report["input_kind"] == "reference":
            tag, grounding = processor.encode_document({
                "type": "points", "coordinates": [
                    {"mm_ix": 0, **p} for p in samples
                ],
            }, images=[image])
            tasks.extend([
                ("depth", f"What is the depth of {tag}?", 256, grounding),
                ("normal", f"What is the surface normal at each of these points? {tag}",
                 256, grounding),
            ])
    for name, prompt, tokens, grounding in tasks:
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        if grounding is not None:
            messages[0]["grounding"] = grounding
        with torch.inference_mode():
            inputs = processor.apply_chat_template(
                messages, images=[image], tokenize=True,
            ).to("cuda")
            result = model.generate(
                **inputs, max_new_tokens=tokens, do_sample=False, return_dict_in_generate=True,
            )
            ids = result.sequences[0, inputs["input_ids"].shape[1]:]
            answer = processor.decode(ids, result.grounding[0], images=[image])
        torch.cuda.synchronize()
        report["tasks"].append({
            "name": name, "prompt": prompt, "answer": answer,
            "seconds": round(perf_counter() - start, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        })
        if name in ("depth", "normal"):
            evidence = report["spatial_evidence"]
            evidence[name] = spatial_numeric_samples(answer, name, image.width, image.height)
            evidence[name + "_status"] = "estimated" if evidence[name] else "no_valid_samples"
        if name == "point":
            for item in answer.get("multi_modal", []):
                if item.get("type") != "points":
                    continue
                for point in item.get("coordinates", []):
                    x, y = point.get("x"), point.get("y")
                    if point.get("mm_ix") != 0:
                        continue
                    if not all(
                        isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)
                    ):
                        continue
                    if 0 <= x < image.width and 0 <= y < image.height:
                        report["points"].append({"x": x, "y": y, "label": item.get("label")})
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        del inputs, result, ids
    report["completed"] = True
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Visual review: {path}", flush=True)


if __name__ == "__main__":
    main()
