"""Compare Molmo 3D outputs on the official example and a synthetic fixture."""

import argparse
import hashlib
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


def usable(kind, c):
    try:
        if kind == "points_3d":
            return math.isfinite(float(c["depth"])) and float(c["depth"]) > 0
        if kind == "points_normal":
            values = [float(c[k]) for k in ("nx", "ny", "nz")]
            return all(math.isfinite(v) for v in values) and sum(v * v for v in values) > 0
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--coffee", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned upstream code before enabling remote code.")
    truth = json.loads((args.fixture / "ground_truth.json").read_text(encoding="utf-8"))
    paths = {"control": args.coffee, "synthetic": args.fixture / "scene.png"}
    images = {}
    for key, path in paths.items():
        with Image.open(path) as source:
            images[key] = source.convert("RGB")
    base = Path("outputs/molmo_3d_control")
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    report = {
        "model": MODEL, "revision": REVISION,
        "image_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
        "tasks": [],
    }
    path = output / "report.json"

    def run(domain, name, prompt, kind=None, grounding=None):
        image = images[domain]
        message = {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}
        if grounding is not None:
            message["grounding"] = grounding
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            inputs = processor.apply_chat_template(
                [message], images=[image], tokenize=True,
            ).to("cuda")
            result = model.generate(
                **inputs, max_new_tokens=128, do_sample=False, return_dict_in_generate=True,
            )
            ids = result.sequences[0, inputs["input_ids"].shape[1]:]
            answer = processor.decode(ids, result.grounding[0], images=[image])
        torch.cuda.synchronize()
        coords = [
            c for element in answer.get("multi_modal", [])
            if element.get("type") == kind
            for c in element.get("coordinates", [])
        ]
        entry = {
            "domain": domain, "task": name, "prompt": prompt,
            "seconds": round(perf_counter() - start, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "returned_points": len(coords),
            "usable_points": sum(usable(kind, c) for c in coords),
            "answer": answer,
        }
        report["tasks"].append(entry)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(entry, indent=2), flush=True)

    for domain, coords in (
        ("control", [(0.50, 0.50), (0.15, 0.85), (0.85, 0.10)]),
        ("synthetic", [(s["x_norm"], s["y_norm"]) for s in truth["samples"]]),
    ):
        image = images[domain]
        tag, grounding = processor.encode_document(
            {"type": "points", "coordinates": [
                {"mm_ix": 0, "x_norm": x, "y_norm": y} for x, y in coords
            ]}, images=[image],
        )
        run(domain, "given_depth", f"What is the depth of {tag}?", "points_3d", grounding)
        run(
            domain, "given_normal",
            f"What is the surface normal at each of these points? {tag}",
            "points_normal", grounding,
        )
        if domain == "control":
            run(domain, "referred_depth",
                "Point to the spoon and tell me how far each is from the camera.", "points_3d")
            run(domain, "referred_normal",
                "Point to the table and give the surface normal at each.", "points_normal")
        else:
            run(domain, "caption", "Describe the objects in the image and their positions.")
            run(domain, "referred_depth",
                "Point to each cube and tell me how far each is from the camera.", "points_3d")
            run(domain, "referred_normal",
                "Point to the front face of each cube and give the surface normal at each.",
                "points_normal")
    summary = [
        {k: t[k] for k in ("domain", "task", "returned_points", "usable_points")}
        for t in report["tasks"]
    ]
    report["summary"] = summary
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Report: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
