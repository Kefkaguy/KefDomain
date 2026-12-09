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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned model code before enabling remote code.")
    run = args.run.resolve()
    baseline = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if not baseline.get("passed") or not baseline.get("completed"):
        raise ValueError("A completed, validated generation run is required.")
    source = run / "hero.png"
    with Image.open(source) as img:
        image = img.convert("RGB")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable.")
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
    }
    path = run / "visual_review.json"
    for name, prompt, tokens in (
        ("caption", "Describe the planet, trees, terrain, colors and lighting.", 256),
        ("point", "Point to five distinct visible trees on the planet.", 256),
    ):
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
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
    print(json.dumps(report, indent=2), flush=True)
    print(f"Visual review: {path}", flush=True)


if __name__ == "__main__":
    main()
