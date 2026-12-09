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
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--run", type=Path)
    source_group.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, help="New observation JSON path for a reference.")
    parser.add_argument("--caption-prompt", default="Describe the planet, trees, terrain, colors and lighting.")
    parser.add_argument("--point-prompt", default="Point to five distinct visible trees on the planet.")
    parser.add_argument("--input-kind", choices=("reference", "viewport"))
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
    for name, prompt, tokens in (
        ("caption", args.caption_prompt, 256),
        ("point", args.point_prompt, 256),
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
    report["completed"] = True
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Visual review: {path}", flush=True)


if __name__ == "__main__":
    main()
