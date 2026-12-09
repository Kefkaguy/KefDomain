"""Run a bounded BF16 Molmo3 captioning and pointing smoke test."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import model_info
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "allenai/Molmo3-4B"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=None, help="Reviewed model commit SHA")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review the upstream model code before enabling --trust-remote-code.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required for this experiment.")

    revision = model_info(MODEL_ID, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Could not resolve an immutable checkpoint revision.")
    print(f"Model revision: {revision}", flush=True)

    output = Path("outputs/molmo_smoke")
    output.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((48, 160, 208, 320), fill="red")
    draw.ellipse((304, 160, 464, 320), fill="blue")
    image.save(output / "fixture.png")

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, revision=revision, trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, revision=revision, trust_remote_code=True, dtype=torch.bfloat16,
    ).cuda().eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    load_peak = torch.cuda.max_memory_allocated() / 2**30

    report = {
        "model": MODEL_ID,
        "revision": revision,
        "torch": torch.__version__,
        "precision": "bfloat16",
        "load_seconds_including_download": round(load_seconds, 3),
        "load_peak_allocated_gib": round(load_peak, 3),
        "tasks": [],
    }

    prompts = [
        ("caption", "Describe the shapes and their positions in this image."),
        ("point", "Point to the blue circle."),
    ]
    point_pass = False
    for task, prompt in prompts:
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
                **inputs, max_new_tokens=96, do_sample=False, return_dict_in_generate=True,
            )
            ids = result.sequences[0, inputs["input_ids"].shape[1]:]
            answer = processor.decode(ids, result.grounding[0], images=[image])
        torch.cuda.synchronize()
        entry = {
            "task": task,
            "prompt": prompt,
            "answer": answer,
            "seconds": round(perf_counter() - start, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        }
        if task == "point":
            points = [
                point
                for element in answer.get("multi_modal", [])
                if element.get("type") == "points"
                for point in element.get("coordinates", [])
            ]
            point_pass = bool(points) and all(
                p.get("mm_ix") == 0
                and ((p["x"] - 384) / 80) ** 2 + ((p["y"] - 240) / 80) ** 2 <= 1
                for p in points
            )
            entry["point_inside_target"] = point_pass
        report["tasks"].append(entry)
        print(json.dumps(entry, indent=2), flush=True)
        del result, inputs, ids

    report["pointing_smoke_passed"] = point_pass
    report["caption_requires_manual_review"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if point_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
