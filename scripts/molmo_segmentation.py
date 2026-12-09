"""Evaluate a single synthetic segmentation fixture using the cached BF16 model."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "allenai/Molmo3-4B"
REVISION = "652d8f8166420a34bab1cde0a841290eb1c43f4d"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review the pinned upstream code before enabling remote code.")
    output = Path("outputs/molmo_segmentation")
    output.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((48, 160, 208, 320), fill="red")
    draw.ellipse((304, 160, 464, 320), fill="blue")
    image.save(output / "fixture.png")
    truth = np.all(np.asarray(image) == [0, 0, 255], axis=-1)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "Segment the blue circle."},
    ]}]
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            messages, images=[image], tokenize=True,
        ).to("cuda")
        out = model.generate(
            **inputs, max_new_tokens=128, do_sample=False, return_dict_in_generate=True,
        )
        ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        answer = processor.decode(ids, out.grounding[0], images=[image])
    torch.cuda.synchronize()
    report = {
        "model": MODEL,
        "revision": REVISION,
        "precision": "bfloat16",
        "load_seconds": round(load_seconds, 3),
        "seconds": round(perf_counter() - start, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "answer": answer,
    }
    predicted = np.zeros_like(truth)
    mask_count = 0
    errors = []
    for element in answer.get("multi_modal", []):
        if element.get("type") != "segmentation":
            continue
        masks = element.get("masks") or []
        image_ids = element.get("mm_ids") or []
        if len(image_ids) != len(masks):
            errors.append("Mask and image index counts differ.")
            continue
        for rle, image_id in zip(masks, image_ids, strict=True):
            mask = np.asarray(processor.rle_to_mask(rle), dtype=bool)
            if image_id != 0 or mask.shape != truth.shape:
                errors.append(f"Unexpected mask index or shape: {image_id}, {mask.shape}")
                continue
            predicted |= mask
            mask_count += 1
    intersection = int(np.count_nonzero(predicted & truth))
    union = int(np.count_nonzero(predicted | truth))
    iou = intersection / union
    report.update(mask_count=mask_count, errors=errors, iou=iou,
                  ground_truth_pixels=int(truth.sum()), predicted_pixels=int(predicted.sum()),
                  passed=mask_count > 0 and not errors and iou >= 0.8)
    Image.fromarray(truth.astype(np.uint8) * 255).save(output / "truth.png")
    Image.fromarray(predicted.astype(np.uint8) * 255).save(output / "prediction.png")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "answer"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
