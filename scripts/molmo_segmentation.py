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
    parser.add_argument("--replay", action="store_true", help="Evaluate the saved raw response.")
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
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, local_files_only=True,
    )
    if args.replay:
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        if report.get("model") != MODEL or report.get("revision") != REVISION:
            raise ValueError("Saved response does not match the pinned checkpoint.")
        answer = report["answer"]
    else:
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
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
        # Preserve the raw response even if mask decoding later fails.
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    predicted = np.zeros_like(truth)
    mask_count = 0
    errors = []
    notes = []
    schemas = []
    for element in answer.get("multi_modal", []):
        if element.get("type") != "segmentation":
            continue
        masks = element.get("masks")
        image_ids = element.get("mm_ids")
        schemas.append({
            "keys": sorted(element),
            "masks_type": type(masks).__name__,
            "masks_length": len(masks) if isinstance(masks, (list, dict)) else None,
            "mm_ids": image_ids,
        })
        if isinstance(masks, dict) and {"size", "counts"} <= masks.keys():
            masks = [masks]
            notes.append("Normalized a single COCO RLE object to a list.")
        if not isinstance(masks, list) or not masks:
            errors.append("No nonempty mask list in segmentation element.")
            continue
        if image_ids is None or image_ids == []:
            # Exactly one image was passed; there is no image-selection ambiguity.
            image_ids = [0] * len(masks)
            notes.append("Missing image indices; assigned to the sole input image.")
        elif isinstance(image_ids, int):
            image_ids = [image_ids]
        if not isinstance(image_ids, list) or len(image_ids) != len(masks):
            errors.append("Explicit mask and image index counts differ.")
            continue
        for rle, image_id in zip(masks, image_ids, strict=True):
            try:
                mask = np.asarray(processor.rle_to_mask(rle), dtype=bool)
            except (ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
                errors.append(f"RLE decode failed: {exc}")
                continue
            if image_id != 0 or mask.shape != truth.shape:
                errors.append(f"Unexpected mask index or shape: {image_id}, {mask.shape}")
                continue
            predicted |= mask
            mask_count += 1
    intersection = int(np.count_nonzero(predicted & truth))
    union = int(np.count_nonzero(predicted | truth))
    if not mask_count and not errors:
        errors.append("No segmentation masks decoded.")
    iou = intersection / union if mask_count and not errors else None
    report.update(
        mask_count=mask_count, errors=errors, notes=notes, schemas=schemas, iou=iou,
        ground_truth_pixels=int(truth.sum()), predicted_pixels=int(predicted.sum()),
        passed=iou is not None and iou >= 0.8, replayed=args.replay,
    )
    Image.fromarray(truth.astype(np.uint8) * 255).save(output / "truth.png")
    Image.fromarray(predicted.astype(np.uint8) * 255).save(output / "prediction.png")
    report_path = output / ("report_replayed.json" if args.replay else "report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "answer"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
