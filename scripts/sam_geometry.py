"""SAM2 point or box segmentation and SAM3 concepts on the aligned MoGe image."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {"sam2": "facebook/sam2.1-hiera-large", "sam3": "facebook/sam3"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe_sam(python, image, maps, inventory, output, timeout, *, backend="sam2", points=None,
                boxes=None, crop=None):
    output = Path(output).resolve()
    output.mkdir()
    inventory_path = output / "inventory.json"
    prompts = {"concepts": inventory, "instance_points": points or {}}
    if boxes:
        prompts["instance_boxes"] = boxes
    inventory_path.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    command = [str(Path(python).resolve(strict=True)), "-u", str(Path(__file__).resolve()),
               "--image", str(image), "--maps", str(maps), "--inventory", str(inventory_path),
               "--output", str(output), "--backend", backend,
               "--checkpoint", os.getenv("KEFDOMAIN_SAM_CHECKPOINT") or MODELS[backend]]
    if crop is not None:
        command.extend(["--crop", *map(str, crop)])
    with (output / "sam.log").open("wb") as log:
        subprocess.run(command, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
    graph = json.loads((output / "scene_graph.json").read_text(encoding="utf-8"))
    if (graph.get("completed") is not True or graph.get("provider") != backend
            or graph["image_sha256"] != sha(image)
            or graph["moge_maps_sha256"] != sha(maps)
            or graph["object_masks_sha256"] != sha(output / "object_masks.npz")):
        raise RuntimeError("SAM output provenance mismatch")
    return graph


def expand_mask(mask, image_size, crop):
    """Put a detection from a crop back into the original MoGe pixel frame."""
    import numpy as np

    width, height = image_size
    left, top, right, bottom = crop
    if mask.shape != (bottom - top, right - left):
        raise ValueError(f"Unexpected SAM mask shape {mask.shape}")
    if crop == (0, 0, width, height):
        return mask
    full = np.zeros((height, width), dtype=bool)
    full[top:bottom, left:right] = mask
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "maps", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=tuple(MODELS), default="sam2")
    parser.add_argument("--checkpoint")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="SAM3 crop in the aligned MoGe image; output masks retain full image size.")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be in (0, 1]")
    if args.crop and args.backend != "sam3":
        parser.error("Crop inference is available for SAM3")
    import numpy as np
    import torch
    from PIL import Image

    from src.object_geometry import MAX_INSTANCES, fuse_instances, validate_inventory

    start = perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in SAM environment")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    concepts = validate_inventory({"concepts": inventory["concepts"]})
    checkpoint = args.checkpoint or MODELS[args.backend]
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    with np.load(args.maps, allow_pickle=False) as data:
        maps = {key: data[key] for key in data.files}
    if not np.array_equal(np.asarray(image), maps["rgb"]):
        raise ValueError("SAM image must exactly match MoGe RGB pixels")
    crop = tuple(args.crop) if args.crop else (0, 0, image.width, image.height)
    left, top, right, bottom = crop
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Crop must be a nonempty rectangle inside the aligned image")
    torch.cuda.reset_peak_memory_stats()
    if args.backend == "sam3":
        from transformers import Sam3Model, Sam3Processor

        processor = Sam3Processor.from_pretrained(checkpoint)
        model = Sam3Model.from_pretrained(checkpoint).to("cuda").eval()
        model_image = image.crop(crop) if args.crop else image
        detections = []
        concept_results = []
        for concept in concepts:
            inputs = processor(images=model_image, text=concept["label"], return_tensors="pt").to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                        enabled=torch.cuda.is_bf16_supported()):
                outputs = model(**inputs)
            result = processor.post_process_instance_segmentation(
                outputs, threshold=args.threshold, mask_threshold=.5,
                target_sizes=inputs["original_sizes"].tolist())[0]
            masks = result["masks"].detach().cpu().numpy()
            scores = result["scores"].detach().float().cpu().numpy()
            concept_results.append({"label": concept["label"], "detections": len(scores)})
            print(f"{concept['label']}: {len(scores)} masks", flush=True)
            for i in np.argsort(-scores)[:MAX_INSTANCES]:
                mask = expand_mask(np.asarray(masks[i], dtype=bool), image.size, crop)
                detections.append({**concept, "score": float(scores[i]), "mask": mask})
            del inputs, outputs, result, masks, scores
    else:
        from transformers import Sam2Model, Sam2Processor

        processor = Sam2Processor.from_pretrained(checkpoint)
        model = Sam2Model.from_pretrained(checkpoint, use_safetensors=True).to("cuda").eval()
        detections, concept_results = [], []
        point_map = inventory.get("instance_points", {})
        box_map = inventory.get("instance_boxes", {})
        for concept in concepts:
            label = concept["label"]
            points = point_map.get(label, [])
            boxes = box_map.get(label, [])
            if (not isinstance(boxes, list) or len(boxes) > MAX_INSTANCES
                    or any(not isinstance(b, list) or len(b) != 4
                           or any(type(n) is not int for n in b)
                           or not (0 <= b[0] < b[2] <= image.width and 0 <= b[1] < b[3] <= image.height)
                           for b in boxes)):
                raise ValueError(f"Invalid grounded box list for {label}")
            if not isinstance(points, list) or len(points) > MAX_INSTANCES:
                raise ValueError(f"Invalid grounded point list for {label}")
            if any(not isinstance(p, list) or len(p) != 2
                   or any(type(n) is not int for n in p)
                   or not (0 <= p[0] < image.width and 0 <= p[1] < image.height)
                   for p in points):
                raise ValueError(f"Invalid point coordinate for {label}")
            if points and boxes:
                raise ValueError(f"Use one SAM2 prompt type for {label}")
            count = 0
            # Each positive point is a separate object prompt, never one combined mask.
            # Small batches bound full-resolution mask memory.
            prompts = boxes or points
            for start_idx in range(0, len(prompts), 8):
                batch = prompts[start_idx:start_idx + 8]
                kwargs = ({"input_boxes": [batch]} if boxes else
                          {"input_points": [[[p] for p in batch]], "input_labels": [[[1] for _ in batch]]})
                inputs = processor(images=image, return_tensors="pt", **kwargs)
                sizes = inputs["original_sizes"].cpu()
                inputs = inputs.to("cuda")
                with torch.inference_mode():
                    outputs = model(**inputs, multimask_output=True)
                masks = processor.post_process_masks(outputs.pred_masks.detach().cpu(), sizes)[0]
                scores = outputs.iou_scores[0].detach().float().cpu().numpy()
                for i, prompt in enumerate(batch):
                    for j in np.argsort(-scores[i]):
                        score = float(scores[i, j])
                        mask = np.asarray(masks[i, j], dtype=bool)
                        if (mask.shape == (image.height, image.width)
                                and np.isfinite(score) and score >= args.threshold
                                and prompt_matches(mask, prompt)):
                            detections.append({**concept, "score": min(1., score), "mask": mask})
                            count += 1
                            break
                del inputs, outputs, masks, scores
            kind = "boxes" if boxes else "points"
            concept_results.append({"label": label, f"prompt_{kind}": len(prompts), "detections": count})
            print(f"{label}: {count}/{len(prompts)} accepted masks from {kind}", flush=True)
        if not detections:
            raise RuntimeError("SAM2 produced no eligible guided masks")
    graph, masks = fuse_instances(maps, detections)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "object_masks.npz", masks=masks,
                        ids=np.asarray([row["id"] for row in graph["instances"]], dtype="U16"))
    overlay = np.asarray(image).copy()
    for index, mask in enumerate(masks):
        color = np.asarray([(67 + index * 71) % 256, (173 + index * 43) % 256,
                            (229 + index * 97) % 256])
        overlay[mask] = (.55 * overlay[mask] + .45 * color).astype(np.uint8)
    Image.fromarray(overlay).save(args.output / "instances.png")
    torch.cuda.synchronize()
    graph.update(completed=True, provider=args.backend, checkpoint=checkpoint,
                 image_sha256=sha(args.image), moge_maps_sha256=sha(args.maps),
                 object_masks_sha256=sha(args.output / "object_masks.npz"),
                 raw_detection_count=len(detections), concepts=concept_results,
                 peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                 runtime_seconds=perf_counter() - start)
    if args.crop:
        graph["crop_xyxy_exclusive"] = list(crop)
    (args.output / "scene_graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False),
                                                 encoding="utf-8")
    print(f"SAM/MoGe fusion: {len(graph['instances'])} instances", flush=True)


def prompt_matches(mask, prompt):
    if len(prompt) == 2:
        x, y = prompt
        return mask[y, x]
    x0, y0, x1, y1 = prompt
    inside = mask[y0:y1, x0:x1].sum()
    return inside >= 8 and inside >= .65 * mask.sum()


if __name__ == "__main__":
    main()
