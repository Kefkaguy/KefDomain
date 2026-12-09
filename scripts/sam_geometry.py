"""SAM 3 concept segmentation on the exact MoGe image, in its own GPU process."""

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

MODEL = "facebook/sam3"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe_sam(python, image, maps, inventory, output, timeout):
    output = Path(output).resolve()
    output.mkdir()
    inventory_path = output / "inventory.json"
    inventory_path.write_text(json.dumps({"concepts": inventory}, indent=2), encoding="utf-8")
    command = [str(Path(python).resolve(strict=True)), "-u", str(Path(__file__).resolve()),
               "--image", str(image), "--maps", str(maps), "--inventory", str(inventory_path),
               "--output", str(output), "--checkpoint", os.getenv("KEFDOMAIN_SAM_CHECKPOINT", MODEL)]
    with (output / "sam.log").open("wb") as log:
        subprocess.run(command, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
    graph = json.loads((output / "scene_graph.json").read_text(encoding="utf-8"))
    if (graph.get("completed") is not True or graph["image_sha256"] != sha(image)
            or graph["moge_maps_sha256"] != sha(maps)
            or graph["object_masks_sha256"] != sha(output / "object_masks.npz")):
        raise RuntimeError("SAM output provenance mismatch")
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "maps", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be in (0, 1]")
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    from src.object_geometry import MAX_INSTANCES, fuse_instances, validate_inventory

    start = perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in SAM environment")
    concepts = validate_inventory(json.loads(args.inventory.read_text(encoding="utf-8")))
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    with np.load(args.maps, allow_pickle=False) as data:
        maps = {key: data[key] for key in data.files}
    if not np.array_equal(np.asarray(image), maps["rgb"]):
        raise ValueError("SAM image must exactly match MoGe RGB pixels")
    torch.cuda.reset_peak_memory_stats()
    processor = Sam3Processor.from_pretrained(args.checkpoint)
    model = Sam3Model.from_pretrained(args.checkpoint).to("cuda").eval()
    detections = []
    concept_results = []
    for concept in concepts:
        inputs = processor(images=image, text=concept["label"], return_tensors="pt").to("cuda")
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
            mask = np.asarray(masks[i], dtype=bool)
            if mask.shape != (image.height, image.width):
                raise ValueError(f"Unexpected SAM mask shape {mask.shape}")
            detections.append({**concept, "score": float(scores[i]), "mask": mask})
        del inputs, outputs, result, masks, scores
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
    graph.update(completed=True, provider="sam3", checkpoint=args.checkpoint,
                 image_sha256=sha(args.image), moge_maps_sha256=sha(args.maps),
                 object_masks_sha256=sha(args.output / "object_masks.npz"),
                 raw_detection_count=len(detections), concepts=concept_results,
                 peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                 runtime_seconds=perf_counter() - start)
    (args.output / "scene_graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False),
                                                 encoding="utf-8")
    print(f"SAM/MoGe fusion: {len(graph['instances'])} instances", flush=True)


if __name__ == "__main__":
    main()
