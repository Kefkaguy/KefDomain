"""Staged Molmo -> Blender -> local multimodal reasoning on a saved generic scene."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, write_json

from src.grounding_contract import (
    INTERPRETATION_SCHEMA,
    valid_points,
    validate_interpretation,
)
from src.spatial_inspection import VIEW_NAMES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perceive(args):
    # Load GPU libraries only in the perception process.
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from review_forest_planet import MODEL, REVISION

    if not args.trust_remote_code:
        raise ValueError("Review the pinned model code and explicitly allow it.")
    if not 1 <= len(args.target) <= 4 or len(set(args.target)) != len(args.target):
        raise ValueError("Provide one to four distinct targets.")
    if any(not 1 <= len(t.strip()) <= 120 for t in args.target):
        raise ValueError("Target length must be 1 to 120 characters.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        raise ValueError("Expected Blender executable.")
    inspection = args.inspection.resolve(strict=True)
    report = json.loads((inspection / "inspection_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "completed":
        raise ValueError("Expected a completed generic inspection.")
    source = Path(report["source"])
    hashes = report["source_hashes"]
    if any(digest(source / name) != value for name, value in hashes.items()):
        raise ValueError("Source artifacts changed.")
    measurements = Path(report["measurements"])
    facts = json.loads(measurements.read_text(encoding="utf-8"))
    if facts.get("completed") is not True:
        raise ValueError("Incomplete measurements.")
    view = facts["views"][args.view]
    image_path = measurements.parent / view["image"]
    image_hash = digest(image_path)
    if image_hash != view["sha256"]:
        raise ValueError("View hash mismatch.")
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    if list(image.size) != view["resolution"]:
        raise ValueError("Image size mismatch.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = output / "pipeline_report.json"
    record = {
        "status": "perceiving", "inspection": str(inspection),
        "source": str(source), "source_hashes": hashes,
    }
    write_json(status, record)
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 unavailable.")
        free, _ = torch.cuda.mem_get_info()
        if free < 11 * 2**30:
            raise RuntimeError("Insufficient free VRAM; stop llama-server before running Molmo.")
        print("Loading pinned Molmo model from the local cache.", flush=True)
        processor = AutoProcessor.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True, trust_remote_code=True,
            dtype=torch.bfloat16,
        ).cuda().eval()
        review = {
            "model": MODEL, "revision": REVISION, "source": str(source),
            "source_hashes": hashes, "measurements": str(measurements),
            "measurements_sha256": digest(measurements), "view": args.view,
            "image_sha256": image_hash, "resolution": list(image.size), "tasks": [],
        }
        for target in args.target:
            print(f"Molmo locating: {target}", flush=True)
            prompt = f"Point to the visible {target}. Return a point on the object itself."
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": prompt},
            ]}]
            start = perf_counter()
            with torch.inference_mode():
                inputs = processor.apply_chat_template(
                    messages, images=[image], tokenize=True,
                ).to("cuda")
                result = model.generate(
                    **inputs, max_new_tokens=128, do_sample=False, return_dict_in_generate=True,
                )
                ids = result.sequences[0, inputs["input_ids"].shape[1]:]
                decoded = processor.decode(ids, result.grounding[0], images=[image])
            torch.cuda.synchronize()
            review["tasks"].append({
                "target": target, "answer": decoded,
                "points": valid_points(decoded, *image.size, limit=3),
                "seconds": round(perf_counter() - start, 3),
            })
            write_json(output / "molmo_review.json", review)
            del inputs, result, ids
        del model, processor
        torch.cuda.empty_cache()
        record["status"] = "grounding"
        write_json(status, record)
        print("Blender is grounding Molmo-selected pixels.", flush=True)
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(ROOT / "scripts" / "ground_generic_points.py"),
                 "--", "--run", str(output)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120,
            )
        grounded = json.loads((output / "grounded_review.json").read_text(encoding="utf-8"))
        if grounded.get("completed") is not True:
            raise ValueError("Grounding did not complete.")
        record.update(status="ready_for_reasoning", grounding_summary=grounded["summary"])
        write_json(status, record)
        print(json.dumps(grounded, indent=2), flush=True)
    except Exception as exc:
        record.update(status="perception_failed", error=str(exc))
        write_json(status, record)
        raise
    print(f"Pipeline: {output}", flush=True)


def reason(args):
    output = args.run.resolve(strict=True)
    status = output / "pipeline_report.json"
    record = json.loads(status.read_text(encoding="utf-8"))
    if record.get("status") not in ("ready_for_reasoning", "reasoning_failed", "completed"):
        raise ValueError("Complete the perception stage first.")
    try:
        review_path = output / "molmo_review.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        grounded = json.loads((output / "grounded_review.json").read_text(encoding="utf-8"))
        if grounded.get("completed") is not True:
            raise ValueError("Incomplete grounding.")
        if digest(review_path) != grounded["molmo_review_sha256"]:
            raise ValueError("Molmo review changed after grounding.")
        source = Path(review["source"])
        if any(digest(source / name) != h for name, h in review["source_hashes"].items()):
            raise ValueError("Source changed.")
        measured = Path(review["measurements"])
        if digest(measured) != review["measurements_sha256"]:
            raise ValueError("Measurements changed.")
        facts = json.loads(measured.read_text(encoding="utf-8"))
        image = measured.parent / facts["views"][review["view"]]["image"]
        if digest(image) != grounded["image_sha256"]:
            raise ValueError("Image changed after grounding.")
        evidence = [
            {
                "target": task["target"],
                "hits": [
                    {
                        "id": p["object_id"],
                        "xyz": [round(v, 4) for v in p["world_position"]],
                    } for p in task["points"] if p["object_id"] is not None
                ],
            } for task in grounded["tasks"]
        ]
        record["status"] = "reasoning"
        write_json(status, record)
        print("Qwen is interpreting the image and Molmo/Blender grounding.", flush=True)
        response = ask(
            image,
            "Use the attached image and the supplied target-specific first visible ray hits. "
            "Molmo chose the pixels; Blender measured the hit points and object IDs. "
            "A hit is not proof the semantic target is correct. For every target return "
            "one finding with the exact target text, a matching hit object_id or "
            "'unresolved' if uncertain or missing, and an observation. "
            "Do not invent IDs, infer hidden surfaces, or assert structural safety. "
            "Return findings and summary. Grounded evidence: "
            + json.dumps(evidence, separators=(",", ":")),
            INTERPRETATION_SCHEMA,
            system="You are a spatial reasoning agent. Distinguish estimates from measurements.",
            max_tokens=1000,
        )
        write_json(output / "qwen_response.json", response)
        interpretation = validate_interpretation(answer(response), grounded["tasks"])
        record.update(
            status="completed", interpretation=interpretation,
            semantic_accuracy_verified=False, source_unchanged=True,
        )
        record.pop("error", None)
        write_json(status, record)
        print(json.dumps(record, indent=2), flush=True)
    except Exception as exc:
        record.update(status="reasoning_failed", error=str(exc))
        write_json(status, record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("perceive")
    p.add_argument("--inspection", type=Path, required=True)
    p.add_argument("--view", choices=VIEW_NAMES, required=True)
    p.add_argument("--target", action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blender", type=Path, required=True)
    p.add_argument("--trust-remote-code", action="store_true")
    p.set_defaults(func=perceive)
    p = commands.add_parser("reason")
    p.add_argument("--run", type=Path, required=True)
    p.set_defaults(func=reason)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
