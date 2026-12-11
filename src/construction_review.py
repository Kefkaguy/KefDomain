"""Review a rendered checkpoint without giving the reviewer construction tools."""

import json
import subprocess

from src.construction_actions import parse_action
from src.spatial_registry import ID, array, enum, record, validate

REVIEW = record({"action": enum("review"), "verdict": enum("pass", "revise", "uncertain"),
                 "reason": {"type": "string", "minLength": 1, "maxLength": 600},
                 "objects": array(ID, 0, 12)})


def render_review(tx, root, index):
    from PIL import Image

    tx.verify_checkpoint()
    directory = tx.output / f"review-{index:02d}"
    directory.mkdir()
    command = [str(tx.blender), "--background", "--factory-startup", "--disable-autoexec",
               str(tx.accepted["file"]), "--python-exit-code", "19", "--python",
               str(root / "scripts/render_construction_review.py"), "--", str(directory)]
    with (directory / "blender.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=root,
                       timeout=min(tx.time_left(), tx.worker_seconds), check=True)
    tx.verify_checkpoint()
    sheet = Image.new("RGB", (768, 768))
    for i, label in enumerate(("front", "rear", "side", "top")):
        with Image.open(directory / f"{label}.png") as view:
            sheet.paste(view.convert("RGB").resize((384, 384)), (384 * (i % 2), 384 * (i // 2)))
    path = directory / "views.png"
    sheet.save(path)
    return path


def review_prompt(goal, summaries, reference_count):
    return (
        "Review goal coverage and render quality as a separate final reviewer. "
        "The first image shows front, rear, side, and top in reading order. "
        f"The next {reference_count} images are optional reference evidence. "
        "Assess silhouette, placement, proportions, materials, style, and visible finish. "
        "Return exactly one JSON object with action 'review', verdict 'pass', 'revise', "
        "or 'uncertain', reason, and objects (native names of parts needing repair, or []). "
        "A recognizable object is not sufficient for pass. Reject obvious proportion defects, missing requested detail, exposed disconnected ends, primitive-looking masses inconsistent with the goal, and unconvincing assembly. A previous milestone pass does not establish visual quality. If views are insufficient return uncertain. Identify visible defects precisely. Compare colors against the measured assigned colors "
        "and distinguish a shadow or occlusion from an incorrect material assignment. "
        "Do not infer hidden geometry from these views.\n"
        f"User goal: {goal}\nMeasured scene: {json.dumps(summaries, ensure_ascii=True)}"
    )


def parse_review(raw, names):
    result = parse_action(raw)
    validate(result, REVIEW)
    if set(result["objects"]) - set(names):
        raise ValueError("Reviewer named an unknown object")
    if result["verdict"] == "pass" and result["objects"]:
        raise ValueError("A passing review cannot request repairs")
    return result
