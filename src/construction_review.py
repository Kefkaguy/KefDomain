"""Review a rendered checkpoint without giving the reviewer construction tools."""

import json
import subprocess

from src.construction_actions import parse_action
from src.spatial_registry import ID, array, enum, integer, record, validate

REVIEW = record({"action": enum("review"), "verdict": enum("pass", "revise", "uncertain"),
                 "reason": {"type": "string", "minLength": 1, "maxLength": 600},
                 "objects": array(ID, 0, 12)}, {
    "quality": record({key: integer(0, 10) for key in (
        "silhouette", "structure", "proportions", "materials", "goal_fidelity")}),
})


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
        "Check the count and location of repeated parts against the goal and the measured scene. "
        "A plural object name alone does not establish multiple parts. Check for solid disks "
        "substituted for open frames or railings. Identify visible defects precisely. "
        "Compare colors against the measured assigned colors and distinguish a shadow "
        "or occlusion from an incorrect material assignment. "
        "Include quality scores (integers 0..10) for silhouette, structure, proportions, materials, "
        "and goal_fidelity. A pass requires every score at least 7. Recognizability alone is not success. "
        "Look for disconnected or protruding parts, mechanically repeated volumes, unintentional "
        "symmetry, abrupt thickness changes, and missing detail relative to the requested style. "
        "Request specific repairs on named objects. If views cannot establish quality, use uncertain. "
        "Do not infer hidden geometry from these views.\n"
        f"User goal: {goal}\nMeasured scene: {json.dumps(summaries, ensure_ascii=True)}"
    )


def parse_review(raw, names, *, require_quality=False):
    result = parse_action(raw)
    validate(result, REVIEW)
    if set(result["objects"]) - set(names):
        raise ValueError("Reviewer named an unknown object")
    if result["verdict"] == "pass" and result["objects"]:
        raise ValueError("A passing review cannot request repairs")
    if result["verdict"] == "pass" and require_quality and (
        not result.get("quality") or min(result["quality"].values()) < 7
    ):
        raise ValueError("Passing visual review requires explicit quality scores of at least 7 in every category")
    return result
