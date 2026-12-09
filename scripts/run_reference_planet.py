"""Reference-driven planet workflow, reusing the existing validated generation tools."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from direct_forest_revision import answer, ask, read_run, write_json

from src.art_director import REFERENCE_ART_SCHEMA, validate_art_plan
from src.model_runtime import owned_server, require_free_port, server_command
from src.planet_spec import PlanetSpec
from src.visual_audit import AUDIT_SCHEMA, counterbalanced_result, parse_preference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature(spec):
    return json.dumps(asdict(spec), sort_keys=True)


def sheet(images, destination):
    """Fit without cropping; reference and candidates have equal display dimensions."""
    size = 320
    canvas = Image.new("RGB", (size * len(images), size + 24), (22, 28, 38))
    draw = ImageDraw.Draw(canvas)
    for i, (label, path) in enumerate(images):
        with Image.open(path) as source:
            tile = ImageOps.contain(source.convert("RGB"), (size, size))
        x = i * size
        draw.text((x + 8, 4), label, fill="white")
        canvas.paste(tile, (x + (size - tile.width) // 2, 24 + (size - tile.height) // 2))
    canvas.save(destination)
    return destination


def caption(review):
    task = next(t for t in review["tasks"] if t["name"] == "caption")
    return json.dumps(task["answer"], ensure_ascii=False)[:900]


def check_budget(metrics, budget):
    return metrics["triangles"] <= budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True)
    parser.add_argument("--iterations", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--triangle-budget", type=int, default=15000)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not args.trust_remote_code:
        parser.error("Review pinned Molmo code and explicitly pass --trust-remote-code.")
    if not 1 <= len(args.goal.strip()) <= 1000:
        parser.error("Goal must contain 1 to 1000 characters.")
    if not 1000 <= args.triangle_budget <= 100000:
        parser.error("Triangle budget must be 1000 to 100000.")
    source = args.reference.resolve(strict=True)
    if not source.is_file() or source.stat().st_size > 20_000_000:
        parser.error("Reference must be an image file of at most 20 MB.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable.")
    exe = shutil.which(args.server_exe)
    if exe is None:
        parser.error("llama-server not found.")
    require_free_port()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference = output / "reference.png"
    source_hash = digest(source)
    with Image.open(source) as image:
        if image.width * image.height > 20_000_000:
            parser.error("Reference exceeds 20 million pixels.")
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        normalized.thumbnail((768, 768))
        normalized.save(reference)
    reference_hash = digest(reference)
    command = server_command(exe, args.server_model)
    path = output / "reference_workflow_report.json"
    report = {
        "status": "starting", "goal": args.goal, "reference_source": str(source),
        "reference_source_sha256": source_hash, "reference_sha256": reference_hash,
        "server_command": command, "iteration_limit": args.iterations,
        "triangle_budget": args.triangle_budget, "stage_seconds": {}, "iterations": [],
        "reference_fidelity_verified": False, "collision_verified": False,
    }

    def save():
        write_json(path, report)

    def stage(name, command_line, timeout):
        report["status"] = name
        save()
        log_path = output / f"{name}.log"
        print(f"{name}: see {log_path}", flush=True)
        start = perf_counter()
        try:
            with log_path.open("wb") as log:
                subprocess.run(
                    command_line, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=timeout,
                )
        finally:
            report["stage_seconds"][name] = round(perf_counter() - start, 3)
            save()

    def python_stage(name, script, arguments, timeout=900):
        stage(name, [sys.executable, "-u", str(ROOT / "scripts" / script), *arguments], timeout)

    def blender_stage(name, script, arguments):
        stage(
            name, [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(ROOT / "scripts" / script), "--", *arguments], 300,
        )

    def build(work, spec, name):
        write_json(work / "spec.json", asdict(spec))
        candidate = work / "scene"
        blender_stage(
            name + "_build", "generate_forest_planet.py",
            ["--spec", str(work / "spec.json"), "--output-dir", str(candidate)],
        )
        metrics, actual = read_run(candidate)
        if actual != spec or metrics["tree_count"] != spec.tree_count:
            raise ValueError("Generated scene differs from approved specification.")
        # External reference linkage is provenance, not a claim of visual fidelity.
        memory_path = candidate / "scene_memory.json"
        memory = read_json(memory_path)
        memory["external_reference"] = {
            "sha256": reference_hash, "normalized_image": str(reference),
            "original_sha256": source_hash,
        }
        write_json(memory_path, memory)
        return candidate, metrics

    def perceive(candidate, name):
        python_stage(
            name + "_perception", "review_forest_planet.py",
            ["--run", str(candidate), "--trust-remote-code"],
        )
        review = read_json(candidate / "visual_review.json")
        if review.get("completed") is not True or review["image_sha256"] != digest(
            candidate / "hero.png"
        ):
            raise ValueError("Incomplete candidate perception.")
        blender_stage(name + "_grounding", "ground_planet_review.py", ["--run", str(candidate)])
        grounded = read_json(candidate / "grounded_review.json")
        if grounded["image_sha256"] != review["image_sha256"]:
            raise ValueError("Grounded candidate image mismatch.")
        return {
            "caption": caption(review), "tree_hits": grounded["tree_hits"],
            "unique_tree_ids": grounded["unique_tree_ids"],
            "returned_valid_points": grounded["returned_valid_image_points"],
        }

    def plan_from(image, current, evidence, *, initial=False):
        prompt = (
            "Use the reference appearance, user goal, and uncertain Molmo observations. "
            "Design a supported low-poly forest planet. Return all eight editable fields "
            "and a short rationale. tree_count 20..150; relief 0..0.12 of radius; "
            "distribution uniform/groves; tree_style classic/varied; palette green/autumn; "
            "lighting soft/cinematic; terrain_style rolling/alpine. "
            "ocean_coverage: target angular fraction 0 for dry, up to 0.70 for blue seas, "
            "with raised sandy/green procedural continents and inland vegetation. "
            "No literal geographic maps, custom shapes or unsupported tools. "
            "Do not invent hidden geometry. Preserve seed, radius, subdivisions and spacing. "
            f"Goal: {args.goal}. Current: {signature(current)}. "
            f"Observations: {json.dumps(evidence, ensure_ascii=False)}. "
            + ("Choose the initial specification." if initial else
               "Propose a meaningful correction toward the reference, changing at least one field.")
        )
        response = ask(image, prompt, REFERENCE_ART_SCHEMA, max_tokens=800)
        return response

    started = perf_counter()
    save()
    try:
        python_stage(
            "reference_perception", "review_forest_planet.py",
            ["--reference", str(reference), "--output", str(output / "reference_observations.json"),
             "--trust-remote-code"],
        )
        reference_review = read_json(output / "reference_observations.json")
        if reference_review.get("completed") is not True or (
            reference_review["image_sha256"] != reference_hash
        ):
            raise ValueError("Incomplete reference perception.")
        width, height = reference_review["resolution"]
        ref_evidence = {
            "caption": caption(reference_review),
            "approximate_tree_points_normalized_xy": [
                [round(p["x"] / width, 3), round(p["y"] / height, 3)]
                for p in reference_review["points"][:8]
            ],
            "note": "Sparse estimated visible points, not total forest density or 3D locations.",
        }
        report["reference_observations"] = ref_evidence
        initial = output / "initial"
        initial.mkdir()
        report["status"] = "initial_planning"
        save()
        with owned_server(command, initial / "server.log", ROOT):
            response = plan_from(reference, PlanetSpec(), ref_evidence, initial=True)
            write_json(initial / "model_response.json", response)
            current, reason = validate_art_plan(
                PlanetSpec(), answer(response), require_change=False, reference=True,
            )
        best, metrics = build(initial, current, "initial")
        if not check_budget(metrics, args.triangle_budget):
            raise ValueError("Initial scene exceeds triangle budget.")
        observation = perceive(best, "initial")
        report.update(initial=str(best), selected=str(best), initial_reason=reason,
                      initial_metrics=metrics, initial_observation=observation)
        seen = {signature(current)}
        feedback = "Initial candidate; compare against the reference."
        save()
        for i in range(1, args.iterations + 1):
            work = output / f"iteration-{i:02d}"
            work.mkdir()
            entry = {"iteration": i, "previous": str(best), "status": "planning"}
            report["iterations"].append(entry)
            save()
            planning_image = sheet(
                [("REFERENCE", reference), ("CURRENT", best / "hero.png")],
                work / "planning.png",
            )
            with owned_server(command, work / "planning_server.log", ROOT):
                response = plan_from(
                    planning_image, current,
                    {"reference": ref_evidence, "current": observation, "feedback": feedback},
                )
                write_json(work / "plan_response.json", response)
                try:
                    proposed, rationale = validate_art_plan(current, answer(response), reference=True)
                except ValueError as exc:
                    entry.update(status="rejected_plan", error=str(exc))
                    feedback = f"Previous proposal rejected: {exc}"
                    save()
                    continue
            if signature(proposed) in seen:
                entry.update(status="rejected_repeat")
                feedback = "Repeated a prior specification; try a different change."
                save()
                continue
            seen.add(signature(proposed))
            entry["rationale"] = rationale
            try:
                candidate, metrics = build(work, proposed, f"iteration_{i:02d}")
            except (ValueError, subprocess.CalledProcessError) as exc:
                entry.update(status="rejected_build", accepted=False, error=str(exc))
                feedback = "Candidate failed geometry/build validation. See recorded build log."
                save()
                continue
            entry.update(candidate=str(candidate), metrics=metrics)
            if not check_budget(metrics, args.triangle_budget):
                entry.update(status="rejected_budget", accepted=False)
                feedback = "Candidate exceeded triangle budget."
                save()
                continue
            candidate_observation = perceive(candidate, f"iteration_{i:02d}")
            entry["observation"] = candidate_observation
            trials = []
            entry["comparison_trials"] = trials
            with owned_server(command, work / "review_server.log", ROOT):
                for order, left, right in (
                    ("forward", best, candidate), ("reverse", candidate, best),
                ):
                    image = sheet(
                        [("REFERENCE", reference), ("LEFT", left / "hero.png"),
                         ("RIGHT", right / "hero.png")],
                        work / f"comparison-{order}.png",
                    )
                    response = ask(
                        image,
                        "Which candidate, LEFT or RIGHT, more closely matches the REFERENCE "
                        "and user goal? Compare silhouette, visible forest density, "
                        "terrain, palette and composition. Do not infer unseen geometry. "
                        "Neither candidate is identified as newer. Return left, right or tie "
                        f"with a concise reason. Goal: {args.goal}.",
                        AUDIT_SCHEMA, max_tokens=500,
                    )
                    write_json(work / f"review-{order}.json", response)
                    trials.append({"order": order, "image_sha256": digest(image),
                                   **parse_preference(answer(response))})
                    save()
            outcome = counterbalanced_result(*(t["preferred"] for t in trials))
            accepted = outcome["consensus"] == "candidate"
            if accepted:
                best, current, observation = candidate, proposed, candidate_observation
            entry.update(status="reviewed", accepted=accepted, outcome=outcome, selected=str(best))
            feedback = "Counterbalanced review: " + outcome["consensus"] + ". " + " ".join(
                t["reason"] for t in trials
            )
            report["selected"] = str(best)
            save()
        if digest(source) != source_hash or digest(reference) != reference_hash:
            raise ValueError("Reference changed during the workflow.")
        report.update(status="completed", selected=str(best), reference_unchanged=True,
                      selected_spec=asdict(current), selected_metrics=read_run(best)[0],
                      accepted_revisions=sum(e.get("accepted", False) for e in report["iterations"]))
    except BaseException as exc:
        report.update(status="failed", error=str(exc), total_seconds=round(perf_counter() - started, 3))
        save()
        print(f"Workflow report: {path}", flush=True)
        raise
    report["total_seconds"] = round(perf_counter() - started, 3)
    save()
    print(json.dumps(report, indent=2), flush=True)
    print(f"Selected scene: {best}", flush=True)
    print(f"Workflow report: {path}", flush=True)


if __name__ == "__main__":
    main()
