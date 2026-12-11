"""Build an editable Blender reconstruction from a saved MoGe and SAM run."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.direct_forest_revision import answer, ask
from scripts.moge_geometry import observe_moge
from scripts.plan_reference_scene import plan_scene
from scripts.sam_geometry import observe_sam
from src.model_runtime import owned_server, server_command
from src.molmo_inventory import observe_molmo_inventory
from src.reference_assembly import build_spec, candidates
from src.reference_reconstruction import interior, load_evidence, reconstruct
from src.reference_scene import scene_spec
from src.reference_solids import (
    contact_groups,
    face_peaks,
    fit_frame,
    inspection_image,
    refine_bounds,
    solids_spec,
    validate_plan,
)
from src.reference_surface import load_surface_evidence, visible_surface
from src.spatial_transaction import Transactions, digest, write_json


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else None


def boundary_f1(a, b):
    def near(edge):
        padded = np.pad(edge, 2)
        h, w = edge.shape
        return np.logical_or.reduce([padded[y:y + h, x:x + w] for y in range(5) for x in range(5)])

    a, b = a & ~interior(a), b & ~interior(b)
    if not a.any() or not b.any():
        return 0.
    precision = (a & near(b)).sum() / a.sum()
    recall = (b & near(a)).sum() / b.sum()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.


def normalize_framing(labels):
    """Move the foreground bbox to a common center and scale it uniformly."""
    out = np.zeros((256, 256), dtype=np.uint8)
    y, x = np.where(labels > 0)
    if len(x):
        crop = Image.fromarray(labels[y.min():y.max() + 1, x.min():x.max() + 1])
        width, height = crop.size
        ratio = 240 / max(width, height)
        width, height = max(1, round(width * ratio)), max(1, round(height * ratio))
        x0, y0 = (256 - width) // 2, (256 - height) // 2
        out[y0:y0 + height, x0:x0 + width] = np.asarray(
            crop.resize((width, height), Image.Resampling.NEAREST))
    return out


def compare(evidence, spec, directory, *, fixed_camera):
    with np.load(directory / "visibility.npz", allow_pickle=False) as data:
        labels, depth = data["labels"], data["depth"]
    ids = spec["requested_ids"]
    if spec.get("semantic_assembly"):
        return compare_assembly(evidence, spec, labels)
    if "orthogonal_parts" in spec or "whole_scene_volumes" in spec:
        # The MoGe evidence supplies a foreground mask, not labeled parts.
        ids = ["visible_surface"]
        labels = (labels > 0).astype(np.uint8)
    # More specific foreground evidence takes precedence over the base silhouette.
    target = np.zeros(evidence.valid.shape, dtype=np.uint8)
    for index, key in enumerate(ids, 1):
        if key in evidence.masks:
            target[evidence.masks[key]] = index
    if spec.get("whole_scene_volumes"):
        target = evidence.valid.astype(np.uint8)

    def overlaps(reference, candidate):
        return {"foreground_iou": iou(reference > 0, candidate > 0),
                "instances": {key: {"iou": iou(reference == i, candidate == i),
                                    "boundary_f1_2px": boundary_f1(reference == i, candidate == i)}
                              for i, key in enumerate(ids, 1)}}

    result = {"framing_normalized": overlaps(normalize_framing(target), normalize_framing(labels))}
    if fixed_camera:
        common = evidence.valid & (target > 0) & (target == labels) & (depth > 0)
        expected = evidence.points[..., 2][common]
        fit = spec["fit"]
        scale, units = ((fit["scale_cv"], "scene_scale") if "scale_cv" in fit else (fit["radius_cv"], "radius"))
        error = np.abs(depth[common] - expected / scale)
        result["fixed_camera"] = {**overlaps(target, labels), "matching_depth_pixels": int(common.sum()),
                                  f"depth_median_error_over_{units}": float(np.median(error)) if len(error) else None,
                                  f"depth_p90_error_over_{units}": float(np.percentile(error, 90)) if len(error) else None}
    return result


def compare_assembly(evidence, spec, labels):
    per_part = {}
    positions = {key: index for index, key in enumerate(spec["requested_ids"], 1)}
    for row in spec["objects"]:
        references = [evidence.masks[key] for key in row["evidence_masks"] if key in evidence.masks]
        if not references:
            continue
        target = np.logical_or.reduce(references) & evidence.valid
        candidate = labels == positions[row["id"]]
        per_part[row["id"]] = {"visible_mask_iou": iou(target, candidate),
                               "reference_pixels": int(target.sum()), "rendered_pixels": int(candidate.sum())}
    return {"reference_view_foreground_iou": iou(evidence.valid, labels > 0),
            "observed_part_masks": per_part,
            "scope": "Reference-view overlap only. Inspect assembly interfaces separately."}


def infer_roles(run, output, executable, reasoning_model):
    graph = json.loads((run / "sam/scene_graph.json").read_text(encoding="utf-8"))
    rows = [{field: row[field] for field in ("id", "label", "aliases", "shape_hint",
                                             "bbox_xyxy_exclusive", "median_rgb")}
            for row in graph["instances"]]
    ids = [row["id"] for row in rows]
    choices = {"type": "string", "enum": ids}
    schema = {"type": "object", "additionalProperties": False,
              "required": ["base", "regions", "attachments"],
              "properties": {"base": {"type": "string", "enum": [*ids, "unsupported"]},
                             "regions": {"type": "array", "items": choices},
                             "attachments": {"type": "array", "items": choices}}}
    prompt = ("Select masks for a reconstruction from this image and evidence inventory. "
              "Coordinates are pixel bounding boxes [left, top, right, bottom]. "
              "Choose a base mask that provides extensive samples of a spherical support, "
              "such as its exposed outer surface. If no spherical support is visible choose unsupported. "
              "Assign distinct regions that lie on the support to regions. Assign individual "
              "protruding objects attached to the support to attachments. Look at each bbox in "
              "the image. A colored or slightly raised feature that follows the curvature of "
              "the support belongs in regions, even if it is thick enough to cast a shadow. "
              "Labels may be wrong. Omit a mask covering a group when separate "
              "instance masks are available and omit unsupported objects. No ID may be used twice. "
              "Return only the requested role fields, using existing mask IDs. Inventory: "
              + json.dumps(rows, separators=(",", ":")))
    command = server_command(executable, reasoning_model)
    command[command.index("-c") + 1] = "8192"
    with owned_server(command, output / "reasoning.log", ROOT, timeout=240):
        response = ask(run / "moge/input.png", prompt, schema, max_tokens=600, timeout=120,
                       system="Assign evidence IDs to roles for geometric reconstruction.", seed=0)
    write_json(output / "role_response.json", response)
    roles = json.loads(answer(response))
    if (not isinstance(roles, dict) or set(roles) != set(schema["required"])
            or not isinstance(roles["base"], str)
            or any(not isinstance(roles[key], list) for key in set(schema["required"]) - {"base"})):
        raise ValueError("The reasoning model returned an invalid role plan")
    selected = [roles["base"], *roles["regions"], *roles["attachments"]]
    if any(not isinstance(key, str) or key not in ids for key in selected) or len(set(selected)) != len(selected):
        raise ValueError("The reasoning model needs distinct eligible masks and a spherical support")
    write_json(output / "role_plan.json", roles)
    return roles


def replay_roles(saved, evidence):
    spec = json.loads((saved.parent / "scene_spec.json").read_text(encoding="utf-8"))
    if spec.get("evidence") != evidence.provenance:
        raise ValueError("Saved roles came from different image, depth, or masks")
    plan = json.loads(saved.read_text(encoding="utf-8"))
    required = {"base", "regions", "attachments"}
    if (not isinstance(plan, dict) or plan.keys() != required
            or not isinstance(plan["base"], str)
            or any(not isinstance(plan[key], list) or any(not isinstance(item, str) for item in plan[key])
                   for key in plan.keys() - {"base"})):
        raise ValueError("Invalid saved role plan")
    return plan


def infer_solids(run, output, executable, reasoning_model, evidence, saved=None):
    with np.load(run / "moge/geometry.npz", allow_pickle=False) as maps:
        frame = fit_frame(evidence, maps["normal"])
    sheet = output / "measured_views.png"
    inspection_image(frame, evidence, sheet)
    if saved:
        old = json.loads((saved.parent / "scene_spec.json").read_text(encoding="utf-8"))
        if old.get("evidence") != evidence.provenance:
            raise ValueError("Saved solid plan came from different image or point data")
        plan = validate_plan(json.loads(saved.read_text(encoding="utf-8")))
    else:
        plan = choose_solids(output, executable, reasoning_model, frame, sheet)
    write_json(output / "solid_plan.json", plan)
    fitted, score = refine_bounds(frame, evidence, plan)
    write_json(output / "solid_fit.json", {"metrics": score, **fitted})
    spec = solids_spec(frame, evidence, fitted)
    spec["fit"]["bounded_refinement"] = score
    spec["orthogonal_parts"] = True
    return spec


def choose_solids(output, executable, reasoning_model, frame, sheet):
    points = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    part = {"type": "object", "additionalProperties": False,
            "required": ["id", "low", "high", "inferred"], "properties": {
                "id": {"type": "string"}, "low": points, "high": points,
                "inferred": {"type": "boolean"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["parts"],
              "properties": {"parts": {"type": "array", "minItems": 1, "maxItems": 48, "items": part}}}
    peaks = face_peaks(frame)
    write_json(output / "measured_planes.json", peaks)
    prompt = (
        "Reconstruct the physical object in the top-left reference using separately editable closed cuboids. "
        "The other panels are measured orthogonal projections of visible 3D points. Each has labeled 0–100 "
        "coordinates that increase to the right and upwards. These are the units for the XYZ bounds, "
        "even when physical axis lengths differ. The lower-left panel is XZ, the lower-right is YZ, "
        "and the top-right is XY. Use all views jointly. Flatten thin panels to measured thickness; "
        "keep openings empty. Join each structural member at its actual interface with its neighbors. "
        "Use measured flat face coordinates and spans where present. Existing visible points may omit "
        "occluded members; only propose missing members when needed to complete evidenced repeated structure. "
        "Create separate spatial parts for visually distinct structural components. Don't turn voids into blocks. "
        "Use lowercase alphanumeric IDs with underscores. Bounds are three numbers [x,y,z] and must be "
        "strictly increasing per dimension. Set inferred true for an entirely unseen part. "
        "Only output JSON with the parts field. Dominant measured plane extents: " + json.dumps(peaks)
    )
    command = server_command(executable, reasoning_model)
    command[command.index("-c") + 1] = "8192"
    with owned_server(command, output / "reasoning.log", ROOT, timeout=240):
        response = ask(sheet, prompt, schema, max_tokens=1800, timeout=240, seed=0,
                       system="Design closed editable solids from measured 3D evidence and the reference. Return JSON.")
    write_json(output / "solid_response.json", response)
    return validate_plan(json.loads(answer(response)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence", type=Path, help="Saved run containing MoGe evidence.")
    source.add_argument("--reference", type=Path, help="Image to process with MoGe for surface or solids mode.")
    parser.add_argument("--moge-python", type=Path, help="Python executable from the MoGe environment.")
    parser.add_argument("--perception-cache", type=Path, help="Hugging Face cache root for image perception.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow the pinned Molmo worker for fresh role inference.")
    roles = parser.add_mutually_exclusive_group(required=True)
    roles.add_argument("--base", help="Manually select the spherical support mask ID for replay.")
    roles.add_argument("--infer-roles", action="store_true", help="Choose mask roles with the reasoning model.")
    roles.add_argument("--replay-role-plan", type=Path, help="Recheck a saved model role plan against the same evidence.")
    roles.add_argument("--visible-surface", action="store_true",
                       help="Mesh the visible MoGe surface and pack the reference texture.")
    roles.add_argument("--scene-volumes", action="store_true", help="Diagnostic reconstruction of independent mask hulls.")
    roles.add_argument("--whole-scene", action="store_true", help="Plan and fit an editable semantic assembly.")
    parser.add_argument("--assembly-plan", type=Path, help="Reuse a model assembly plan with matching evidence.")
    roles.add_argument("--solids", action="store_true", help="Infer and verify closed rectilinear parts.")
    parser.add_argument("--replay-solid-plan", type=Path, help="Rerun a saved model plan against the same evidence.")
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", help="Multimodal llama.cpp model for --infer-roles.")
    parser.add_argument("--region", action="append", default=[], help="Surface mask ID; repeat to add regions.")
    parser.add_argument("--tree", action="append", default=[], help="Attached tree mask ID; repeat to add trees.")
    parser.add_argument("--compare-original", action="store_true",
                        help="Score the evidence run's accepted Blender checkpoint in its own camera.")
    parser.add_argument("--blender", default="blender", help="Path to Blender or executable on PATH.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replay_solid_plan and (not args.solids or args.reference):
        parser.error("--replay-solid-plan requires --solids with saved --evidence")
    if args.assembly_plan and (not args.whole_scene or args.reference):
        parser.error("--assembly-plan requires --whole-scene and saved --evidence")
    requires_model = args.infer_roles or (args.solids and not args.replay_solid_plan) or (
        args.whole_scene and not args.assembly_plan)
    if (requires_model and not args.server_model) or (
        (args.infer_roles or args.solids or args.replay_role_plan or args.whole_scene) and (args.region or args.tree)
    ):
        parser.error("Model-selected reconstruction requires --server-model and no manual part selection")
    if args.visible_surface and (args.region or args.tree or args.compare_original):
        parser.error("--visible-surface uses MoGe evidence alone")
    if args.reference and (not (args.visible_surface or args.solids or args.infer_roles or args.scene_volumes
                                or args.whole_scene)
                           or not args.moge_python):
        parser.error("--reference requires a reconstruction mode and --moge-python")
    if args.reference and (args.infer_roles or args.scene_volumes or args.whole_scene) and not args.trust_remote_code:
        parser.error("Fresh role inference requires --trust-remote-code for the pinned Molmo worker")
    try:
        blender = shutil.which(args.blender)
        if not blender:
            raise ValueError("Specify the Blender executable with --blender")
        output = args.output.resolve()
        if args.reference:
            reference = args.reference.resolve(strict=True)
            python = args.moge_python.resolve(strict=True)
            output.mkdir(parents=True, exist_ok=False)
            previous_hf_home = os.environ.get("HF_HOME")
            if args.perception_cache:
                os.environ["HF_HOME"] = str(args.perception_cache.resolve(strict=True))
            try:
                observe_moge(python, reference, output, 900)
                if args.infer_roles or args.scene_volumes or args.whole_scene:
                    image = output / "moge/input.png"
                    goal = ("Reconstruct the entire visible scene, including small separate objects and "
                            "surface regions. Ignore the background.")
                    inventory = observe_molmo_inventory(image, goal, output / "molmo", 900, ground=True)
                    observe_sam(sys.executable, image, output / "moge/geometry.npz", inventory["concepts"],
                                output / "sam", 900, points=inventory["instance_points"])
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"Reference perception failed. See logs under {output}") from exc
            finally:
                if previous_hf_home is None:
                    os.environ.pop("HF_HOME", None)
                else:
                    os.environ["HF_HOME"] = previous_hf_home
            run = output
        else:
            run = args.evidence.resolve(strict=True)
        evidence = load_surface_evidence(run) if args.visible_surface or args.solids else load_evidence(run)
        checkpoint = None
        if args.compare_original:
            baseline = json.loads((run / "accepted.json").read_text(encoding="utf-8"))
            checkpoint = (run / baseline["scene"]).resolve(strict=True)
            if (not checkpoint.is_relative_to(run) or checkpoint.suffix.lower() != ".blend"
                    or digest(checkpoint) != baseline["checkpoint_sha256"]):
                raise ValueError("Original checkpoint path or hash does not match its manifest")
        if not args.reference:
            output.mkdir(parents=True, exist_ok=False)
        if args.visible_surface:
            spec = visible_surface(evidence, run / "moge/input.png")
        elif args.scene_volumes:
            graph = json.loads((run / "sam/scene_graph.json").read_text(encoding="utf-8"))
            spec = scene_spec(evidence, graph)
        elif args.whole_scene:
            graph = json.loads((run / "sam/scene_graph.json").read_text(encoding="utf-8"))
            if args.assembly_plan:
                saved = json.loads(args.assembly_plan.read_text(encoding="utf-8"))
                if saved.get("evidence") != evidence.provenance:
                    raise ValueError("Assembly plan was generated from different image, masks, or depth")
                plan = saved["plan"]
                write_json(output / "assembly_plan.json", saved)
            else:
                executable = shutil.which(args.server_exe)
                if not executable:
                    raise ValueError("Specify the llama-server executable with --server-exe")
                plan = plan_scene(run, evidence, graph, output, executable, args.server_model)
            candidate_masks, _ = candidates(evidence, graph)
            evidence.masks.update(candidate_masks)
            with np.load(run / "moge/geometry.npz", allow_pickle=False) as maps:
                spec = build_spec(evidence, graph, maps["normal"], plan)
        elif args.infer_roles or args.solids:
            reasoning_exe = shutil.which(args.server_exe)
            if requires_model and not reasoning_exe:
                raise ValueError("Specify the llama-server executable with --server-exe")
            if args.solids:
                spec = infer_solids(run, output, reasoning_exe, args.server_model, evidence, args.replay_solid_plan)
            else:
                plan = infer_roles(run, output, reasoning_exe, args.server_model)
                spec = reconstruct(evidence, plan["base"], plan["regions"], plan["attachments"], check_roles=True)
        elif args.replay_role_plan:
            plan = replay_roles(args.replay_role_plan, evidence)
            write_json(output / "role_plan.json", plan)
            spec = reconstruct(evidence, plan["base"], plan["regions"], plan["attachments"], check_roles=True)
        else:
            spec = reconstruct(evidence, args.base, args.region, args.tree)
        write_json(output / "scene_spec.json", spec)
        tx = Transactions(blender, output, seconds=600, worker_seconds=240, executions=2)
        model = tx.worker({"mode": "reconstruct", "ids": spec["requested_ids"], "spec": spec})
        if model["status"] != "accepted":
            raise RuntimeError(f"Reconstruction failed: {model['detail']}. See {model['directory']}")
        directory = Path(model["directory"])
        metrics = compare(evidence, spec, directory, fixed_camera=True)
        tx.commit(model, 1)
        representation = ("semantic_assembly" if args.whole_scene else
                          "closed_scene_volumes" if args.scene_volumes else "closed_solids" if args.solids
                          else "open_visible_surface" if args.visible_surface else "fitted_objects")
        report = {"status": "reconstructed", "representation": representation,
                  "scene": str(tx.accepted["file"].relative_to(output)),
                  "preview": str(tx.accepted["preview"].relative_to(output)), "fit": spec["fit"],
                  "objects": [row["id"] for row in spec["objects"]], "skipped": spec["skipped"],
                  "reconstruction": metrics}
        if args.solids:
            report["alternate_preview"] = str((directory / "alternate.png").relative_to(output))
            report["inferred_parts"] = [row["id"] for row in spec["objects"] if row["inferred"]]
            report["contact_groups"] = contact_groups(spec["objects"])
        if args.scene_volumes:
            report["alternate_preview"] = str((directory / "alternate.png").relative_to(output))
        if args.whole_scene:
            report["assembly"] = model["assembly"]
            report["alternate_preview"] = str((directory / "alternate.png").relative_to(output))
            report["recovered_standalones"] = spec["recovered_standalones"]
            report["inferred_detail_links"] = spec["inferred_detail_links"]
        if "role_corrections" in spec:
            report["role_corrections"] = spec["role_corrections"]
        report_path = output / "reconstruction_report.json"
        write_json(report_path, report)
        if checkpoint:
            original = tx.worker({"mode": "reference_baseline", "ids": spec["requested_ids"]}, checkpoint)
            if digest(checkpoint) != baseline["checkpoint_sha256"]:
                raise RuntimeError("Original checkpoint changed during comparison")
            folder = Path(original["directory"])
            report["original"] = ({**compare(evidence, spec, folder, fixed_camera=False),
                                   "preview": str((folder / "preview.png").relative_to(output))}
                                  if original["status"] == "accepted" else original)
            write_json(report_path, report)
        print(f"Reconstructed {len(spec['objects'])}/{len(spec['requested_ids'])} instances. Report: {output}")
        return int(report.get("original", {}).get("status") == "rejected")
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
