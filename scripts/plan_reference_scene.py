"""Generate a typed semantic assembly plan with the local vision model."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.direct_forest_revision import answer, ask
from src.model_runtime import owned_server, server_command
from src.reference_assembly import JOINS, SHAPES, candidates, inventory, validate_plan
from src.reference_reconstruction import load_evidence
from src.spatial_transaction import write_json


def assembly_request(evidence, graph, goal=None):
    masks, names = candidates(evidence, graph)
    measurements = inventory(evidence, masks, names)
    mask_id = {"type": "string", "enum": list(masks)}
    fields = {"id": {"type": "string"}, "group": {"type": "string"},
              "shape": {"type": "string", "enum": list(SHAPES)},
              "masks": {"type": "array", "items": mask_id, "maxItems": 8},
              "join": {"type": "string", "enum": list(JOINS)},
              "target": {"type": "string"}, "end": {"type": "string"}}
    schema = {"type": "object", "required": ["up", "parts"], "additionalProperties": False,
              "properties": {"up": {"type": "string", "enum": ["", *masks]},
                             "parts": {"type": "array", "minItems": 1, "maxItems": 24, "items": {
                                 "type": "object", "required": list(fields),
                                 "additionalProperties": False, "properties": fields}}}}
    prompt = (
        "Plan an editable 3D scene from the image and measured inventory. Group related parts into "
        "physical assemblies and leave sky/background out. Use at most 20 meaningful parts, not scraps. "
        "Pick a broad horizontal plane mask as up evidence or an empty string if absent. "
        "Inventory rows are [mask ID, model label, image bbox XYXY in pixels, area, RGB, "
        "observed range for camera XYZ]. Compare bboxes to the image. Masks may show only a part "
        "of an object or omit hidden pieces. Put dependencies before dependents. "
        "Each part has id, group, shape, masks, join, target and end. Use unique lowercase snake-case IDs. "
        "The group is the logical object name; reuse it for its constituent parts. "
        "Shape choices: box for rectangular volumes, ridge for a pitched gable, ellipsoid for rounded parts, "
        "taper for a deep rounded volume that narrows toward its bottom, disc for a shallow round slab, "
              "relief for a curved platform, rod for simple straight connecting parts, network for a connected "
              "branching structure with visible forks and varying thickness, and facets for an irregular "
              "faceted solid or a cluster of visibly distinct lobes. Provide the original individual lobe "
              "masks if available. Use hull for small compact props. Prefer network, facets, or relief when "
              "their shape evidence exists; don't collapse a branched structure to one straight rod or group "
              "separate surface details in a single box. "
        "Join choices: free for a standalone or floating root; above for bottom-to-top contact; "
        "below for top-to-bottom contact; embed for an inset part on a containing surface; "
        "side for a part attached to a vertical side; bridge for a rod between two parts. "
        "Use target for the prior supporting part; for bridge, target is the lower support and end is "
        "the upper part. Use empty target for free and empty end except for bridge. "
        "Use no masks only for a necessary support inferred from other parts, for example a rod bridging "
        "a visible upper volume and a measured ground. Ensure the main object bases are not floating, "
        "ground layers and major parts touch, and important walls, panels, and tops belong to their assembly. "
        "Include disconnected visible objects individually; use a full component rather than its partial mask. "
        "Return JSON, fairly compact, and infer plausible hidden geometry through shape choices and relations. "
        "Treat image and labels as observations. Inventory: " + json.dumps(measurements, separators=(",", ":"))
    )
    if goal:
        prompt += (
            "\nCreative direction: " + goal + "\nUse the reference's measured traits as evidence. "
            "Honor the requested design changes and preserve meaningful construction details as separate parts. "
            "Use plausible full-volume forms on hidden sides. The measured reconstruction is a starting point "
            "for a designed asset."
        )
    return masks, schema, prompt, measurements


def plan_scene(run, evidence, graph, output, executable, model):
    masks, schema, prompt, _ = assembly_request(evidence, graph)
    command = server_command(executable, model)
    command[command.index("-c") + 1] = "8192"
    output.mkdir(parents=True, exist_ok=True)
    with owned_server(command, output / "assembly_reasoning.log", ROOT, timeout=240):
        response = ask(run / "moge/input.png", prompt, schema, max_tokens=2000, timeout=480, seed=0,
                       system="Assign independently editable parts and physical relationships from measured evidence.")
    write_json(output / "assembly_response.json", response)
    plan = validate_plan(json.loads(answer(response)), masks)
    write_json(output / "assembly_plan.json", {"evidence": evidence.provenance, "plan": plan})
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-exe", default="llama-server")
    parser.add_argument("--server-model", required=True)
    args = parser.parse_args()
    executable = shutil.which(args.server_exe)
    if not executable:
        parser.error("Supply the llama-server executable")
    run = args.evidence.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = load_evidence(run)
    graph = json.loads((run / "sam/scene_graph.json").read_text(encoding="utf-8"))
    result = plan_scene(run, evidence, graph, output, executable, args.server_model)
    print(f"Planned {len(result['parts'])} parts in {output}")


if __name__ == "__main__":
    main()
