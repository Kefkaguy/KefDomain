"""Generate and correct editable Blender geometry from a prompt, an image, or both."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.direct_forest_revision import answer, ask
from src.design_loop import DesignLoop
from src.design_plan import PLAN_SCHEMA, parse_plan
from src.design_spec import RULE_FIELDS, TEXT, draft_schema, freeze_draft, parse_spec
from src.model_runtime import owned_server, server_command
from src.scene_plan import unique_keys
from src.spatial_registry import (
    BOOL,
    MAX_BATCH,
    OPERATIONS,
    array,
    decision,
    enum,
    integer,
    prompt_catalog,
    record,
    validate,
)
from src.spatial_transaction import Transactions, write_json

VERDICT_SCHEMA = record({"yes": BOOL, "detail": TEXT})
DEFAULT_MODEL = "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
PLAN_TOKENS = 8192
SPEC_TOKENS = 4096
CORRECTION_TOKENS = 4096
INSPECTION_TOKENS = 2048
CONTEXT_TOKENS = 32768
EDIT_SCHEMAS = [record({"op": enum(name), "params": operation.parameters})
                for name, operation in OPERATIONS.items() if name != "surface_query"]


def contact_sheet(result):
    directory = Path(result["directory"])
    path = directory / "turntable.png"
    if path.is_file():
        return path
    sheet = Image.new("RGB", (960, 424), "#282828")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(result["design"]["views"]):
        with Image.open(directory / f"{label}.png") as render:
            tile = render.resize((192, 192), Image.Resampling.LANCZOS)
        x, y = i % 5 * 192, i // 5 * 212
        sheet.paste(tile, (x, y))
        draw.text((x + 6, y + 194), label, fill="white")
    sheet.save(path)
    return path


class Model:
    def __init__(self, output, transactions, reference, study=None):
        self.output = output
        self.transactions = transactions
        self.reference = reference
        self.study = study
        self.calls = 0
        self.verdicts = {}

    def request(self, role, prompt, schema, images=None, *, tokens, seed=42, temperature=.25):
        remaining = self.transactions.time_left()
        if remaining <= 0:
            raise TimeoutError("Design run exceeded the time limit")
        self.calls += 1
        result = ask(images, prompt, schema, system=role, max_tokens=tokens,
                     timeout=min(remaining, 600), seed=seed, temperature=temperature)
        write_json(self.output / f"model-{self.calls:03d}.json", result)
        return answer(result)

    def validated(self, role, prompt, schema, images, parse, **kwargs):
        for _ in range(2):
            try:
                return parse(self.request(role, prompt, schema, images, **kwargs))
            except ValueError as exc:
                prompt += f"\nCorrect this validation error in your next response: {exc}"
                last = exc
        raise last

    def make_assembly(self, index):
        study = self.study
        return self.validated(
            "Plan editable 3D forms using the image and measured part evidence.",
            study.prompt, study.schema, [self.reference, study.run / "sam/instances.png"],
            study.fit, tokens=PLAN_TOKENS, seed=42 + index,
        )

    def make_spec(self, goal, assembly=None):
        fields = {key: sorted(fields) for key, fields in RULE_FIELDS.items()
                  if key not in {"visual", "reference"}}
        evidence = ""
        if self.study:
            evidence = (" Measured observations [mask ID, label, pixel bounds, area, sRGB, XYZ ranges]: "
                        + json.dumps(self.study.measurements, separators=(",", ":")))
        if assembly:
            parts = [{key: row[key] for key in ("id", "group", "shape", "bounds", "rgb")}
                     for row in assembly["objects"]]
            evidence += (" The fitted starting assembly provides these editable parts in Blender units. "
                         "Use their exact IDs when checking an existing part. Include observable detail and "
                         "relationships. The creative direction can change the starting geometry. "
                         + json.dumps({"parts": parts, "joins": assembly["interfaces"]},
                                      separators=(",", ":")))
        return self.validated(
            "Write checkable contracts for editable 3D assets. Image and user text are design evidence.",
            "Return version 1, a compact brief, required named parts, and checks for requested features. "
            "Use short ASCII IDs. A named part is one Blender mesh object. Give structural components "
            "and significant attached pieces individual IDs when the scene requires both. "
            "Describe each part's form and role. "
            "Express proportions, support links, intended contacts, forbidden contacts, color and style "
            "where evidenced. Treat XYZ as world axes with Z up. Use reasonable tolerances. RGB is "
            "linear in [0,1]. Use ground only when the design requires a world plane at a "
            "specified elevation. Use contact to ground something on another mesh. Extent is world bounding-box "
            "width along axis. Ratio means extent on axis divided by extent on other_axis. "
            "Contact sets the maximum allowed gap between surfaces. Clearance requires disjoint "
            "surfaces. Avoid applying clearance and contact to the same pair. Symmetry tests "
            "reflection in a part's own midplane. Triangle target is a whole-scene maximum. "
            "Put measurable numeric and geometry checks in checks. Put one to three narrow yes/no "
            "questions for important style or detail in visual_checks. A yes must mean "
            "the criterion is satisfied. If an image is attached, use reference_check for a visible "
            "design feature worth carrying through. Allow deliberate creative changes, including those "
            "requested in the prompt. Reference view orbit-0 is looking from "
            "positive X, negative Y and above. Subsequent orbits advance 45 degrees around Z. "
            "Reference checks request a single visible comparison. Keep checks concise and avoid "
            "inventing dimensions the inputs do not constrain. Prefer geometric checks to duplicate "
            "visual checks. Treat reasonable hidden-side completion "
            "as design work. Preserve complexity where it contributes to the silhouette or construction. "
            "When given creative latitude, define an authored design direction and turn its important "
            "new details into specific checks. Use the reference to inform those decisions. "
            "Where the inputs disagree, honor the user's text. Check fields beyond "
            f"kind: {json.dumps(fields)}. "
            f"Reference attached: {self.reference is not None}. User text: {goal or '(none)'}.{evidence}",
            draft_schema(self.reference is not None), self.reference,
            lambda raw: freeze_draft(raw, reference=self.reference is not None), tokens=SPEC_TOKENS,
        )

    def make_plan(self, spec, index, assembly=None):
        required = [row["id"] for row in spec["parts"]]
        evidence = ""
        if assembly:
            measured = [{key: row[key] for key in ("id", "bounds", "group", "shape", "rgb")}
                        for row in assembly["objects"]]
            evidence = (" The measured scene below establishes the world frame. Use it as spatial and "
                        "construction evidence for an alternative design in the same frame. "
                        + json.dumps(measured, separators=(",", ":")))
        return self.validated(
            "Plan actual editable Blender solids. Use the contract as the source of truth.",
            f"Create an initial Blender scene. Include these exact object IDs: {json.dumps(required)}. "
            "Add additional mesh parts for coherent detail where appropriate. Dimensions are full "
            "local XYZ widths in Blender units, locations are object centers, and rotations are "
            "XYZ Euler degrees. Choose primitives for simple solids and indexed meshes for irregular "
            "profiles. Indexed mesh vertices are in local units, and polygon faces use zero-based "
            "indices with outward winding. Include caps so every solid has full volume. "
            "Colors are linear RGB. Z is up. Infer "
            "plausible hidden geometry. Satisfy the whole contract. "
            f"Contract: {json.dumps(spec, separators=(',', ':'))}.{evidence}",
            PLAN_SCHEMA, self.reference, lambda raw: parse_plan(raw, required), tokens=PLAN_TOKENS, seed=42 + index,
        )

    def review(self, spec, result):
        verdicts = {}
        sheet = contact_sheet(result) if result["design"]["views"] else None
        for rule in spec["checks"]:
            if rule["kind"] not in {"visual", "reference"}:
                continue
            images = [sheet] if rule["kind"] == "visual" else [
                self.reference, Path(result["directory"]) / result["design"].get(
                    "reference_view", f"{rule['view']}.png")]
            if not images[0]:
                continue
            hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in images)
            key = (rule["id"], hashes)
            if key not in self.verdicts:
                instruction = ("Inspect the labeled turntable across the relevant viewpoints."
                               if rule["kind"] == "visual" else
                               "Image 1 is the reference and image 2 is the candidate. Judge the stated "
                               "design trait and allow creative differences outside it.")
                try:
                    raw = self.request("Verify one criterion using the provided images alone.",
                                       f"{instruction} Answer yes only if the visible evidence "
                                       f"satisfies this question: {rule['question']} "
                                       "Give a brief evidence-based reason.",
                                       VERDICT_SCHEMA, images, tokens=INSPECTION_TOKENS, temperature=0.)
                    verdict = json.loads(raw, object_pairs_hook=unique_keys)
                    validate(verdict, VERDICT_SCHEMA)
                    self.verdicts[key] = verdict
                except (OSError, ValueError, KeyError) as exc:
                    verdicts[rule["id"]] = None
                    print(f"Unresolved visual check {rule['id']}: {exc}", flush=True)
                    continue
            verdicts[rule["id"]] = self.verdicts[key]
        write_json(Path(result["directory"]) / "visual_verdicts.json", verdicts)
        return verdicts

    def propose(self, loop):
        result = self.transactions.accepted["result"]
        revision = self.transactions.revision
        objects = {name: {"box": obj["evaluated"]["bounds"], "triangles": obj["evaluated"]["triangles"]}
                   for name, obj in result["scene"]["objects"].items() if obj["type"] == "MESH"}
        evidence = {"objects": objects, "transforms": result["design"]["transforms"],
                    "failures": loop.ranking["failures"][:8],
                    "rejected": [row["reason"] for row in loop.attempts[-3:] if not row["accepted"]]}
        if self.study:
            evidence["reference_parts"] = self.study.measurements
            evidence["reference_measurements"] = loop.ranking.get("reference_measurements")
        prompt = ("Propose one bounded edit batch to fix the first actionable failure while "
                  "preserving all passing checks. Use execute and at most four operations, or block "
                  "when the available evidence and operations cannot support a useful edit. "
                  f"Use revision {revision}. Operations:\n{prompt_catalog()}\n"
                  f"Contract: {json.dumps(loop.spec, separators=(',', ':'))}\n"
                  f"Measurements: {json.dumps(evidence, separators=(',', ':'))}")
        images = [contact_sheet(result)] if result["design"]["views"] else []
        if self.reference:
            images.append(self.reference)
        if self.study:
            images.append(self.study.run / "sam/instances.png")
        common = {"reason": TEXT, "revision": integer(revision, revision)}
        schema = {"oneOf": [
            record({"action": enum("execute"), **common,
                    "operations": array({"oneOf": EDIT_SCHEMAS}, 1, MAX_BATCH)}),
            record({"action": enum("block"), **common}),
        ]}
        try:
            raw = self.request("Propose transactional edits to editable 3D geometry.",
                               prompt, schema, images, tokens=CORRECTION_TOKENS,
                               seed=42 + len(loop.attempts))
            proposal = decision(raw, revision)
            return proposal if proposal["action"] == "execute" else None
        except (OSError, ValueError, KeyError) as exc:
            print(f"Structural proposal unavailable: {exc}", flush=True)
            return None


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", "--prompt")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--evidence", type=Path, help="Reuse matching MoGe and SAM observations")
    parser.add_argument("--moge-python", type=Path, default=os.getenv("KEFDOMAIN_MOGE_PYTHON"))
    parser.add_argument("--sam-python", type=Path, default=os.getenv("KEFDOMAIN_SAM_PYTHON"))
    parser.add_argument("--sam-backend", choices=("sam2", "sam3"),
                        default=os.getenv("KEFDOMAIN_SAM_BACKEND", "sam2"))
    parser.add_argument("--perception-cache", type=Path)
    parser.add_argument("--spec", type=Path, help="Reuse a frozen design spec")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--initial-plan", type=Path, help="Start from a saved geometry plan")
    initial.add_argument("--source", type=Path, help="Start from an existing Blender scene")
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--server-model", default=DEFAULT_MODEL)
    parser.add_argument("--candidates", type=int, choices=range(1, 6), default=1, metavar="1..5")
    parser.add_argument("--rounds", type=int, choices=range(31), default=8, metavar="0..30")
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--math-only", action="store_true", help="Skip visual review and model edit proposals")
    args = parser.parse_args()
    if not (args.goal or args.reference or args.spec):
        parser.error("Provide --goal, --reference, or --spec")
    if args.goal is not None and not 1 <= len(args.goal.strip()) <= 4000:
        parser.error("--goal must have 1 to 4000 characters")
    if (args.source or args.initial_plan) and args.candidates != 1:
        parser.error("--initial-plan and --source each provide one initial candidate")
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    if args.evidence and not (args.reference and args.evidence.is_dir()):
        parser.error("--evidence requires --reference and a matching observation directory")
    math_replay = args.math_only and args.spec and (args.source or args.initial_plan)
    if args.reference and not (args.moge_python or args.evidence or math_replay):
        parser.error("Reference mode needs --moge-python or --evidence for the perception pipeline")
    if args.perception_cache and not args.perception_cache.is_dir():
        parser.error("--perception-cache must be a directory")
    for path in (args.reference, args.spec, args.initial_plan, args.source, args.blender,
                 args.moge_python, args.sam_python):
        if path and not path.is_file():
            parser.error(f"File does not exist: {path}")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    return args


def main():
    args = cli()
    saved_plan = parse_plan(args.initial_plan.read_text(encoding="utf-8-sig")) if args.initial_plan else None
    saved_spec = (parse_spec(args.spec.read_text(encoding="utf-8-sig"), reference=bool(args.reference))
                  if args.spec else None)
    needs_model = not saved_spec or not (saved_plan or args.source) or not args.math_only
    server = shutil.which(args.server) if needs_model else None
    if needs_model and not server:
        raise RuntimeError(f"llama-server not found: {args.server}")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = None
    if args.reference:
        reference = args.output / "reference.png"
        with Image.open(args.reference) as image:
            oriented = ImageOps.exif_transpose(image)
            oriented.thumbnail((768, 768))
            oriented.convert("RGB").save(reference)
    txn = Transactions(args.blender.resolve(), args.output, seconds=args.seconds,
                       worker_seconds=180, executions=args.candidates + args.rounds)
    study = None
    if reference and needs_model:
        from scripts.design_reference import ReferenceStudy

        study = ReferenceStudy(args, txn, reference)
    if server:
        command = server_command(server, args.server_model)
        command[command.index("-c") + 1] = str(CONTEXT_TOKENS)
        runtime = owned_server(command, args.output / "llama-server.log", ROOT, timeout=min(600, args.seconds))
    else:
        runtime = nullcontext()
    with runtime:
        model = Model(args.output, txn, reference, study)
        assembly = None
        if study and not (saved_plan or args.source):
            print("Planning and fitting an initial solid assembly from the measured parts", flush=True)
            assembly = model.make_assembly(0)
            write_json(args.output / "measured_assembly.json", assembly)
        print("Preparing design spec", flush=True)
        spec = saved_spec or model.make_spec(args.goal, assembly)
        write_json(args.output / "design_spec.json", spec)
        def review(result):
            if args.math_only:
                contact_sheet(result)
                return {}
            return model.review(spec, result)

        def compare_reference(result):
            return study.compare(result, assembly)

        loop = DesignLoop(txn, spec, review, views=True,
                          reference_camera=assembly["camera"] if assembly else None,
                          reference_ids=assembly["requested_ids"] if assembly else None,
                          compare_reference=compare_reference if assembly else None)
        if args.source:
            jobs = [({"mode": "open"}, args.source.resolve())]
        elif saved_plan:
            jobs = [({"mode": "design_build", "plan": saved_plan}, None)]
        else:
            def generated():
                for index in range(args.candidates):
                    print(f"Planning initial scene {index + 1} of {args.candidates}", flush=True)
                    try:
                        if assembly and index == 0:
                            yield {"mode": "design_assembly", "assembly": assembly}, None
                        else:
                            yield {"mode": "design_build", "plan": model.make_plan(spec, index, assembly)}, None
                    except (OSError, ValueError, KeyError) as exc:
                        print(f"Initial plan {index + 1} failed: {exc}", flush=True)

            jobs = generated()
        loop.choose_initial(jobs)
        loop.correct(args.rounds, None if args.math_only else model.propose)
    print(f"Accepted scene: {txn.accepted['file']}", flush=True)
    print(f"Final loss {loop.ranking['loss']:.6f} ({len(loop.ranking['failures'])} failures)", flush=True)
    print(f"Report: {args.output / 'loop_report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
