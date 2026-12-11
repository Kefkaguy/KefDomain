"""Collect aligned perception and compile a measured scene for the design loop."""

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from scripts.moge_geometry import observe_moge
from scripts.plan_reference_scene import assembly_request
from scripts.sam_geometry import observe_sam
from src.molmo_inventory import observe_molmo_inventory
from src.reference_assembly import build_spec, validate_plan
from src.reference_reconstruction import load_evidence
from src.spatial_transaction import digest, write_json


@contextmanager
def model_cache(root):
    previous = os.getenv("HF_HOME")
    if root:
        os.environ["HF_HOME"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = previous


class ReferenceStudy:
    def __init__(self, args, transactions, reference):
        target = args.output / "perception"
        target.mkdir()
        run = args.evidence or target
        if args.evidence:
            report = json.loads((run / "moge/report.json").read_text(encoding="utf-8"))
            if report.get("image_sha256") not in {digest(args.reference), digest(reference)}:
                raise ValueError("Saved perception belongs to a different reference image")
        else:
            with model_cache(args.perception_cache):
                print("Measuring reference depth and normals with MoGe", flush=True)
                observe_moge(args.moge_python, reference, target, self.timeout(transactions))
                image = target / "moge/input.png"
                print("Finding and grounding reference parts with Molmo", flush=True)
                observations = observe_molmo_inventory(
                    image, "Identify foreground pieces, construction details, and distinct material regions. "
                    "Report visible evidence. " + (args.goal or ""), target / "molmo",
                    self.timeout(transactions), ground=True,
                )
                print(f"Measuring part masks with {args.sam_backend.upper()}", flush=True)
                observe_sam(args.sam_python or sys.executable, image, target / "moge/geometry.npz",
                            observations["concepts"], target / "sam", self.timeout(transactions),
                            backend=args.sam_backend, points=observations["instance_points"])
        self.run = run
        self.evidence = load_evidence(run)
        self.graph = json.loads((run / "sam/scene_graph.json").read_text(encoding="utf-8"))
        self.masks, self.schema, self.prompt, self.measurements = assembly_request(
            self.evidence, self.graph,
            args.goal or "Develop an original, well-detailed 3D design guided by the reference.",
        )
        write_json(target / "measurements.json", self.measurements)
        write_json(target / "provenance.json", {"input_run": str(run.resolve()),
                                               "segmentation": self.graph["provider"],
                                               "hashes": self.evidence.provenance})

    @staticmethod
    def timeout(transactions):
        remaining = transactions.time_left()
        if remaining <= 0:
            raise TimeoutError("Time budget exhausted during reference perception")
        return min(900, remaining)

    def fit(self, raw):
        plan = validate_plan(json.loads(raw), self.masks)
        with np.load(self.run / "moge/geometry.npz", allow_pickle=False) as maps:
            return build_spec(self.evidence, self.graph, maps["normal"], plan)

    def compare(self, result, assembly):
        from scripts.reconstruct_reference import compare_assembly

        self.evidence.masks.update(self.masks)
        with np.load(Path(result["directory"]) / "reference-visibility.npz", allow_pickle=False) as maps:
            return compare_assembly(self.evidence, assembly, maps["labels"])
