"""Ask a local reasoning model to design and execute an editable primitive assembly."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scene_plan import SCENE_SCHEMA, validate_scene

API = "http://127.0.0.1:8080/v1/chat/completions"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--output", type=Path, help="Optional new experiment directory.")
    args = parser.parse_args()
    if not 1 <= len(args.goal) <= 1000:
        parser.error("Goal length must be 1 to 1000 characters.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable path.")
    base = ROOT / "outputs" / "generic_scenes"
    base.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    path = output / "creation_report.json"
    report = {"status": "planning", "goal": args.goal}
    write_json(path, report)
    try:
        payload = {
            "messages": [
                {"role": "system", "content": (
                    "You are a 3D modeler using a bounded primitive assembly tool. "
                    "Return JSON with objects and reason. Design a coherent editable model "
                    "with approximately 6 to 10 objects, not a planet preset. Each object has "
                    "a unique id, primitive (box, sphere, cylinder, cone), location [x,y,z], "
                    "dimensions [x,y,z] (full local extents before rotation), rotation_deg "
                    "[x,y,z] (Euler degrees), and color [r,g,b] (linear RGB 0 to 1). "
                    "Z is up; each origin is the center of its local bounding box. "
                    "Cylinders and cones point along local Z. Camera looks from (4,-6,3). "
                    "Use plausible proportions, align contacting parts deliberately, and avoid "
                    "unintentional overlaps. Location range -30 to 30, dimensions 0.05 to 20. "
                    "No code, unsupported objects or additional fields."
                )},
                {"role": "user", "content": args.goal},
            ],
            "temperature": 0.2, "max_tokens": 2200, "stream": False,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object", "schema": SCENE_SCHEMA},
        }
        print("Qwen is designing a scene using generic primitive operations.", flush=True)
        request = Request(
            API, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=600) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Model response exceeds limit.")
        result = json.loads(raw)
        write_json(output / "model_response.json", result)
        choice = result["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete model response.")
        plan = validate_scene(choice["message"]["content"])
        write_json(output / "plan.json", plan)
        report.update(status="executing", plan=plan)
        write_json(path, report)
        print(json.dumps(plan, indent=2), flush=True)
        destination = output / "scene"
        print("Launching Blender with the validated generic scene plan.", flush=True)
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(ROOT / "scripts" / "build_scene.py"),
                 "--", "--plan", str(output / "plan.json"), "--output-dir", str(destination)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        measured = json.loads((destination / "report.json").read_text(encoding="utf-8"))
        if measured.get("passed") is not True or measured.get("completed") is not True:
            raise ValueError("Blender did not complete a validated scene.")
        if measured["plan"] != plan or measured["object_count"] != len(plan["objects"]):
            raise ValueError("Blender report does not match the approved plan.")
        report.update(status="completed", scene=str(destination), validation=measured)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(path, report)
        print(f"Creation report: {path}", flush=True)
        raise
    write_json(path, report)
    print(f"Scene: {destination}", flush=True)
    print(f"Creation report: {path}", flush=True)


if __name__ == "__main__":
    main()
