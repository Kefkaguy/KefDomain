"""One bounded image-to-plan-to-Blender-to-review cycle with a local llama.cpp server."""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.art_director import ART_SCHEMA, validate_art_plan
from src.planet_spec import PlanetSpec

API = "http://127.0.0.1:8080/v1/chat/completions"


def image_part(path):
    data = path.read_bytes()
    if len(data) > 8_000_000:
        raise ValueError("Image exceeds initial 8 MB limit.")
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Expected a PNG render.")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")},
    }


def ask(image, prompt, schema=None, *, system=None, max_tokens=768, timeout=600,
        endpoint=API, model=None, api_key=None, seed=None, temperature=0.25):
    images = image if isinstance(image, (list, tuple)) else [image] if image else []
    payload = {
        "messages": [
            {"role": "system", "content": system or (
                "You are the art director for an editable low-poly forest planet. "
                "Visual judgments are advisory; Blender owns geometric measurements."
            )},
            {"role": "user", "content": [*(image_part(path) for path in images),
                                         {"type": "text", "text": prompt}]},
        ],
        "temperature": temperature, "max_tokens": max_tokens, "stream": False,
    }
    if endpoint == API and model is None:
        payload["reasoning_effort"] = "none"
    if seed is not None:
        payload["seed"] = seed
    if schema is not None:
        payload["response_format"] = {"type": "json_object"}
        if endpoint == API and model is None:
            payload["response_format"]["schema"] = schema
    if model is not None:
        payload["model"] = model
    request = Request(
        endpoint, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    with urlopen(request, timeout=timeout) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Model response exceeds limit.")
    return json.loads(raw)


def answer(result):
    choice = result["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete or unexpected model completion.")
    content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("No usable model response.")
    return content


def read_run(path):
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("completed") is not True:
        raise ValueError(f"Not a completed and validated scene: {path}")
    return report, PlanetSpec(**report["spec"])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument(
        "--goal", default="Improve this low-poly forest planet artistically. Preserve its identity.",
    )
    args = parser.parse_args()
    if not 1 <= len(args.goal) <= 1000:
        parser.error("Goal must contain 1 to 1000 characters.")
    blender = args.blender.resolve(strict=True)
    if not blender.is_file():
        parser.error("Expected Blender executable path.")
    source = args.run.resolve(strict=True)
    original, current = read_run(source)
    source_image = source / "hero.png"
    base = ROOT / "outputs" / "artistic_revisions"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    report_path = output / "revision_report.json"
    report = {
        "status": "planning", "source_run": str(source), "goal": args.goal,
        "source_image_sha256": hashlib.sha256(source_image.read_bytes()).hexdigest(),
        "source_spec": asdict(current), "source_triangles": original["triangles"],
        "max_revisions": 1,
    }
    write_json(report_path, report)
    try:
        prompt = (
            "Inspect the actual attached render and make ONE artistic revision. "
            "Return JSON only with all seven editable settings and a short image-specific reason. "
            "distribution: uniform or groves (clustered); tree_style: classic or varied "
            "(spire, broad, round trees and longer trunks); palette: green or autumn "
            "(sparse amber trees); lighting: soft or cinematic (warm key, cool fill, strong rim). "
            "terrain_style: rolling or alpine (sharper ridges and elevation-based rock). "
            "tree_count: integer 20 to 150; relief: 0 to 0.12, fraction of radius. "
            "Keep parameters unchanged when they do not need adjustment. "
            "At least one parameter must change. No code, extra keys, or unsupported features. "
            f"Current specification: {json.dumps(asdict(current))}. "
            f"Artistic goal: {args.goal}"
        )
        print("Qwen is inspecting the original render and planning a revision.", flush=True)
        planned = ask(source_image, prompt, ART_SCHEMA)
        write_json(output / "plan_response.json", planned)
        proposed, reason = validate_art_plan(current, answer(planned))
        write_json(output / "spec.json", asdict(proposed))
        report.update(status="executing", proposed_spec=asdict(proposed), rationale=reason)
        write_json(report_path, report)
        print(json.dumps({"proposed_spec": asdict(proposed), "reason": reason}, indent=2))
        candidate = output / "candidate"
        print("Launching Blender with the validated plan.", flush=True)
        with (output / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                 "--python", str(ROOT / "scripts" / "generate_forest_planet.py"),
                 "--", "--spec", str(output / "spec.json"), "--output-dir", str(candidate)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        generated, actual = read_run(candidate)
        if actual != proposed or generated["tree_count"] != proposed.tree_count:
            raise ValueError("Blender output does not match the approved specification.")
        report.update(
            status="geometry_validated", candidate=str(candidate),
            candidate_validation=generated,
            candidate_image_sha256=hashlib.sha256((candidate / "hero.png").read_bytes()).hexdigest(),
        )
        write_json(report_path, report)
        print("Blender validation passed. Qwen is reviewing the new render.", flush=True)
        reviewed = ask(
            candidate / "hero.png",
            "Review the attached revised forest planet. State which artistic goals appear "
            "achieved, what remains weak, and the next suggested change. Do not claim "
            "geometric errors without evidence. You see only the revised image in this request, "
            "not the original. Do not claim a measured before/after improvement. "
            f"Original plan rationale: {reason}. Artistic goal: {args.goal}",
        )
        write_json(output / "review_response.json", reviewed)
        report.update(
            status="completed", artistic_review=answer(reviewed),
            artistic_improvement_verified=False,
        )
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        write_json(report_path, report)
        print(f"Revision report: {report_path}", flush=True)
        raise
    write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"Revision report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
