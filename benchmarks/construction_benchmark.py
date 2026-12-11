"""Run paired planned/direct construction trials with identical task and runtime budgets."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="JSON list of {goal, reference?} objects")
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", required=True)
    parser.add_argument("--server-exe", required=True)
    parser.add_argument("--server-model", required=True)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--review-endpoint")
    parser.add_argument("--review-model")
    parser.add_argument("--telemetry", action="store_true")
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text(encoding="utf-8"))
    if not isinstance(fixtures, list) or not 1 <= len(fixtures) <= 50:
        parser.error("Expected 1..50 fixture objects")
    for fixture in fixtures:
        if (not isinstance(fixture, dict) or set(fixture) - {"goal", "reference"}
                or not isinstance(fixture.get("goal"), str) or not fixture["goal"].strip()):
            parser.error("Each fixture requires a goal and may include a reference path")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shared = [sys.executable, str(ROOT / "scripts/run_scene_world_agent.py"),
              "--blender", args.blender, "--server-exe", args.server_exe,
              "--server-model", args.server_model, "--seconds", str(args.seconds),
              "--turns", str(args.turns), "--vision"]
    for flag in ("review_endpoint", "review_model"):
        value = getattr(args, flag)
        if value:
            shared.extend(["--" + flag.replace("_", "-"), value])
    if args.telemetry:
        shared.append("--telemetry")
    rows = []
    for i, fixture in enumerate(fixtures, 1):
        order = ("planned", "direct") if i % 2 else ("direct", "planned")
        for mode in order:
            label = f"{i:02d}-{mode}"
            run = output / label
            command = [*shared, "--goal=" + fixture["goal"], "--output", str(run)]
            if fixture.get("reference"):
                reference = (args.fixtures.resolve().parent / fixture["reference"]).resolve(strict=True)
                command.extend(["--reference", str(reference)])
            if mode == "direct":
                command.append("--direct")
            start = monotonic()
            with (output / f"{label}.log").open("wb") as log:
                status = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        check=False).returncode
            path = run / "v2-report.json"
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            rows.append({"fixture": i, "mode": mode, "seconds": round(monotonic() - start, 2),
                         "exit_code": status, "status": report.get("status", "missing_report"),
                         "accepted_revision": report.get("accepted_revision"),
                         "attempts": len(report.get("attempts", [])),
                         "reviews": report.get("reviews", []), "resources": report.get("resources")})
            (output / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
