"""Create reference fixtures, run one study condition, or compare recorded outcomes."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.spatial_transaction import write_json

FIXTURES = ("spherical", "planar", "cylindrical", "asymmetric", "furniture", "architectural",
            "mechanical")


def fixtures(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for kind in FIXTURES:
        directory = root / kind
        directory.mkdir()
        command = [args.blender, "--background", "--factory-startup", "--disable-autoexec",
                   "--python-exit-code", "19", "--python",
                   str(ROOT / "scripts/spatial_reference_fixtures.py"), "--", str(directory), kind]
        with (directory / "blender.log").open("wb") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
        if not (directory / "reference.png").exists():
            raise RuntimeError(f"Fixture {kind} did not produce its reference")
    print(f"Generated {len(FIXTURES)} references in {root}")


def run(args):
    args.output = args.output.resolve()
    mode = {"A": "qwen", "B": "inspection", "C": "kernel", "D": "kernel"}[args.condition]
    command = [sys.executable, str(ROOT / "scripts/run_blender_agent.py"), "--mode", mode,
               "--reference", str(args.reference.resolve()), "--goal", args.goal,
               "--output", str(args.output),
               "--blender", args.blender, "--server-exe", args.server_exe, "--server-model",
               args.server_model, "--steps", str(args.steps), "--uvx", args.uvx,
               "--seed", str(args.seed)]
    if args.condition == "D":
        if not args.trust_remote_code:
            raise ValueError("Condition D requires --trust-remote-code")
        command.extend(["--spatial-feedback", "--trust-remote-code"])
    try:
        import psutil
    except ImportError:
        psutil = None
    smi = shutil.which("nvidia-smi")
    if args.output.exists():
        raise FileExistsError(args.output)
    peaks = {"sampled_peak_process_tree_rss_bytes": None, "sampled_peak_device_vram_mib": None}
    with subprocess.Popen(command, cwd=ROOT) as process:
        while process.poll() is None:
            if psutil:
                try:
                    parent = psutil.Process(process.pid)
                    memory = 0
                    for item in [parent, *parent.children(recursive=True)]:
                        try:
                            memory += item.memory_info().rss
                        except psutil.Error:
                            continue
                    key = "sampled_peak_process_tree_rss_bytes"
                    peaks[key] = max(peaks[key] or 0, memory)
                except psutil.Error:
                    pass
            if smi:
                try:
                    capture = subprocess.run([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                             capture_output=True, text=True, check=True, timeout=4)
                    usage = [int(value.strip()) for value in capture.stdout.splitlines()]
                    if usage:
                        key = "sampled_peak_device_vram_mib"
                        peaks[key] = max(peaks[key] or 0, max(usage))
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
        exit_code = process.returncode
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "resources.json", {**peaks, "exit_code": exit_code})
    if exit_code:
        raise SystemExit(exit_code)


FIELDS = ("run", "mode", "reasoning_model", "model_seed", "reference_sha256", "status",
          "review_task_passed", "review_fidelity_1_to_5",
          "runtime_seconds", "triangles", "degenerate", "accepted_typed_operations", "legacy_executed_steps",
          "rejected_typed_batches", "legacy_rejected_or_error_steps", "constraint_violations",
          "confirmed_corrective_batches", "prompt_tokens", "completion_tokens", "responses_with_usage",
          "model_responses", "sampled_peak_process_tree_rss_bytes", "sampled_peak_device_vram_mib",
          "molmo_peak_reserved_gib")


def compare(args):
    ratings = json.loads(args.ratings.read_text(encoding="utf-8")) if args.ratings else {}
    summaries = []
    for path in args.runs:
        path = path.resolve()
        agent = path / "agent_report.json"
        charge = path / "resources.json"
        resources = json.loads(charge.read_text(encoding="utf-8")) if charge.is_file() else {}
        report = json.loads(agent.read_text(encoding="utf-8")) if agent.is_file() else {
            "status": "missing_agent_report"}
        typed = report.get("mode") in ("C", "D")
        stats = report.get("final_measurements", {})
        final = path / "geometry_final.json"
        legacy = json.loads(final.read_text(encoding="utf-8")) if final.is_file() else {}
        rating = ratings.get(path.name, {})
        steps = report.get("steps", [])
        row = {**report, **resources, **(report.get("usage", {}) if report.get("responses_with_usage") else {}),
               "run": str(path), "review_task_passed": rating.get("task_passed"),
               "review_fidelity_1_to_5": rating.get("fidelity_1_to_5"),
               "triangles": stats.get("evaluated_triangles") if typed else legacy.get("triangles"),
               "degenerate": (sum(o["evaluated"]["degenerate_triangles"]
                                  for o in stats["objects"].values() if o["type"] == "MESH")
                              if typed and stats else sum(o["zero_area_faces"] for o in legacy["meshes"])
                              if legacy else None),
               "accepted_typed_operations": report.get("accepted_operations"),
               "rejected_typed_batches": report.get("rejected_batches"),
               "legacy_executed_steps": (None if typed or not agent.is_file() else sum(
                   item["status"].startswith("executed") for item in steps)),
               "legacy_rejected_or_error_steps": (None if typed or not agent.is_file() else sum(
                   item["status"] in {"rejected", "tool_error", "not_approved"} for item in steps)),
               "constraint_violations": (json.dumps(report["constraint_violations"], sort_keys=True)
                                         if "constraint_violations" in report else None)}
        summaries.append({key: row.get(key) for key in FIELDS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Wrote {len(summaries)} comparison rows to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("fixtures")
    create.add_argument("--blender", required=True)
    create.add_argument("--output", type=Path, required=True)
    create.set_defaults(handler=fixtures)
    operate = commands.add_parser("run")
    operate.add_argument("--condition", choices="ABCD", required=True)
    operate.add_argument("--reference", type=Path, required=True)
    operate.add_argument("--output", type=Path, required=True)
    operate.add_argument("--goal", required=True)
    operate.add_argument("--blender", required=True)
    operate.add_argument("--server-exe", required=True)
    operate.add_argument("--server-model", required=True)
    operate.add_argument("--steps", type=int, default=5)
    operate.add_argument("--seed", type=int, default=42)
    operate.add_argument("--uvx", default="uvx")
    operate.add_argument("--trust-remote-code", action="store_true")
    operate.set_defaults(handler=run)
    summarize = commands.add_parser("compare")
    summarize.add_argument("--runs", type=Path, nargs="+", required=True)
    summarize.add_argument("--output", type=Path, required=True)
    summarize.add_argument("--ratings", type=Path)
    summarize.set_defaults(handler=compare)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
