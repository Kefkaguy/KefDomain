"""Local-only spatial inspection HTTP API and offline interactive wireframe viewer."""
import argparse
import json
import sqlite3
import sys
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scene_tools import SpatialTools
from src.scene_world import SceneWorld
from src.workspace_runs import WorkspaceRuns
from src.workspace_telemetry import HardwareSampler, completion_estimate

ASSETS = Path(__file__).with_name("scene_workspace")


def workspace_state(world, run_directory):
    def read(name):
        if run_directory is None:
            return None
        try:
            path = run_directory / name
            if path.stat().st_size <= 5_000_000:
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    report = read("v2-report.json")
    plan = read("construction-plan.json")
    timing = completion_estimate(report, plan)
    accepted = read("accepted.json")
    milestones = read("milestones.json")
    if report:
        revisions = {}
        for row in report["attempts"]:
            if row["revision"]:
                revisions.setdefault(row["revision"], row.get("action", "execute"))
        report = {"status": report["status"], "reason": report.get("reason", report.get("error")),
                  "unfinished": report.get("unfinished"),
                  "phase": report.get("phase"),
                  "revisions": [{"revision": key, "action": action}
                                for key, action in revisions.items()]}
    return {"objects": world.objects(), "revision": world.scene_revision(),
            "report": report, "accepted_revision": accepted["revision"] if accepted else None,
            "plan": plan, "resources": world.stats(), "timing": timing,
            "geometry_state": (milestones["state"] if milestones and accepted
                               and milestones.get("checkpoint_sha256") == accepted["checkpoint_sha256"]
                               else "intermediate_unverified"),
            "checkpoint_geometry_state": accepted.get("geometry_state", "intermediate_unverified") if accepted
                                         else "intermediate_unverified"}


def handler(world, run_directory=None, runs=None, *, page_mib=0, stack=None, hardware=None):
    active_world = None
    active_directory = None

    def current():
        nonlocal active_world, active_directory
        if runs and runs.active and runs.active != active_directory:
            database = runs.active / "scene-space.sqlite3"
            if database.is_file():
                replacement = SceneWorld(database, max_page_bytes=page_mib * 1024**2)
                if active_world:
                    active_world.close()
                active_world = replacement
                active_directory = runs.active
        return (active_world, active_directory) if active_world else (world, run_directory)

    def cleanup():
        if active_world:
            active_world.close()

    if stack:
        stack.callback(cleanup)

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def parse_request(self):
            if not super().parse_request():
                return False
            if self.headers.get("Host") not in {
                f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
            }:
                self.send({"error": "Open the local workspace address"}, 400)
                return False
            return True

        def send(self, value, code=200, content_type="application/json"):
            data = (json.dumps(value, allow_nan=False).encode() if content_type == "application/json"
                    else value.encode())
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            from urllib.parse import parse_qs, urlsplit
            parsed = urlsplit(self.path)
            try:
                current_world, directory = current()
                assets = {"/": ("index.html", "text/html"), "/workspace.css": ("workspace.css", "text/css"),
                          "/workspace.js": ("workspace.js", "text/javascript")}
                if parsed.path in assets:
                    filename, mime = assets[parsed.path]
                    self.send((ASSETS / filename).read_text(encoding="utf-8"),
                              content_type=mime + "; charset=utf-8")
                elif parsed.path == "/api/workspace":
                    state = workspace_state(current_world, directory)
                    state["hardware"] = hardware.latest if hardware else None
                    state["authoring"] = bool(runs)
                    state["run_id"] = active_directory.parent.name if active_directory else "source"
                    state["running"] = bool(runs and runs.process and runs.process.poll() is None)
                    if runs and runs.active and runs.process.poll() not in (0, None):
                        state["job_error"] = "Construction exited with an error. See the local runner log."
                    self.send(state)
                elif parsed.path == "/api/geometry":
                    self.send(current_world.geometry(parse_qs(parsed.query)["id"][0]))
                elif parsed.path == "/api/catalog":
                    self.send(SpatialTools.catalog())
                else:
                    self.send({"error": "Not found"}, 404)
            except (ValueError, KeyError, IndexError) as exc:
                self.send({"error": str(exc)}, 400)
            except sqlite3.Error as exc:
                self.send({"error": f"Scene database unavailable: {exc}"}, 503)

        def do_POST(self):
            try:
                if self.path not in {"/api/tool", "/api/run"} or self.path == "/api/run" and not runs:
                    self.send({"error": "Not found"}, 404)
                    return
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON required")
                origin = self.headers.get("Origin")
                if origin and origin != f"http://{self.headers['Host']}":
                    raise ValueError("Unexpected origin")
                size = int(self.headers.get("Content-Length", "0"))
                cap = 4_100_000 if self.path == "/api/run" else 65536
                if not 1 <= size <= cap:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(size))
                current_world, directory = current()
                if self.path == "/api/run":
                    if origin is None:
                        raise ValueError("Construction requires a same-origin workspace request")
                    self.send(runs.start(request, directory), 202)
                else:
                    self.send(SpatialTools(current_world).call(request["name"], request.get("args", {})))
            except sqlite3.Error as exc:
                self.send({"error": f"Scene database unavailable: {exc}"}, 503)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self.send({"error": str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--page-mib", type=int, default=32)
    parser.add_argument("--runs", type=Path, help="Directory for workspace construction jobs")
    parser.add_argument("--turns", type=int, choices=range(1, 101), default=40, metavar="1..100")
    parser.add_argument("--worker-calls", type=int, choices=range(1, 101), default=40, metavar="1..100")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--server-exe", type=Path)
    parser.add_argument("--server-model")
    parser.add_argument("--endpoint", help="OpenAI-compatible endpoint for workspace jobs")
    parser.add_argument("--model", help="Model name at the configured endpoint")
    args = parser.parse_args()
    if bool(args.server_exe) != bool(args.server_model):
        parser.error("--server-exe and --server-model must be supplied together")
    if args.server_exe and args.endpoint or args.model and not args.endpoint:
        parser.error("Use either an owned local server or a configured endpoint and optional model")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        hardware = stack.enter_context(HardwareSampler())
        world = stack.enter_context(SceneWorld(args.database, max_page_bytes=args.page_mib * 1024**2))
        runs = WorkspaceRuns(Path(__file__).resolve().parents[1], args) if args.runs else None
        factory = handler(world, args.database.resolve().parent, runs, page_mib=args.page_mib,
                          stack=stack, hardware=hardware)
        with HTTPServer(("127.0.0.1", args.port), factory) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
