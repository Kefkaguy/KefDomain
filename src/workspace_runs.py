"""Launch local construction jobs with bounded inputs and verified source checkpoints."""

import base64
import binascii
import json
import os
import subprocess
import sys
from uuid import uuid4

from src.spatial_transaction import digest


class WorkspaceRuns:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.active = None
        self.process = None

    def source_for(self, directory, revision):
        if directory is None or type(revision) is not int or not 0 <= revision <= 100:
            raise ValueError("Expected a revision from a local construction run")
        pointer = directory / "accepted.json"
        if not pointer.is_file():
            raise ValueError("No accepted local checkpoint is available")
        accepted = json.loads(pointer.read_text(encoding="utf-8"))
        current = (directory / accepted["scene"]).resolve()
        current_hash = accepted["checkpoint_sha256"]
        for number in range(accepted["revision"], revision - 1, -1):
            if current.parent.parent != directory or current.name != "scene.blend":
                raise ValueError("Invalid checkpoint path")
            if not current.is_file() or digest(current) != current_hash:
                raise ValueError("Checkpoint hash mismatch")
            if number == revision:
                return current
            record = json.loads((current.parent / "host_result.json").read_text(encoding="utf-8"))
            current_hash = record["parent_sha256"]
            candidates = sorted(directory.glob("candidate-*/host_result.json"))
            current = next((path.with_name("scene.blend") for path in candidates
                            if json.loads(path.read_text(encoding="utf-8")).get("checkpoint_sha256")
                            == current_hash), None)
            if current is None:
                raise ValueError("Could not verify checkpoint ancestry")
        raise ValueError("Requested revision is newer than the accepted checkpoint")

    def start(self, request, source_directory):
        if self.process is not None and self.process.poll() is None:
            raise ValueError("A construction job is already running")
        if not isinstance(request, dict) or set(request) - {"goal", "reference", "revision"}:
            raise ValueError("Invalid construction request")
        goal = request.get("goal")
        if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 1500 or "\0" in goal:
            raise ValueError("Enter a goal between 1 and 1500 characters")
        source = self.source_for(source_directory, request["revision"]) if "revision" in request else None
        reference = request.get("reference")
        if reference is not None:
            try:
                reference = base64.b64decode(reference, validate=True)
            except (binascii.Error, TypeError):
                raise ValueError("Expected a base64-encoded PNG or JPEG reference") from None
            if len(reference) > 3_000_000 or not reference.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
                raise ValueError("Reference must be a PNG or JPEG under 3 MB")
        job = self.args.runs.resolve() / uuid4().hex
        job.mkdir(parents=True, exist_ok=False)
        target = job / "scene"
        command = [sys.executable, str(self.root / "scripts/run_scene_world_agent.py"),
                   "--output", str(target), "--blender", self.args.blender,
                   "--turns", str(self.args.turns), "--worker-calls", str(self.args.worker_calls),
                   "--vision", "--goal=" + goal.strip()]
        if self.args.server_exe:
            command.extend(["--server-exe", str(self.args.server_exe),
                            "--server-model", self.args.server_model])
        elif self.args.endpoint:
            command.extend(["--endpoint", self.args.endpoint])
            if self.args.model:
                command.extend(["--model", self.args.model])
        if reference:
            path = job / "reference"
            path.write_bytes(reference)
            command.extend(["--reference", str(path)])
        if source:
            command.extend(["--source", str(source)])
        with (job / "runner.log").open("wb") as log:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            self.process = subprocess.Popen(command, cwd=self.root, stdout=log,
                                            stderr=subprocess.STDOUT, **options)
        self.active = target
        return {"status": "started", "id": job.name}
