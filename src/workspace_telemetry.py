"""Live device readings and conservative completion estimates for the local workspace."""

import importlib.util
import shutil
import subprocess
from threading import Event, Thread
from time import time


class HardwareSampler:
    def __init__(self):
        self.stop = Event()
        self.latest = {"sampled_at": None, "ram": None, "gpus": [], "status": "sampling"}
        self.gpu = shutil.which("nvidia-smi")
        self.thread = Thread(target=self.sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=4)

    def sample(self):
        psutil = None
        if importlib.util.find_spec("psutil"):
            import psutil
        while not self.stop.is_set():
            row = {"sampled_at": time(), "ram": None, "gpus": [], "scope": "whole_system",
                   "status": "available"}
            if psutil:
                memory = psutil.virtual_memory()
                row["ram"] = {"used_bytes": memory.total - memory.available,
                              "total_bytes": memory.total, "available_bytes": memory.available}
            if self.gpu:
                try:
                    output = subprocess.check_output(
                        [self.gpu, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                        text=True, stderr=subprocess.DEVNULL, timeout=3,
                    )
                    row["gpus"] = [{"index": i, "used_bytes": used * 1024**2, "total_bytes": total * 1024**2}
                                   for i, line in enumerate(output.splitlines())
                                   for used, total in [tuple(map(int, line.split(",")))]]
                except (OSError, ValueError, subprocess.SubprocessError):
                    row["gpu_error"] = "GPU memory readings unavailable"
            if not psutil:
                row["ram_error"] = "Install the telemetry extra for RAM readings"
            if not row["ram"] and not row["gpus"]:
                row["status"] = "unavailable"
            self.latest = row
            self.stop.wait(2)


def completion_estimate(report, plan, *, now=None):
    now = time() if now is None else now
    if not report:
        return {"status": "idle", "remaining_seconds": None, "elapsed_seconds": None}
    started = report.get("started_at")
    recorded_elapsed = report.get("elapsed_seconds")
    running = report.get("status") == "running"
    elapsed = max(0, now - started) if started and running else recorded_elapsed
    if not running:
        return {"status": "finished", "outcome": report.get("status"), "remaining_seconds": None,
                "elapsed_seconds": elapsed}
    result = {"status": "estimating", "remaining_seconds": None, "elapsed_seconds": elapsed,
              "confidence": "low", "phase": report.get("phase", "building")}
    if elapsed is None or not plan or recorded_elapsed is None:
        return result
    tasks = plan.get("tasks", [])
    completed = len(plan.get("completed", {}))
    remaining = len(tasks) - completed
    if remaining <= 0:
        result["phase"] = "reviewing"
        return result
    if completed < 2:
        return result
    # Pace includes model loading, rejected attempts, rendering and verification overhead.
    estimate = recorded_elapsed / completed * remaining
    since_update = max(0, elapsed - recorded_elapsed)
    lower = max(0, estimate * .6 - since_update)
    upper = max(0, estimate * 1.8 - since_update)
    if upper <= 0:
        result["status"] = "overdue"
        return result
    result.update(status="estimated", remaining_seconds=max(0, estimate - since_update),
                  range_seconds=[lower, upper], finish_at=now + max(0, estimate - since_update),
                  basis="observed_milestone_pace", completed=completed, total=len(tasks))
    return result
