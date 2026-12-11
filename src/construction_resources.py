"""Optional memory telemetry for one local construction run."""

import json
import shutil
import subprocess
from threading import Event, Thread
from time import monotonic


class ResourceMonitor:
    def __init__(self, path, min_ram_mib):
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("Install the telemetry extra to sample memory") from exc

        self.psutil = psutil
        self.path = path
        self.min_bytes = min_ram_mib * 1024**2
        self.gpu = shutil.which("nvidia-smi")
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)
        self.latest = {}
        self.samples = 0
        self.peak_rss = 0
        self.peak_gpu = None
        self.minimum_available = None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=5)

    def below_minimum(self):
        return self.psutil.virtual_memory().available < self.min_bytes

    def sample(self):
        parent = self.psutil.Process()
        start = monotonic()
        with self.path.open("w", encoding="utf-8") as stream:
            while not self.stop.is_set():
                rss = 0
                for child in [parent, *parent.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                    except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                        continue
                available = self.psutil.virtual_memory().available
                row = {"seconds": round(monotonic() - start, 2), "process_tree_rss_bytes": rss,
                       "system_available_bytes": available}
                if self.gpu:
                    try:
                        output = subprocess.check_output(
                            [self.gpu, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                            timeout=3, text=True, stderr=subprocess.DEVNULL,
                        )
                        gpu_rows = [tuple(map(int, line.split(","))) for line in output.splitlines()]
                        row["gpu_devices_mib"] = [{"used": used, "total": total} for used, total in gpu_rows]
                        if gpu_rows:
                            self.peak_gpu = max(self.peak_gpu or 0, max(used for used, _ in gpu_rows))
                    except (subprocess.SubprocessError, OSError, ValueError):
                        pass
                self.samples += 1
                self.peak_rss = max(self.peak_rss, rss)
                self.minimum_available = min(self.minimum_available or available, available)
                self.latest = row
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                self.stop.wait(1)

    def summary(self):
        return {"samples": self.samples, "peak_process_tree_rss_bytes": self.peak_rss,
                "peak_whole_gpu_mib": self.peak_gpu, "minimum_system_available_bytes": self.minimum_available}
