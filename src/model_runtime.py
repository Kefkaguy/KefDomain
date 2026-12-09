"""Own a local reasoning server for one bounded experiment."""

import json
import socket
import subprocess
from contextlib import contextmanager
from time import monotonic, sleep
from urllib.request import urlopen

HOST = "127.0.0.1"
PORT = 8080


def require_free_port():
    """Never terminate or attach to an unrelated listener."""
    try:
        conn = socket.create_connection((HOST, PORT), timeout=1)
    except ConnectionRefusedError:
        return
    with conn:
        raise RuntimeError("Port 8080 is occupied. Stop your existing llama-server first.")


def server_command(executable, model):
    return [
        str(executable), "-hf", model, "--host", HOST, "--port", str(PORT),
        "-c", "4096", "-np", "1", "--fit", "on", "--lazy-mode", "auto",
    ]


def ready():
    try:
        with urlopen(f"http://{HOST}:{PORT}/health", timeout=2) as response:
            return response.status == 200 and json.loads(response.read(4096)) == {"status": "ok"}
    except (OSError, ValueError):
        return False


def wait_ready(process, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Owned llama-server exited with code {process.returncode}.")
        if ready() and process.poll() is None:
            return
        sleep(1)
    raise TimeoutError("llama-server did not become ready before the startup deadline.")


def stop_owned(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


@contextmanager
def owned_server(command, log_path, cwd, *, timeout=600):
    require_free_port()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(process, timeout)
            yield process
        finally:
            stop_owned(process)
