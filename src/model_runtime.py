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
    # A TCP connection probe can time out on Windows even without a listener.
    # Test whether the actual local address can be bound instead.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError(
                f"Cannot bind {HOST}:{PORT}; port may be occupied or reserved. "
                "Stop any existing llama-server and check local port availability."
            ) from exc


def server_command(executable, model):
    return [
        str(executable), "-hf", model, "--host", HOST, "--port", str(PORT),
        "-c", "4096", "-np", "1", "--fit", "on", "--lazy-mode", "auto",
    ]


def construction_server_command(executable, model, profile, context=None):
    command = server_command(executable, model)
    command[command.index("-c") + 1] = str(context or (16384 if profile == "consumer" else 8192))
    if profile == "consumer":
        command += ["--load-mode", "none", "--fit-target", "2048", "--image-max-tokens", "1024",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--reasoning", "off"]
    elif profile != "compatible":
        raise ValueError("Unknown construction server profile")
    return command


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
