import socket
import subprocess
from unittest.mock import Mock

import pytest

from src import model_runtime


def test_server_command_stays_on_loopback():
    command = model_runtime.server_command("llama-server", "example/model:Q4_K_M")
    assert command[:3] == ["llama-server", "-hf", "example/model:Q4_K_M"]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8080"


def test_free_port_probe_releases_socket(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    monkeypatch.setattr(model_runtime, "PORT", port)
    model_runtime.require_free_port()
    model_runtime.require_free_port()


def test_existing_listener_is_not_reused(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        monkeypatch.setattr(model_runtime, "PORT", listener.getsockname()[1])
        with pytest.raises(RuntimeError, match="Cannot bind"):
            model_runtime.require_free_port()


def test_owned_server_stops_after_success(monkeypatch, tmp_path):
    process = Mock()
    monkeypatch.setattr(model_runtime, "require_free_port", Mock())
    monkeypatch.setattr(model_runtime.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(model_runtime, "wait_ready", Mock())
    stop = Mock()
    monkeypatch.setattr(model_runtime, "stop_owned", stop)
    with model_runtime.owned_server(["llama-server"], tmp_path / "server.log", tmp_path) as owned:
        assert owned is process
    stop.assert_called_once_with(process)


def test_owned_server_stops_after_readiness_failure(monkeypatch, tmp_path):
    process = Mock()
    monkeypatch.setattr(model_runtime, "require_free_port", Mock())
    monkeypatch.setattr(model_runtime.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(model_runtime, "wait_ready", Mock(side_effect=TimeoutError("startup")))
    stop = Mock()
    monkeypatch.setattr(model_runtime, "stop_owned", stop)
    with (
        pytest.raises(TimeoutError),
        model_runtime.owned_server(["llama-server"], tmp_path / "server.log", tmp_path),
    ):
        pytest.fail("Unready process was yielded.")
    stop.assert_called_once_with(process)


def test_stop_escalates_on_timeout():
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 15), 0]
    model_runtime.stop_owned(process)
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


def test_stop_does_not_terminate_exited_process():
    process = Mock()
    process.poll.return_value = 0
    model_runtime.stop_owned(process)
    process.terminate.assert_not_called()
