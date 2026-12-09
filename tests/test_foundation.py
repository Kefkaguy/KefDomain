import tomllib
from pathlib import Path


def test_python_version_contract():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["requires-python"] == ">=3.11,<3.12"
    assert (root / ".python-version").read_text().strip() == "3.11"
