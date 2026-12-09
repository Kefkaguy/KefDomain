"""Validated semantic inventory from the pinned Molmo worker, without GPU imports."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from src.object_geometry import validate_inventory
from src.scene_plan import unique_keys

ROOT = Path(__file__).resolve().parents[1]


def decode_inventory(answer):
    """Accept Molmo decoded text, optionally enclosed in one JSON code fence."""
    text = answer.get("text") if isinstance(answer, dict) else answer
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError("Molmo returned no usable inventory text")
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        value = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Molmo inventory is not valid JSON") from exc
    return validate_inventory(value)


def image_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe_molmo_inventory(image, goal, output, timeout):
    """Launch Molmo separately; never keep its GPU model resident during SAM or Qwen."""
    image = Path(image).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir()
    target = output / "inventory_observation.json"
    python = Path(os.getenv("KEFDOMAIN_MOLMO_PYTHON") or sys.executable).resolve(strict=True)
    command = [str(python), "-u", str(ROOT / "scripts" / "molmo_inventory.py"),
               "--reference", str(image), "--goal", goal, "--output", str(target),
               "--trust-remote-code"]
    expected = image_digest(image)
    with (output / "molmo.log").open("wb") as log:
        subprocess.run(command, cwd=ROOT, check=True, timeout=timeout,
                       stdout=log, stderr=subprocess.STDOUT)
    result = json.loads(target.read_text(encoding="utf-8"))
    if (result.get("completed") is not True or result.get("provider") != "molmo3"
            or result.get("image_sha256") != expected or image_digest(image) != expected
            or not result.get("model") or not result.get("revision")):
        raise RuntimeError("Incomplete or mismatched Molmo semantic inventory")
    result["concepts"] = validate_inventory({"concepts": result.get("concepts")})
    return result
