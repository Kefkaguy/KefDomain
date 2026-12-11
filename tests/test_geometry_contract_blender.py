"""Pre-publication contracts, deterministic repair and compatibility with open surfaces."""

import json
import os

import pytest

from src.spatial_registry import decision
from src.spatial_transaction import Transactions, digest

pytestmark = pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")


def test_invalid_solid_never_replaces_checkpoint_and_repairs_are_revalidated(tmp_path):
    tx = Transactions(os.environ["KEFDOMAIN_BLENDER"], tmp_path,
                      seconds=120, worker_seconds=30, executions=10)
    tx.initialize()
    before = (tmp_path / "accepted.json").read_bytes()
    source_hash = tx.accepted["sha256"]
    tx.geometry_contracts = {"Terrain": "solid"}
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 2, 2]]
    open_faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2]]

    def execute(*operations):
        proposal = {"action": "execute", "revision": tx.revision, "reason": "Contract regression",
                    "operations": [{"op": op, "params": params} for op, params in operations]}
        return tx.execute(decision(json.dumps(proposal), tx.revision))

    rejected = execute(("mesh", {"id": "Terrain", "vertices": vertices, "faces": open_faces}))
    assert rejected["code"] == "geometry_contract"
    assert not (tmp_path / "candidate-002/scene.blend").exists()
    assert (tmp_path / "accepted.json").read_bytes() == before
    assert digest(tx.accepted["file"]) == source_hash and tx.revision == 0
    diagnostics = rejected["geometry_contracts"]["Terrain"]
    assert diagnostics["topology"]["boundary_edges"] == 3
    assert diagnostics["topology"]["unused_vertices"] == 1

    repaired = execute(("mesh", {"id": "Terrain", "vertices": vertices, "faces": open_faces}),
                       ("repair_mesh", {"target": "Terrain", "fill_holes": True}))
    assert repaired["status"] == "accepted", repaired
    assert repaired["geometry_contracts"]["Terrain"]["solid_validity_certified"]
    assert tx.revision == 1
    assert json.loads((tmp_path / "accepted.json").read_text())["geometry_state"] == "contract_checked_intermediate"
    old = tx.accepted["sha256"]
    invalid_edit = execute(("replace_mesh", {"target": "Terrain", "vertices": vertices[:3],
                                            "faces": [[0, 1, 2]]}))
    assert invalid_edit["code"] == "geometry_contract"
    assert tx.accepted["sha256"] == old and tx.revision == 1
    # Explicit surface classification is allowed independently of a solid contract.
    tx.geometry_contracts["Leaf"] = "surface"
    sheet = execute(("mesh", {"id": "Leaf", "vertices": vertices[:3], "faces": [[0, 1, 2]]}))
    assert sheet["status"] == "accepted", sheet
    assert sheet["geometry_contracts"]["Leaf"]["surface_validity_certified"]
