"""Host-side candidate checks and opt-in Blender Python transaction smoke test."""

import os

import pytest

from src.python_transaction import check_candidate, execute_python
from src.spatial_transaction import Transactions, digest


def row(triangles=1, defects=0):
    quality = {"triangles": triangles, "degenerate_triangles": defects, "collapsed_edges": 0}
    return {"type": "MESH", "base": quality, "evaluated": quality}


def test_python_candidate_checks():
    before = {"objects": {"old": row()}}
    assert check_candidate(before, {"objects": {}}, set())["code"] == "empty_surface"
    assert check_candidate(before, {"objects": {"new": row()}}, {"new"})["code"] == "retired_id"
    assert check_candidate(before, {"objects": {"new": row(defects=1)}}, set())["code"] == (
        "degenerate_geometry")
    accepted = check_candidate(before, {"objects": {"new": row()}}, set())
    assert accepted["changes"] == {"new": {"status": "added"}, "old": {"status": "removed"}}


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")
def test_python_transaction_and_rollback(tmp_path):
    tx = Transactions(os.environ["KEFDOMAIN_BLENDER"], tmp_path,
                      seconds=240, worker_seconds=60, executions=8)
    tx.initialize()
    result = execute_python(tx, "bpy.ops.mesh.primitive_cube_add()", tmp_path)
    assert result["status"] == "accepted", result
    assert tx.revision == 1
    checkpoint = tx.accepted["file"]
    original = digest(checkpoint)
    rejected = execute_python(tx, "raise RuntimeError('test failure')", tmp_path)
    assert rejected["status"] == "rejected"
    assert tx.revision == 1
    assert digest(checkpoint) == original
