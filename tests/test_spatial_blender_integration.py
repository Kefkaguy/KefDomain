"""Set KEFDOMAIN_BLENDER to a Blender 4.5 executable to exercise trusted workers."""

import json
import os

import pytest

from src.spatial_registry import decision
from src.spatial_transaction import Transactions, digest

BLENDER = os.getenv("KEFDOMAIN_BLENDER")
pytestmark = pytest.mark.skipif(not BLENDER, reason="Set KEFDOMAIN_BLENDER to run Blender tests")


@pytest.fixture
def tx(tmp_path):
    transaction = Transactions(BLENDER, tmp_path, seconds=240, worker_seconds=60, executions=12)
    transaction.initialize()
    return transaction


def op(name, **params):
    return {"op": name, "params": params}


def execute(tx, steps, constraints=None, optimize=None):
    value = {"action": "execute", "reason": "test", "revision": tx.revision,
             "operations": steps, "constraints": constraints or {}}
    if optimize:
        value["optimize"] = optimize
    return tx.execute(decision(json.dumps(value), tx.revision))


def test_composition_attach_and_world_space(tx):
    result = execute(tx, [op("create", id="ground", kind="plane", scale=[4, 4, 1]),
                          op("create", id="part", kind="box", location=[.2, 0, 2],
                             rotation=[.5, 0, 0], scale=[2, 1, .5]),
                          op("attach", target="part", surface="ground", anchor=[0, 0, -.5],
                             point=[.2, 0, .25], up=[0, 0, 1], max_distance=1)],
                     {"contact": [{"target": "part", "surface": "ground", "anchor": [0, 0, -.5],
                                   "max_gap": .001, "up": [0, 0, 1], "max_angle": .5}]})
    assert result["status"] == "accepted", result
    assert tx.revision == 1
    assert result["operations"][2]["measurement"]["point"] == pytest.approx([.2, 0, 0], abs=1e-6)
    assert result["scene"]["objects"]["part"]["evaluated"]["bounds"][0][2] == pytest.approx(0, abs=1e-6)


def test_rollback_after_partial_batch_preserves_checkpoint(tx):
    initial = execute(tx, [op("create", id="left", kind="box"),
                           op("create", id="right", kind="box", location=[3, 0, 0]),
                           op("material", target="left", rgba=[.3, .7, .1, 1])])
    assert initial["status"] == "accepted", initial
    accepted, initial_hash = tx.accepted["file"], tx.accepted["sha256"]
    pointer = (tx.output / "accepted.json").read_bytes()
    failed = execute(tx, [op("transform", target="right", location=[.25, .2, .1]),
                          op("material", target="right", rgba=[1, 0, 0, 1])],
                     {"protected": ["left"], "no_collision": [["left", "right"]]})
    assert failed["code"] == "collision", failed
    assert digest(accepted) == initial_hash
    assert (tx.output / "accepted.json").read_bytes() == pointer
    rejected = execute(tx, [op("deform", target="left", mode="directional", amount=.1)],
                       {"protected": ["left"]})
    assert rejected["code"] == "protected_changed", rejected
    query = execute(tx, [op("surface_query", target="right", point=[3, 0, 3], direction=[0, 0, -1])])
    assert query["operations"][0]["measurement"]["point"] == pytest.approx([3, 0, .5])
    assert tx.revision == 1


def test_constraints_near_containment_and_search(tx):
    initial = execute(tx, [op("create", id="outer", kind="box", scale=[4, 4, 4]),
                           op("create", id="inner", kind="box", location=[4, 0, 0])])
    assert initial["status"] == "accepted", initial
    collision = execute(tx, [op("transform", target="inner", location=[0, 0, 0])],
                        {"no_collision": [["outer", "inner"]]})
    assert collision["code"] == "collision", collision
    optimal = execute(tx, [op("bevel", target="outer", width=.09)], optimize={
        "operation_index": 0, "parameter": "width", "low": .03, "high": .12, "samples": 3,
        "objectives": [{"metric": "aspect", "objects": ["outer"], "weight": 1}],
    })
    assert optimal["status"] == "accepted", optimal
    assert len(optimal["samples"]) == 3
    tx.maximum = tx.started
    limited = execute(tx, [op("transform", target="inner", location=[5, 0, 0])])
    assert limited["code"] == "budget"


def test_topology_and_motion_limits(tx):
    assert execute(tx, [op("create", id="panel", kind="plane")])["status"] == "accepted"
    topology = execute(tx, [op("subdivide", target="panel", cuts=2)], {"preserve_topology": ["panel"]})
    assert topology["code"] == "topology_changed", topology
    motion = execute(tx, [op("transform", target="panel", location=[0, 0, .1])],
                     {"max_displacement": {"objects": ["panel"], "limit": .02}})
    assert motion["code"] == "max_displacement", motion
    assert tx.revision == 1


def test_custom_geometry_self_overlap(tx):
    steps = [op("mesh", id="crossing", vertices=[[-1, -1, 0], [1, -1, 0], [0, 1, 0],
                                                  [0, -.5, -1], [0, -.5, 1], [0, .5, .3]],
                faces=[[0, 1, 2], [3, 4, 5]])]
    result = execute(tx, steps, {"no_self_intersection": ["crossing"]})
    assert result["code"] == "self_intersection", result
    assert tx.revision == 0
    assert execute(tx, steps)["status"] == "accepted"


def test_generic_topology_and_boolean(tx):
    assert execute(tx, [op("create", id="sheet", kind="plane"),
                        op("extrude", target="sheet", offset=[0, 0, .25])])["status"] == "accepted"
    joined = execute(tx, [op("create", id="block", kind="box"),
                          op("duplicate", target="block", id="copy", location=[2, 0, 0]),
                          op("join", target="block", source="copy")])
    assert joined["status"] == "accepted", joined
    assert joined["scene"]["objects"]["block"]["base"]["components"] == 2
    assert joined["scene"]["objects"]["copy"]["base"]["vertices"] == 8
    union = execute(tx, [op("create", id="operand", kind="box", location=[.2, .1, .1]),
                         op("boolean", target="block", source="operand", kind="UNION")])
    assert union["status"] == "accepted", union
    assert union["scene"]["objects"]["block"]["base"]["closed_oriented"]
