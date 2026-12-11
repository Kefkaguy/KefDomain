import json
import os
from pathlib import Path

import pytest

from src.design_loop import DesignLoop
from src.design_spec import freeze_draft, parse_spec
from src.spatial_transaction import Transactions, digest


def part(id_, location, dimensions, color):
    return {"id": id_, "primitive": "box", "location": location,
            "dimensions": dimensions, "color": color, "rotation_deg": [0, 0, 0]}


def test_freeze_draft_keeps_visual_and_optional_reference_checks():
    draft = {"version": 1, "brief": "A faceted solid", "parts": [{"id": "part", "description": "Solid"}],
             "checks": [{"kind": "flat", "part": "part"}],
             "visual_checks": [{"question": "Does the solid have a faceted silhouette?"}],
             "reference_check": {"question": "Does the profile retain a taper?", "view": "orbit-0"}}
    spec = freeze_draft(json.dumps(draft), reference=True)
    assert [row["kind"] for row in spec["checks"]] == ["flat", "visual", "reference"]
    assert [row["id"] for row in spec["checks"]] == ["check_01", "check_02", "check_03"]
    with pytest.raises(ValueError):
        freeze_draft(json.dumps(draft), reference=False)


def test_repairs_real_geometry_and_rejects_a_regression(tmp_path):
    blender = os.getenv("KEFDOMAIN_BLENDER")
    if not blender:
        pytest.skip("Set KEFDOMAIN_BLENDER to run Blender tests")
    spec = parse_spec(json.dumps({
        "version": 1, "brief": "An upright solid block resting on a blue plinth.",
        "parts": [{"id": "base", "description": "Blue plinth"},
                  {"id": "block", "description": "Upright solid block"}],
        "checks": [
            {"id": "resting", "kind": "contact", "part": "block", "other": "base", "tolerance": .01},
            {"id": "width", "kind": "extent", "part": "block", "axis": 0, "target": 1, "tolerance": .01},
            {"id": "blue", "kind": "palette", "part": "base", "rgb": [.1, .2, .7], "tolerance": .01},
        ],
    }), reference=False)
    block = {
        "id": "block", "primitive": "mesh", "location": [0, 0, 2], "rotation_deg": [0, 0, 0],
        "color": [.4, .4, .4],
        "vertices": [[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                     [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]],
        "faces": [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4],
                  [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    }
    plan = {"reason": "A deliberate gap and color error.",
            "objects": [part("base", [0, 0, .25], [4, 4, .5], [.9, .1, .1]), block]}
    transaction = Transactions(blender, tmp_path, seconds=180, worker_seconds=45, executions=5)
    loop = DesignLoop(transaction, spec, lambda _: {}, views=True)
    loop.choose_initial([({"mode": "design_build", "plan": plan}, None)])
    initial = {c["id"]: c for c in loop.ranking["checks"]}
    assert initial["rule/resting"]["measured"]["gap"] == pytest.approx(1)
    assert initial["rule/blue"]["status"] == "failed"
    pointer = (tmp_path / "accepted.json").read_bytes()
    assert not loop.try_revision({
        "action": "execute", "reason": "Fix two checks at the expense of width", "revision": 0,
        "operations": [
            {"op": "transform", "params": {"target": "block", "location": [0, 0, 1],
                                          "scale": [1.2, 1, 1]}},
            {"op": "material", "params": {"target": "base", "rgba": [.1, .2, .7, 1]}},
        ],
    }, "tradeoff-test")
    tradeoff = loop.attempts[-1]
    assert tradeoff["after_loss"] < tradeoff["before_loss"]
    assert "regressed rule/width" in tradeoff["reason"]
    assert (tmp_path / "accepted.json").read_bytes() == pointer

    loop.correct(rounds=2)
    fixed = {c["id"]: c for c in loop.ranking["checks"]}
    assert transaction.revision == 2
    assert fixed["rule/resting"]["measured"]["gap"] == pytest.approx(0)
    assert fixed["rule/blue"]["status"] == "passed"
    assert loop.ranking["loss"] == 0
    assert len(transaction.accepted["result"]["design"]["views"]) == 10
    assert (transaction.accepted["file"].parent / "bottom.png").is_file()

    pointer = (tmp_path / "accepted.json").read_bytes()
    checkpoint = transaction.accepted["file"]
    sha = digest(checkpoint)
    assert not loop.try_revision({
        "action": "execute", "reason": "Introduce a measurable regression", "revision": 2,
        "operations": [{"op": "transform", "params": {"target": "block", "location": [0, 0, 2]}}],
    }, "regression-test")
    rejected = Path(loop.attempts[-1]["directory"])
    assert (rejected / "scene.blend").is_file()
    assert loop.attempts[-1]["after_loss"] > 0
    assert "regressed rule/resting" in loop.attempts[-1]["reason"]
    assert (tmp_path / "accepted.json").read_bytes() == pointer
    assert digest(checkpoint) == sha
