"""Watchtower regressions for measured joints, edit tasks and bounded generation."""

import json
import math
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from benchmarks.watchtower_plan import arch, watchtower
from scripts import run_scene_world_agent as agent
from scripts.scene_space_server import workspace_state
from src import model_runtime
from src.construction_plan import ConstructionPlan, checkpoint_contacts
from src.scene_world import SceneWorld
from src.spatial_registry import decision
from src.spatial_transaction import Transactions

requires_blender = pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")


def box(name, z):
    return {"op": "create", "params": {"id": name, "kind": "box", "location": [0, 0, z]}}


def span():
    return {
        "object": "Brace",
        "start": "Wall",
        "end": "Deck",
        "start_at": [1, 0.5, 0.5],
        "end_at": [0.9, 0.5, 0],
        "tolerance": 0.002,
    }


def task(name, **extra):
    return {
        "id": name.lower(),
        "goal": name,
        "objects": [name],
        "strategy": "primitive",
        "build": [],
        **extra,
    }


def plan(*tasks):
    return {"action": "plan", "revision": 0, "tasks": list(tasks)}


def execute(revision, *ops):
    return {
        "action": "execute",
        "revision": revision,
        "reason": "Test joint",
        "operations": list(ops),
    }


def test_span_orders_both_parents_and_propagates_repairs():
    p = ConstructionPlan(plan(task("Brace", span=[span()]), task("Deck"), task("Wall")), 0)
    assert [row["id"] for row in p.tasks] == ["deck", "wall", "brace"]
    assert list(checkpoint_contacts(p.tasks[-1])) == [
        {"objects": ["Brace", name], "tolerance": 0.002} for name in ("Wall", "Deck")
    ]
    p.completed = {"deck": 1, "wall": 2, "brace": 3}
    p.reopen(["wall"])
    assert p.completed == {"deck": 1}


def test_span_rejects_self_reference_and_dependency_cycles():
    op = box("Brace", 1)
    op["params"]["span"] = [{**span(), "object": "Deck"}]
    with pytest.raises(ValueError, match="this box"):
        decision(json.dumps(execute(0, op)), 0)
    with pytest.raises(ValueError, match="cycle"):
        ConstructionPlan(
            plan(task("Brace", span=[span()]), task("Deck", after=["brace"]), task("Wall")), 0
        )


def test_inline_span_defaults_are_persisted_only_on_acceptance():
    op = box("Brace", 10)
    rule = span()
    del rule["tolerance"]
    op["params"]["span"] = [rule]
    proposal = decision(json.dumps(execute(2, op)), 2)
    p = ConstructionPlan(plan(task("Wall"), task("Deck"), task("Brace")), 0)
    p.completed = {"wall": 1, "deck": 2}
    p.check_execution(proposal, {"Wall": {}, "Deck": {}})
    assert "span" not in p.active
    p.record_accepted(proposal, 3)
    assert p.active["span"] == [{**rule, "tolerance": 0.001}]
    assert len(list(checkpoint_contacts(p.active))) == 2


def test_edit_task_cannot_verify_an_existing_untouched_mesh():
    p = ConstructionPlan(plan(task("Wall", strategy="edit")), 0, existing=["Wall"])
    result = p.verify({"action": "verify", "revision": 0, "task": "wall"}, 0, {"Wall": {}}, None)
    assert result["status"] == "rejected"
    assert "edit" in result["failures"][0]


@requires_blender
def test_rejected_floating_brace_and_missed_cut_preserve_checkpoint(tmp_path):
    tx = Transactions(
        os.environ["KEFDOMAIN_BLENDER"], tmp_path, seconds=120, worker_seconds=30, executions=7
    )
    tx.initialize()
    deck = box("Deck", 3)
    deck["params"]["scale"] = [2, 2, 0.2]
    assert tx.execute(execute(0, box("Wall", 0), deck))["status"] == "accepted"
    original = tx.accepted["sha256"]
    tx.contact_rules = list(checkpoint_contacts(task("Brace", span=[span()])))
    brace = box("Brace", 10)
    brace["params"]["scale"] = [0.1, 0.1, 1]
    result = tx.execute(execute(1, brace))
    assert result["code"] == "contact_unsatisfied"
    assert "gap bounds" in result["detail"]
    assert tx.revision == 1 and tx.accepted["sha256"] == original
    brace["params"]["span"] = [{**span(), "end_at": [0.1, 0.5, 0]}]
    result = tx.execute(execute(1, brace))
    assert result["status"] == "rejected" and "crosses Wall" in result["detail"]
    assert tx.revision == 1 and tx.accepted["sha256"] == original
    # A live model supplied span inside create.params after declaring two contacts.
    brace["params"]["span"] = [span()]
    other = box("Other", 10)
    other["params"]["span"] = [
        {**span(), "object": "Other", "start_at": [0, 0.5, 0.5], "end_at": [0.1, 0.5, 0]}
    ]
    result = tx.execute(execute(1, brace, other))
    assert result["status"] == "accepted", result
    fits = {
        row["affected"][0]: row["measurement"]
        for row in result["operations"]
        if row["operation"] == "solve_span"
    }
    assert fits["Brace"]["cross_section"] == pytest.approx([0.1, 0.1])
    width = 0.1 * math.dist(*fits["Other"]["endpoints"])
    assert fits["Other"]["cross_section"] == pytest.approx([width, width])
    original = tx.accepted["sha256"]
    cut = {"op": "cut_loft", "params": {"target": "Wall", **arch(0.3, 0.45, 0.4, 0, 8, -0.25)}}
    missed = tx.execute(execute(2, cut))
    assert missed["code"] == "cut_missed" and "surface_snap" in missed["detail"]
    assert tx.revision == 2 and tx.accepted["sha256"] == original
    cut["params"]["surface_snap"] = True
    result = tx.execute(execute(2, cut))
    assert result["status"] == "accepted", result
    assert set(result["scene"]["objects"]) == {"Wall", "Deck", "Brace", "Other"}
    assert 0 < result["scene"]["objects"]["Wall"]["evaluated"]["signed_volume"] < 1


@requires_blender
def test_repeated_openings_on_a_warped_taper(tmp_path):
    """Original live proposal cut outside the wall and retriangulated warped faces."""
    tx = Transactions(
        os.environ["KEFDOMAIN_BLENDER"], tmp_path, seconds=90, worker_seconds=30, executions=3
    )
    tx.initialize()
    tx.geometry_contracts = {"Wall": "solid"}
    wall = {
        "op": "create",
        "params": {
            "id": "Wall",
            "kind": "frustum",
            "scale": [4, 4, 7],
            "location": [0, 0, 4.5],
            "segments": 8,
            "top_ratio": 0.7,
        },
    }
    noise = {
        "op": "deform",
        "params": {
            "target": "Wall",
            "mode": "noise",
            "amount": 0.06,
            "direction": [1, 0, 0],
            "frequency": 3,
            "seed": 42,
        },
    }
    before = tx.execute(execute(0, wall, noise))
    assert before["status"] == "accepted"
    cuts = [
        {
            "op": "cut_loft",
            "params": {
                "target": "Wall",
                "profile": [[-0.15, 0], [-0.15, 0.25], [0, 0.4], [0.15, 0.25], [0.15, 0]],
                "sections": [{"center": [0, 0, d], "scale": [1, 1]} for d in (0, 0.5)],
                "location": [0, -side * r, z],
                "rotation": [side * 1.5707963, 0, 0],
            },
        }
        for r, z in ((1.85, 3.5), (1.7, 5.5))
        for side in (1, -1)
    ]
    result = tx.execute(execute(1, *cuts))
    assert result["status"] == "accepted", result
    assert result["geometry_contracts"]["Wall"]["status"] == "certified"
    assert set(result["scene"]["objects"]) == {"Wall"}
    assert all(row["measurement"]["removed_volume"] > 0 for row in result["operations"])
    assert all(any(row["measurement"]["cutter_translation"]) for row in result["operations"])
    old = before["scene"]["objects"]["Wall"]["evaluated"]["signed_volume"]
    new = result["scene"]["objects"]["Wall"]["evaluated"]["signed_volume"]
    assert 0.05 < old - new < 0.2


def run_agent(tmp_path, monkeypatch, proposal, workers):
    def model(*args, **kwargs):
        return json.dumps(proposal)

    monkeypatch.setattr(agent, "request_model", model)
    return agent.run(
        SimpleNamespace(
            goal="Measured assembly",
            output=tmp_path / "run",
            blender=os.environ["KEFDOMAIN_BLENDER"],
            source=None,
            reference=None,
            vision=False,
            endpoint="unused",
            model=None,
            server_exe=None,
            server_model=None,
            moge_python=None,
            sam_python=None,
            turns=1,
            seconds=180,
            worker_seconds=30,
            worker_calls=workers,
        )
    )


@requires_blender
def test_unfinished_turn_limit_reports_failed_joint(tmp_path, monkeypatch):
    proposal = plan(
        task("Wall", build=[box("Wall", 0)]),
        task(
            "Brace",
            build=[box("Brace", 8)],
            contact=[{"objects": ["Brace", "Wall"], "tolerance": 0.001}],
        ),
    )
    report = run_agent(tmp_path, monkeypatch, proposal, 5)
    assert report["status"] == "turn_limit_reached"
    assert report["accepted_revision"] == 1
    with SceneWorld(tmp_path / "run" / "scene-space.sqlite3") as world:
        unfinished = workspace_state(world, tmp_path / "run")["report"]["unfinished"]
        assert unfinished["task"] == "brace" and "gap bounds" in unfinished["last_failure"]


@requires_blender
def test_repeated_surface_hits_trigger_a_scoped_decision(monkeypatch, tmp_path):
    model_calls = []
    responses = iter(
        [
            plan(task("Wall", build=[box("Wall", 0)]), task("Deck")),
            *[
                {
                    "action": "query",
                    "name": "surface_query",
                    "args": {"target": "Wall", "point": [0, 0, z], "direction": [0, 0, -1]},
                }
                for z in (2, 5)
            ],
            execute(1, box("Deck", 1)),
        ]
    )

    def model(endpoint, model, prompt, images, **kwargs):
        model_calls.append((prompt, kwargs.get("schema")))
        return json.dumps(next(responses))

    monkeypatch.setattr(model_runtime, "owned_server", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(agent, "request_model", model)
    result = agent.run(
        SimpleNamespace(
            goal="Measure a wall and place a deck",
            output=tmp_path / "run",
            blender=os.environ["KEFDOMAIN_BLENDER"],
            source=None,
            reference=None,
            vision=False,
            endpoint="http://127.0.0.1:8080/v1/chat/completions",
            model=None,
            server_exe="unused",
            server_model="unused",
            moge_python=None,
            sam_python=None,
            turns=4,
            seconds=90,
            worker_seconds=30,
            worker_calls=3,
        )
    )
    assert result["geometry_state"] == "milestones_verified"
    assert model_calls[-2][1] is None
    prompt, schema = model_calls[-1]
    assert "same measurement" in prompt
    assert schema["properties"]["action"]["enum"] == ["execute", "block"]


@requires_blender
def test_worker_limit_stops_without_spending_repair_turns(tmp_path, monkeypatch):
    proposal = plan(task("Wall", build=[box("Wall", 0)]), task("Deck", build=[box("Deck", 3)]))
    report = run_agent(tmp_path, monkeypatch, proposal, 2)
    assert report["status"] == "worker_limit_reached"
    assert report["unfinished"]["task"] == "deck"
    assert report["accepted_revision"] == 1
    assert len(report["timings"]["workers"]) == 2


@requires_blender
def test_complete_watchtower_including_last_turn_assembly(tmp_path, monkeypatch):
    proposal = watchtower()
    proposal["tasks"].append(
        {
            "id": "check",
            "goal": "Check final assembly",
            "objects": [],
            "strategy": "edit",
            "after": ["roof"],
            "build": [],
        }
    )
    report = run_agent(tmp_path, monkeypatch, proposal, 15)
    assert report["model_turns"] == 1
    assert report["geometry_state"] == "milestones_verified", report
    assert report["accepted_revision"] == 14
    with SceneWorld(tmp_path / "run" / "scene-space.sqlite3") as world:
        objects = {o["name"]: o["id"] for o in world.objects()}
        assert len(objects) == 43
        for i in range(4):
            for parent in ("Tower", "Deck"):
                hit = world.verified_contact(objects[f"Brace{i}"], objects[parent], tolerance=0.002)
                assert hit["status"] == "surface_contact"
