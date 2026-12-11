"""Construction planning and actions at the runner and Blender boundaries."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_scene_world_agent as agent
from src.construction_actions import ObjectNames
from src.construction_plan import ConstructionPlan
from src.platform_exchange import export_scene
from src.scene_world import SceneWorld
from src.workspace_runs import WorkspaceRuns


def test_plan_rejects_forward_dependency_and_off_task_mutation():
    task = {"id": "base", "goal": "Make a base", "objects": ["Base"], "strategy": "primitive"}
    proposal = {"action": "plan", "revision": 0, "tasks": [{**task, "after": ["later"]}]}
    with pytest.raises(ValueError, match="occur earlier"):
        ConstructionPlan(proposal, 0)
    plan = ConstructionPlan({**proposal, "tasks": [task]}, 0)
    with pytest.raises(ValueError, match="may change only Base"):
        plan.check_scope({"operations": [{"op": "remove", "params": {"target": "Existing"}}]})


def test_geometry_and_query_accept_either_object_identifier():
    identity = "8f3c438e-bbe4-4221-b41d-2eddba32caeb"
    names = ObjectNames([{"id": identity, "metadata": {"native_id": "Base"}}])
    assert names.arguments({"object_id": "Base", "other_id": identity}) == {
        "object_id": identity, "other_id": identity,
    }
    proposal = {"action": "execute", "revision": 3, "reason": "Repair winding",
                "operations": [{"op": "recalculate_normals", "params": {"target": identity}}]}
    assert names.proposal(proposal, 3)["operations"][0]["params"]["target"] == "Base"
    assert proposal["operations"][0]["params"]["target"] == identity


def test_compressed_page_restores_after_reopen_and_invalidates_on_edit(tmp_path):
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    path = tmp_path / "world.sqlite3"
    point = (.3, .3, .02)
    options = {"max_page_bytes": 1024, "max_cells": 32}
    with SceneWorld(path, **options) as world:
        ident = world.put_mesh("Surface", vertices, [(0, 1, 2)])["id"]
        expected = world.query(ident, point)
        assert world.sleep(ident) > 0
        assert world.stats()["cached_cells"] == 0
        assert 0 < world.stats()["page_bytes"] <= 1024
    with SceneWorld(path, **options) as world:
        assert world.query(ident, point) == expected
        assert world.stats()["hits"] > 0 and world.stats()["misses"] == 0
        world.sleep(ident)
        world.put_mesh("Surface", [(x, y, z + 1) for x, y, z in vertices],
                       [(0, 1, 2)], object_id=ident)
        assert world.prefetch(ident) == world.stats()["page_bytes"] == 0
        assert world.query(ident, point)["revision"] == 2


def test_exchange_converts_units_and_mirrored_winding():
    vertices = [(1, 2, 3), (1, 4, 3), (0, 2, 3)]
    with SceneWorld(":memory:") as world:
        ident = world.put_mesh("Panel", vertices, [(0, 1, 2)],
                               metadata={"frame": "blender_world_xyz", "unit_scale": .5})["id"]
        unity = export_scene(world, "unity")["objects"][0]
        assert unity["id"] == ident and unity["vertices"][0] == (.5, 1.5, 1)
        assert unity["triangles"] == [(0, 2, 1)]
        with pytest.raises(ValueError, match="meters per stud"):
            export_scene(world, "roblox")
        roblox = export_scene(world, "roblox", meters_per_unit=.25)["objects"][0]
        assert roblox["vertices"][0] == (2, 6, -4)


def test_snapshot_is_invisible_until_commit_and_rolls_back_all_meshes(tmp_path):
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    path = tmp_path / "snapshot.sqlite3"
    with SceneWorld(path) as writer, SceneWorld(path) as reader:
        with writer.batch():
            ident = writer.put_mesh("Original", vertices, [(0, 1, 2)])["id"]
            assert reader.objects() == []
        assert reader.inspect(ident)["revision"] == 1
        with pytest.raises(ValueError, match="no triangles|must contain triangles"), writer.batch():
            writer.put_mesh("Moved", vertices, [(0, 1, 2)], object_id=ident)
            writer.put_mesh("Invalid", vertices, [])
        assert writer.inspect(ident)["revision"] == reader.inspect(ident)["revision"] == 1
        assert writer.objects()[0]["name"] == "Original"


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")
def test_planned_blender_run_and_multiview_repair(monkeypatch, tmp_path):
    task = {"id": "base", "goal": "Make a blue base", "objects": ["Base"], "strategy": "mixed",
            "closed": ["Base"], "material": ["Base"]}
    # One face on a closed tetrahedron has reversed winding.
    tetrahedron = {"id": "Base", "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   "faces": [[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]]}

    def execute(revision, *ops):
        return {"action": "execute", "revision": revision, "reason": "Build and finish the base",
                "operations": [{"op": op, "params": params} for op, params in ops]}

    task["build"] = execute(0, ("mesh", tetrahedron),
                            ("material", {"target": "Base", "rgba": [1, 0, 0, 1]}))["operations"]
    repaired = execute(0, ("mesh", {**tetrahedron, "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]}),
                       ("material", {"target": "Base", "rgba": [1, 0, 0, 1]}))
    responses = iter([
        {"action": "plan", "revision": 0, "tasks": [task]},
        {"action": "blueprint", "revision": 0, "task": "base", "build": repaired["operations"]},
        {"action": "review", "verdict": "revise", "reason": "Set a blue finish", "objects": ["Base"]},
        execute(1, ("material", {"target": "Base", "rgba": [0, 0, 1, 1]})),
        {"action": "review", "verdict": "pass", "reason": "Blue base visible", "objects": [],
         "quality": dict.fromkeys(("silhouette", "structure", "proportions", "materials", "goal_fidelity"), 8)},
    ])

    def request(endpoint, model, prompt, images, *, reviewer=False, **kwargs):
        response = next(responses)
        assert reviewer == (response["action"] == "review")
        assert all(Path(path).is_file() for path in images)
        if reviewer:
            assert images[0].name == "views.png"
        return json.dumps(response)

    monkeypatch.setattr(agent, "request_model", request)
    output = tmp_path / "construction"
    result = agent.run(SimpleNamespace(
        goal="Build an outward-oriented blue base", output=output,
        blender=os.environ["KEFDOMAIN_BLENDER"], source=None, reference=None, vision=True,
        endpoint="http://127.0.0.1:8080/v1/chat/completions", model=None, server_exe=None,
        server_model=None, moge_python=None, sam_python=None, turns=12, seconds=120,
        worker_seconds=30, worker_calls=8,
    ))
    assert result["status"] == "passed_visual_review"
    assert result["accepted_revision"] == 2
    assert result["syncs"] == 3
    rejected = json.loads(result["attempts"][1]["feedback"])
    assert rejected["code"] == "geometry_contract"
    assert rejected["geometry_contracts"]["Base"]["status"] == "invalid"
    assert result["attempts"][1]["revision"] == 0
    assert [row["verdict"] for row in result["reviews"]] == ["revise", "pass"]
    assert json.loads((output / "construction-plan.json").read_text())["completed"] == {"base": 2}
    workspace = WorkspaceRuns(Path.cwd(), None)
    assert workspace.source_for(output, 0).parent.name == "candidate-001"
    assert workspace.source_for(output, 1).parent.name == "candidate-003"
    assert workspace.source_for(output, 2).parent.name == "candidate-004"


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")
def test_replace_mesh_preserves_identity_and_rolls_back_invalid_loops(tmp_path):
    from src.spatial_transaction import Transactions, digest

    tx = Transactions(os.environ["KEFDOMAIN_BLENDER"], tmp_path,
                      seconds=90, worker_seconds=25, executions=5)
    tx.initialize()

    def execute(op, params):
        return tx.execute({"action": "execute", "revision": tx.revision,
                           "reason": "Test identity and rollback",
                           "operations": [{"op": op, "params": params}]})

    original = execute("create", {"id": "Part", "kind": "box", "location": [2, 0, 0]})
    assert original["status"] == "accepted"
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    result = execute("replace_mesh", {"target": "Part", "vertices": vertices, "faces": faces})
    assert result["status"] == "accepted", result
    assert result["changes"]["Part"]["status"] == "modified"
    row = result["scene"]["objects"]["Part"]
    assert row["matrix"] == original["scene"]["objects"]["Part"]["matrix"]
    assert row["evaluated"]["triangles"] == 4
    checkpoint = tx.accepted["file"]
    rejected = execute("replace_mesh", {"target": "Part", "vertices": vertices,
                                         "faces": [[0, 1, 1]]})
    assert rejected["code"] == "invalid_face"
    assert tx.accepted["file"] == checkpoint and digest(checkpoint) == tx.accepted["sha256"]
