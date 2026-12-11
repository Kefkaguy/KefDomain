import json
import os
import random

import pytest

from src.construction_plan import ConstructionPlan
from src.construction_review import parse_review
from src.scene_mesh import TriangleMesh
from src.scene_world import SceneWorld
from src.shape_analysis import _triangle_gap, contact
from src.spatial_synthesis import path_position
from src.workspace_telemetry import HardwareSampler, completion_estimate

V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def test_hardware_sampling_handles_missing_dependencies_and_gpu_values(monkeypatch):
    import src.workspace_telemetry as telemetry

    monkeypatch.setattr(telemetry.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(telemetry.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(telemetry.subprocess, "check_output", lambda *a, **k: "2048, 16384\n")
    sampler = HardwareSampler()
    monkeypatch.setattr(sampler.stop, "wait", lambda _: sampler.stop.set())
    sampler.sample()
    assert sampler.latest["ram"] is None
    assert sampler.latest["gpus"][0]["used_bytes"] == 2 * 1024**3
    assert sampler.latest["scope"] == "whole_system"
    monkeypatch.setattr(telemetry.subprocess, "check_output", lambda *a, **k: "N/A, N/A\n")
    sampler.stop.clear()
    sampler.sample()
    assert sampler.latest["status"] == "unavailable"
    assert sampler.latest["gpus"] == []


def test_eta_requires_observed_pace_and_never_claims_exact_finish():
    report = {"status": "running", "started_at": 100, "elapsed_seconds": 100}
    plan = {"tasks": [{}, {}, {}, {}], "completed": {"a": 1}}
    assert completion_estimate(report, plan, now=200)["status"] == "estimating"
    plan["completed"]["b"] = 2
    estimate = completion_estimate(report, plan, now=210)
    assert estimate["range_seconds"] == [50, 170]
    assert estimate["remaining_seconds"] == 90
    assert estimate["confidence"] == "low"
    assert completion_estimate(report, plan, now=500)["status"] == "overdue"
    plan["completed"].update(c=3, d=4)
    assert completion_estimate(report, plan, now=210)["phase"] == "reviewing"
    report["status"] = "failed"
    assert completion_estimate(report, plan, now=210)["remaining_seconds"] is None
    assert completion_estimate(None, None)["status"] == "idle"


def test_contact_is_symmetric_and_bounds_brute_force_distance():
    first = TriangleMesh(V, T)
    rng = random.Random(81)
    for _ in range(24):
        offset = [rng.uniform(-1.5, 1.5) for _ in range(3)]
        second = TriangleMesh([tuple(a+b for a, b in zip(v, offset)) for v in V], T)
        exact = min(_triangle_gap(tuple(first.vertices[k] for k in a),
                                  tuple(second.vertices[k] for k in b)) for a in T for b in T)
        for budget in (1, 4, 100):
            forward = contact(first, second, budget)
            reverse = contact(second, first, budget)
            for key in ("status", "lower_bound", "upper_bound", "pairs_visited", "complete"):
                assert forward[key] == reverse[key]
            assert forward["lower_bound"] <= exact + 1e-12
            assert forward["upper_bound"] >= exact - 1e-12
            if forward["complete"]:
                assert forward["surface_gap"] == pytest.approx(exact, abs=1e-12)


def test_contact_cache_is_revision_scoped_and_retries_are_computational(monkeypatch, tmp_path):
    import src.shape_analysis as analysis
    original = analysis.contact
    calls = []

    def counted(*args):
        calls.append(args[2])
        return original(*args)

    monkeypatch.setattr(analysis, "contact", counted)
    with SceneWorld(tmp_path / "world.sqlite3") as world:
        a = world.put_mesh("A", V, T)["id"]
        b = world.put_mesh("B", [(x+2, y, z) for x, y, z in V], T)["id"]
        assert world.contact(a, b)["surface_gap"] == 1
        assert world.contact(b, a)["surface_gap"] == 1
        assert len(calls) == 1
        world.put_mesh("B", [(x+3, y, z) for x, y, z in V], T, object_id=b)
        assert world.contact(a, b)["surface_gap"] == 2
        assert len(calls) == 2
        retries = []

        def bounded(*_, pair_budget, **kwargs):
            retries.append(pair_budget)
            return {"status": "unknown" if pair_budget < 64000 else "surface_contact"}

        monkeypatch.setattr(world, "contact", bounded)
        assert world.verified_contact(a, b)["status"] == "surface_contact"
        assert retries == [4000, 16000, 64000]


def task(name, **extra):
    return dict(id=name.lower(), goal="Build " + name, objects=[name], strategy="primitive", **extra)


def attachment(name, parent, at=.5):
    return {"object": name, "to": parent, "path": [[0, 0, -1.5], [0, 0, 1.5]], "at": at,
                "anchor": [0, 0, -.5], "up": [0, 0, 1], "direction": [1, 0, .2], "tolerance": .001}


def test_blueprints_are_required_and_dependency_repairs_propagate():
    plan = ConstructionPlan({"action": "plan", "revision": 0, "tasks": [
        task("Root"), task("Branch", attachment=[attachment("Branch", "Root")]),
        task("Tip", attachment=[attachment("Tip", "Branch")])]}, 0)
    with pytest.raises(ValueError, match="executable build"):
        plan.require_blueprints([])
    for t in plan.tasks:
        t["build"] = [{"op": "create", "params": {"id": t["objects"][0], "kind": "box"}}]
    plan.require_blueprints([])
    plan.record_accepted({"operations": plan.tasks[0]["build"]}, 1)
    plan.tasks[0]["build"][0]["params"]["kind"] = "sphere"
    assert plan.snapshot()["procedural_history"][0]["operations"][0]["params"]["kind"] == "box"
    assert "procedural_history" not in plan.model_snapshot()
    plan.completed = {"root": 1, "branch": 2, "tip": 3}
    plan.reopen(["root"], targets={"Root"}, revision=3)
    assert plan.completed == {}
    assert plan.tasks[1]["after"] == ["root"]
    assert plan.tasks[2]["after"] == ["branch"]


def test_attachment_and_later_support_conflict_is_rejected():
    with pytest.raises(ValueError, match="structural attachment or resting support"):
        ConstructionPlan({"action": "plan", "revision": 0, "tasks": [task("Root"),
            task("Branch", attachment=[attachment("Branch", "Root")]),
            task("Other", support=[{"upper": "Branch", "lower": "Other", "tolerance": .01, "max_overlap": .1}])]}, 0)


def test_path_coordinates_use_arc_length_and_quality_pass_needs_evidence():
    assert path_position([[0, 0, 0], [1, 0, 0], [1, 3, 0]], .5) == (1, 1, 0)
    with pytest.raises(ValueError):
        path_position([[0, 0, 0], [0, 0, 0]], .5)
    review = {"action": "review", "verdict": "pass", "reason": "Recognizable", "objects": []}
    with pytest.raises(ValueError, match="quality scores"):
        parse_review(json.dumps(review), [], require_quality=True)
    review["quality"] = dict.fromkeys(("silhouette", "structure", "proportions", "materials", "goal_fidelity"), 4)
    with pytest.raises(ValueError, match="quality scores"):
        parse_review(json.dumps(review), [], require_quality=True)


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"), reason="Requires Blender")
def test_blender_attachments_stay_at_distinct_parent_heights(tmp_path):
    from src.spatial_transaction import Transactions
    tx = Transactions(os.environ["KEFDOMAIN_BLENDER"], tmp_path,
                      seconds=100, worker_seconds=25, executions=4)
    tx.initialize()

    def execute(operations):
        return tx.execute({"action": "execute", "revision": tx.revision,
                               "reason": "Verify general structural attachment", "operations": operations})

    tx.alignment_rules = [{"object": "Root", "axis": 2, "min_ratio": 15}]
    result = execute([{"op": "create", "params": {"id": "Root", "kind": "box", "location": [2, 0, 1.5], "scale": [.2, .2, .2]}}])
    assert result["status"] == "accepted", result
    low, high = result["scene"]["objects"]["Root"]["evaluated"]["bounds"]
    assert high[2] - low[2] >= 15 * (high[0] - low[0])
    rules = [attachment(f"Part{i}", "Root", at) for i, at in enumerate((.25, .5, .75))]
    tx.attachment_rules = rules
    result = execute([{"op": "create", "params": {"id": r["object"], "kind": "box"}} for r in rules])
    assert result["status"] == "accepted", result
    scene = result["scene"]["objects"]
    # Parent local path maps through its scale and translation; each anchor remains distinct.
    zs = []
    for rule in rules:
        matrix = scene[rule["object"]]["matrix"]
        anchor = rule["anchor"]
        actual = tuple(sum(matrix[i][j]*anchor[j] for j in range(3)) + matrix[i][3] for i in range(3))
        parent = scene["Root"]["matrix"]
        point = path_position(rule["path"], rule["at"])
        expected = tuple(sum(parent[i][j]*point[j] for j in range(3)) + parent[i][3] for i in range(3))
        assert actual == pytest.approx(expected, abs=1e-6)
        zs.append(actual[2])
    assert zs[0] < zs[1] < zs[2]
