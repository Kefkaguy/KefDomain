"""A plan can drive geometry without one inference per task."""
import json
import os
from types import SimpleNamespace

import pytest

from src.construction_plan import ConstructionPlan
from src.spatial_synthesis import footprint_shift
from scripts import run_scene_world_agent as agent


def tasks():
    return [
        {"id":"base","goal":"Base","objects":["Base"],"strategy":"primitive",
         "material":["Base"],"build":[{"op":"create","params":{"id":"Base","kind":"box",
            "scale":[4,4,1],"rgba":[.2,.3,.4,1]}}]},
        {"id":"column","goal":"Column on base","objects":["Column"],"strategy":"primitive",
         "after":["base"],"material":["Column"],
         "support":[{"upper":"Column","lower":"Base","tolerance":.001,"max_overlap":0,"uv":[.75,.5]}],
         "build":[{"op":"create","params":{"id":"Column","kind":"cylinder","segments":6,
            "scale":[.3,.3,2],"location":[0,0,12],"rgba":[.5,.3,.1,1]}}]}
    ]


def test_blueprint_scope_and_single_automatic_attempt():
    plan = ConstructionPlan({"action":"plan","revision":0,"tasks":tasks()},0)
    assert plan.automatic_proposal(0,set())["operations"][0]["params"]["id"] == "Base"
    assert plan.automatic_proposal(0,{"base"}) is None
    assert "build" not in plan.model_snapshot()["tasks"][0]
    bad = tasks()
    bad[0]["build"][0]["params"]["id"] = "Unplanned"
    with pytest.raises(ValueError,match="declared objects"):
        ConstructionPlan({"action":"plan","revision":0,"tasks":bad},0)


def test_relative_placement():
    assert footprint_shift([(-.5,-.5,5),(.5,.5,6)],[(-2,-2,0),(2,2,1)], [.75,.5]) == (1,0)


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_one_model_plan_builds_two_supported_objects(monkeypatch,tmp_path):
    calls = []
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps({"action":"plan","revision":0,"tasks":tasks()})
    monkeypatch.setattr(agent,"request_model",request)
    result = agent.run(SimpleNamespace(
        goal="Build a column supported by a base",output=tmp_path/"run",
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=1,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "agent_finish_unverified"
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 2
    assert result["model_turns"] == len(calls) == 1
    assert result["automatic_blueprint_tasks"] == ["base","column"]
