"""Regression: six declared objects and a four-operation initial blueprint."""
import json
import os
from types import SimpleNamespace
import pytest
from src.construction_plan import ConstructionPlan
from scripts import run_scene_world_agent as agent


def create(name, index):
    return {"op":"create","params":{"id":name,"kind":"box",
            "location":[index*2,0,0],"rgba":[.2,.5,.3,1]}}


def plan_data():
    names = [f"Part{i}" for i in range(1,7)]
    return {"action":"plan","revision":0,"tasks":[{"id":"parts","goal":"Six solid parts",
        "objects":names,"strategy":"primitive","build":[create(n,i) for i,n in enumerate(names[:4])]}]}


def test_incomplete_batch_is_pending_not_verified():
    p = ConstructionPlan(plan_data(),0,require_blueprints=True,allow_partial=True)
    assert p.pending_blueprints == {"parts":["Part5","Part6"]}
    scene = {f"Part{i}":{} for i in range(1,5)}
    result = p.verify({"action":"verify","revision":1,"task":"parts"},1,scene,None)
    assert result["status"] == "pending_blueprint"
    assert result["missing_objects"] == ["Part5","Part6"]
    assert p.completed == {}
    with pytest.raises(ValueError,match="missing declared objects"):
        p.update_blueprint({"action":"blueprint","revision":1,"task":"parts","build":[create("Part1",0)]},1,scene)
    p.update_blueprint({"action":"blueprint","revision":1,"task":"parts",
                        "build":[create("Part5",4),create("Part6",5)]},1,scene)
    assert len(p.automatic_proposal(1,set())["operations"]) == 2


def test_partial_plan_still_rejects_duplicate_creates():
    item = plan_data()
    item["tasks"][0]["build"][1] = create("Part1",0)
    with pytest.raises(ValueError,match="exactly once"):
        ConstructionPlan(item,0,require_blueprints=True,allow_partial=True)


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_four_plus_two_builds_all_six_with_two_model_requests(monkeypatch,tmp_path):
    calls = []
    responses = iter([plan_data(),{"action":"blueprint","revision":1,"task":"parts",
                                   "build":[create("Part5",4),create("Part6",5)]}])
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps(next(responses))
    monkeypatch.setattr(agent,"request_model",request)
    result = agent.run(SimpleNamespace(goal="Six solid parts",output=tmp_path/"run",
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=2,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "agent_finish_unverified",result
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 2
    assert result["model_turns"] == len(calls) == 2
    assert result["planning_failures"] == 0
