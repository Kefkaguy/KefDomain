"""Regressions for tower-body syntax failures and no-progress recovery."""
import json
import os
from types import SimpleNamespace

import pytest
from scripts import run_scene_world_agent as agent
from src.blueprint_compiler import RepairBudget, batch_fingerprint, check_inputs, compile_build
from src.construction_plan import ConstructionPlan


def step(op, **params):
    return {"op":op,"params":params}


def execute(revision, *ops):
    return {"action":"execute","revision":revision,"reason":"fixture","operations":list(ops)}


def loft():
    return step("loft_mesh",id="TowerBody",profile=[[-1,-1],[1,-1],[1,1],[-1,1]],
                sections=[{"center":[0,0,0],"scale":[1,1]},
                          {"center":[0,0,4],"scale":[.6,.6]}])


def bad_loft():
    bad = loft()
    bad["params"]["sections"][0]["scale"] = [1,1,2]
    return bad


def tasks():
    return [
        {"id":"foundation","goal":"Foundation","strategy":"primitive","objects":["Base"],
         "build":[step("create",id="Base",kind="box",scale=[4,4,1])]},
        {"id":"tower","goal":"Tapered tower","strategy":"mesh","objects":["TowerBody"],
         "after":["foundation"],"build":[bad_loft()],
         "support":[{"upper":"TowerBody","lower":"Base","tolerance":.001,"max_overlap":0}]},
    ]


def plan():
    return {"action":"plan","revision":0,"tasks":tasks()}


def test_invalid_blueprint_deferred_without_losing_goal_or_valid_tasks():
    p = ConstructionPlan(plan(),0,require_blueprints=True,allow_partial=True)
    assert p.tasks[0]["build"]
    assert p.tasks[1]["build"] == []
    assert p.pending_blueprints["tower"] == ["TowerBody"]
    assert "scale" in p.blueprint_errors["tower"]["detail"]
    assert p.tasks[1]["support"][0]["lower"] == "Base"
    with pytest.raises(ValueError,match="scale"):
        ConstructionPlan(plan(),0,require_blueprints=True)


def test_validate_mesh_shape_before_worker_and_check_source_order():
    broken = loft()
    broken["params"]["profile"] = [[0,0],[1,1],[0,1],[1,0]]
    with pytest.raises(ValueError,match="self-intersects|collinear"):
        compile_build([broken],0)
    p = compile_build([step("duplicate",id="Copy",target="Base")],0)
    with pytest.raises(ValueError,match="do not exist yet"):
        check_inputs(p,[])
    assert check_inputs(p,["Base"]) == p


def test_equivalent_rejected_batches_share_fingerprint_and_fallback():
    a = execute(1,bad_loft())
    legacy = bad_loft()
    legacy["op"] = "mesh"
    legacy["params"]["faces"] = []
    legacy["params"]["sections"][0]["scale"] = [1.,1.,2.]
    b = {"action":"blueprint","revision":1,"task":"tower","build":[legacy]}
    assert batch_fingerprint(a) == batch_fingerprint(b)
    policy = RepairBudget()
    feedback = {"detail":"operations[0].sections[0].scale: invalid array length"}
    assert policy.record(1,"tower",a,feedback) == 1
    with pytest.raises(ValueError,match="Equivalent batch"):
        policy.guard(1,"tower",b)
    policy.record(1,"tower",b,feedback)
    with pytest.raises(ValueError,match="different representation"):
        policy.guard(1,"tower",execute(1,loft()))
    alternate = execute(1,step("sweep_mesh",id="TowerBody",
                           path=[[0,0,0],[0,0,4]],radii=[1,.6],sides=8))
    policy.guard(1,"tower",alternate)
    policy.guard(2,"tower",execute(2,loft()))
    assert policy.context(1,"tower")["avoid"] == {"TowerBody":["loft_mesh"]}


def test_bad_model_operation_type_does_not_break_recovery():
    invalid = execute(1,{"op":[],"params":{}})
    policy = RepairBudget()
    policy.guard(1,"tower",invalid)
    assert policy.record(1,"tower",invalid,{"detail":"invalid op"}) == 1


def run_fixture(monkeypatch,tmp_path,responses,turns):
    calls = []
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps(next(responses))
    monkeypatch.setattr(agent,"request_model",request)
    result = agent.run(SimpleNamespace(goal="Build a foundation and tapered tower",output=tmp_path/"run",
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=turns,seconds=120,
        worker_seconds=30,worker_calls=10))
    return result,calls


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_scoped_execute_compiles_without_blueprint_resubmission(monkeypatch,tmp_path):
    result,calls = run_fixture(monkeypatch,tmp_path,iter([plan(),execute(1,loft())]),2)
    assert result["status"] == "agent_finish_unverified",result
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 2
    assert result["model_turns"] == len(calls) == 2
    assert result["compiled_model_batches_accepted"] == 1


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_repeated_invalid_geometry_stops_without_blender_retries(monkeypatch,tmp_path):
    result,calls = run_fixture(monkeypatch,tmp_path,
                               iter([plan()]+[execute(1,bad_loft())]*5),24)
    assert result["status"] == "construction_blocked",result
    assert result["accepted_revision"] == 1
    assert result["model_turns"] == len(calls) == 6
    assert len(result["timings"]["workers"]) == 2
    assert result["geometry_state"] == "intermediate_unverified"


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_switch_to_sweep_after_initial_and_repeated_loft_failure(monkeypatch,tmp_path):
    alternative = execute(1,step("sweep_mesh",id="TowerBody",
                                 path=[[0,0,0],[0,0,4]],radii=[1,.6],sides=8))
    result,calls = run_fixture(monkeypatch,tmp_path,
                               iter([plan(),execute(1,bad_loft()),alternative]),3)
    assert result["status"] == "agent_finish_unverified",result
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 2
    assert result["model_turns"] == len(calls) == 3
    assert result["recovery"][0]["avoid"] == {"TowerBody":["loft_mesh"]}
    assert len(result["timings"]["workers"]) == 3


def test_fingerprint_matches_reordered_mesh_faces_and_vertices():
    from src.procedural_mesh import mesh_payload
    shape = loft()
    points,faces = mesh_payload(shape["params"])
    raw = step("create_raw_mesh",id="TowerBody",vertices=list(reversed(points)),
        faces=[list(reversed([len(points)-1-i for i in reversed(f)])) for f in reversed(faces)])
    assert batch_fingerprint(execute(1,shape)) == batch_fingerprint(execute(1,raw))


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_explicit_blueprint_executes_inline(monkeypatch,tmp_path):
    response = {"action":"blueprint","revision":1,"task":"tower","build":[loft()]}
    result,calls = run_fixture(monkeypatch,tmp_path,iter([plan(),response]),2)
    assert result["status"] == "agent_finish_unverified",result
    assert result["inline_blueprint_batches"] == [{"task":"tower","revision":2}]
    assert result["model_turns"] == len(calls) == 2
