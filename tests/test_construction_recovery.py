import json
import os
from types import SimpleNamespace

import pytest

from src.construction_recovery import RepairGuard, fingerprint
from scripts import run_scene_world_agent as agent


def batch(op, params, revision=0):
    return {"action":"execute","revision":revision,"reason":"fixture",
            "operations":[{"op":op,"params":params}]}


def loft(scale):
    return {"id":"Part","profile":[[-1,-1],[1,-1],[1,1],[-1,1]],
            "sections":[{"center":[0,0,0],"scale":[1,1]},
                        {"center":[0,0,3],"scale":scale}]}


def test_equivalent_alias_and_format_fingerprints():
    one = batch("create_loft",loft([.7,.7]))
    params = loft(.7)
    params.update(vertices=[],faces=[])
    two = batch("mesh",params)
    assert fingerprint(one) == fingerprint(two)
    guard = RepairGuard()
    guard.reset(("part",0))
    guard.reject(one,"invalid geometry",geometry_failure=True)
    with pytest.raises(ValueError,match="Equivalent"):
        guard.check(two)


def test_strategy_switch_after_two_geometry_failures():
    guard = RepairGuard()
    guard.reset(("part",0))
    for scale in ([.7,.7,2],[.6,.6,3]):
        guard.reject(batch("create_loft",loft(scale)),"invalid format",geometry_failure=True)
    with pytest.raises(ValueError,match="choose a different"):
        guard.check(batch("create_loft",loft([.7,.7])))
    guard.check(batch("create_sweep",{"id":"Part","path":[[0,0,0],[0,0,3]],"radii":[1,.7]}))
    guard.reset(("part",1))
    assert not guard.guidance()["avoid"]


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_direct_execute_repairs_deferred_mesh_without_extra_inference(monkeypatch,tmp_path):
    initial = {"action":"plan","revision":0,"tasks":[{"id":"part","goal":"Tapered part",
        "objects":["Part"],"strategy":"mesh",
        "build":batch("create_loft",loft([.7,.7,2]))["operations"]}]}
    repaired = batch("create_loft",loft([.7,.7]))
    responses = iter([initial,repaired])
    calls = []
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps(next(responses))
    monkeypatch.setattr(agent,"request_model",request)
    result = agent.run(SimpleNamespace(goal="Build a tapered part",output=tmp_path/"run",
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=2,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "agent_finish_unverified",result
    assert result["accepted_revision"] == 1
    assert result["model_turns"] == len(calls) == 2
    assert result["inline_blueprint_batches"] == [{"task":"part","revision":1}]


def test_identical_geometry_failure_also_triggers_strategy_switch():
    from src.spatial_registry import MeshFormatError
    guard = RepairGuard()
    bad = batch("create_loft",loft([.7,.7,2]))
    guard.reject(bad,"invalid scale",geometry_failure=True)
    with pytest.raises(MeshFormatError,match="Equivalent"):
        guard.check(bad)
    guard.reject(bad,"Equivalent rejected batch",geometry_failure=True)
    assert guard.guidance()["avoid"] == [{"object":"Part","family":"loft"}]


@pytest.mark.skipif(not os.getenv("KEFDOMAIN_BLENDER"),reason="Requires Blender")
def test_repeated_invalid_geometry_stops_before_turn_limit(monkeypatch,tmp_path):
    bad = batch("create_loft",loft([.7,.7,2]))
    initial = {"action":"plan","revision":0,"tasks":[{"id":"part","goal":"Tapered part",
        "objects":["Part"],"strategy":"mesh","build":bad["operations"]}]}
    calls = []
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps(initial if len(calls)==1 else bad)
    monkeypatch.setattr(agent,"request_model",request)
    result = agent.run(SimpleNamespace(goal="Build a tapered part",output=tmp_path/"run",
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=24,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "construction_repair_exhausted",result
    assert result["model_turns"] == len(calls) == 7
    assert result["accepted_revision"] == 0
    assert len(result["timings"]["workers"]) == 1
