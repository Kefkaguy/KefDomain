import json
import pytest
from src.spatial_registry import MeshFormatError, catalog, decision
from src.construction_plan import ConstructionPlan


def batch(op, params):
    return {"action":"execute","revision":0,"reason":"fixture",
            "operations":[{"op":op,"params":params}]}


def loft():
    return {"id":"Part","profile":[[-1,-1],[1,-1],[1,1],[-1,1]],
            "sections":[{"center":[0,0,0],"scale":[1,1]},
                        {"center":[0,0,3],"scale":[.7,.7]}]}


def compile_step(op, params):
    return decision(json.dumps(batch(op,params)),0)["operations"][0]


def test_distinct_required_contracts():
    for op, keys in (("create_loft",{"id","profile","sections"}),
                     ("create_sweep",{"id","path","radii"}),
                     ("create_raw_mesh",{"id","vertices","faces"})):
        assert set(catalog()[op]["parameters"]["required"]) == keys


def test_unambiguous_normalization_matches_canonical_loft():
    p = loft()
    p["profile"] = [v+[0] for v in p["profile"]]+[[-1,-1,0]]
    p["sections"][0]["scale"] = 1
    p["sections"][1]["scale"] = [.7,.7,1]
    p.update(vertices=[],faces=[],path=[],radii=[],sides=4)
    assert compile_step("mesh",p) == compile_step("create_loft",loft())


def test_mixed_and_ambiguous_fields_are_rejected():
    p = loft()
    p.update(path=[[0,0,0],[0,0,3]],radii=[1,.7])
    with pytest.raises(MeshFormatError):
        compile_step("create_loft",p)
    p = loft()
    p["sections"][0]["scale"] = [1,1,2]
    with pytest.raises(MeshFormatError):
        compile_step("create_loft",p)


def test_invalid_profile_preflight_defers_only_its_task():
    p = loft()
    p["profile"] = [[0,0],[1,1],[0,1],[1,0]]
    good = {"id":"base","goal":"Base","objects":["Base"],"strategy":"primitive",
            "build":[{"op":"create","params":{"id":"Base","kind":"box"}}]}
    bad = {"id":"part","goal":"Part","objects":["Part"],"strategy":"mesh",
           "after":["base"],"build":batch("create_loft",p)["operations"]}
    proposal = {"action":"plan","revision":0,"tasks":[good,bad]}
    plan = ConstructionPlan(proposal,0,require_blueprints=True,allow_partial=True)
    assert plan.tasks[0]["build"]
    assert plan.tasks[1]["build"] == []
    assert plan.pending_blueprints["part"] == ["Part"]
    assert "part" in plan.blueprint_errors
    with pytest.raises(MeshFormatError):
        ConstructionPlan(proposal,0,require_blueprints=True)


def test_model_schema_exposes_only_explicit_mesh_formats():
    from src.construction_plan import MODEL_BLUEPRINT_PLAN
    choices = MODEL_BLUEPRINT_PLAN["properties"]["tasks"]["items"]["properties"]["build"]["items"]["properties"]["op"]["enum"]
    assert {"create_loft","create_sweep","create_raw_mesh"} <= set(choices)
    assert not {"mesh","replace_mesh"}.intersection(choices)
