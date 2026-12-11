import json
import pytest

from src.construction_plan import ConstructionPlan
from src.support_geometry import support_measurement
from src.spatial_registry import decision


def box(x, y, z, X, Y, Z):
    v = [(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),
         (x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
    t = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),
         (0,1,5),(0,5,4),(1,2,6),(1,6,5),
         (2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return v, t


def test_overhanging_platform_with_no_vertex_on_seat():
    upper = box(-2,-2,4,2,2,5)
    lower = box(-1,-1,0,1,1,3)
    result = support_measurement(*upper, *lower)
    assert result["status"] == "supported"
    assert result["overlap_area"] == pytest.approx(4)
    assert result["fraction"] == pytest.approx(.25)
    assert result["delta_z"] == -1
    assert support_measurement(*upper, *lower, min_fraction=.3)["status"] == "insufficient_overlap"


def test_edge_contact_is_not_area_support():
    upper = box(1,-1,3,2,1,4)
    lower = box(-1,-1,0,1,1,3)
    assert support_measurement(*upper, *lower)["status"] == "insufficient_overlap"


def test_pointed_prerequisite_has_no_seat():
    lower = ([(0,0,0),(1,0,0),(0,1,0),(0,0,3)],
             [(0,2,1),(0,1,3),(1,2,3),(2,0,3)])
    assert support_measurement(*box(-1,-1,3,2,2,4), *lower)["status"] == "lower_has_no_flat_seat"


def test_frustum_schema():
    def proposal(params):
        return json.dumps({"action":"execute","revision":0,"reason":"Capped taper",
                           "operations":[{"op":"create","params":params}]})
    params = {"id":"Part","kind":"frustum","top_ratio":.6,"segments":8}
    assert decision(proposal(params), 0)["operations"][0]["params"] == params
    with pytest.raises(ValueError, match="top_ratio"):
        decision(proposal({"id":"Part","kind":"frustum"}), 0)


def test_prerequisite_reopens_and_invalidates_descendants():
    def task(name, part, **extra):
        return {"id":name,"goal":name,"objects":[part],"strategy":"primitive",**extra}
    rule = {"upper":"Deck","lower":"Post","tolerance":.01,"max_overlap":0}
    plan = ConstructionPlan({"action":"plan","revision":0,"tasks":[
        task("post","Post"), task("trim","Trim",after=["post"]),
        task("deck","Deck",support=[rule])]},0)
    plan.completed.update(post=1,trim=2)
    assert plan.active["id"] == "deck"
    assert plan.reopen_support_prerequisite(
        {"status":"lower_has_no_flat_seat","lower":"Post","upper":"Deck"}, 2) == "post"
    assert plan.completed == {}
    assert plan.allowed(plan.active) == ["Post"]
    assert plan.repair_revisions["post"] == 2


def test_local_shelf_below_unrelated_high_geometry():
    low_v, low_t = box(-2,-2,0,2,2,1)
    high_v, high_t = box(1,1,1,2,2,5)
    lower = (low_v+high_v, low_t+[tuple(i+len(low_v) for i in t) for t in high_t])
    upper = box(-1,-1,3,0,0,4)
    result = support_measurement(*upper, *lower)
    assert result["status"] == "supported"
    assert result["seat_z"] == pytest.approx(1)
    assert result["fraction"] == pytest.approx(1)


def test_preflight_and_strategy_switch_before_worker():
    from src.blueprint_compiler import RepairBudget
    tasks = [
        {"id":"post","goal":"Post","objects":["Post"],"strategy":"primitive"},
        {"id":"cap","goal":"Cap","objects":["Cap"],"strategy":"primitive",
         "support":[{"upper":"Cap","lower":"Post","tolerance":.01,"max_overlap":0}]},
    ]
    plan = ConstructionPlan({"action":"plan","revision":0,"tasks":tasks},0)
    cone = {"action":"execute","revision":0,"reason":"Post",
            "operations":[{"op":"create","params":{"id":"Post","kind":"cone"}}]}
    with pytest.raises(ValueError, match="zero flat upper contact area") as rejected:
        plan.check_execution(cone,{})
    policy = RepairBudget()
    policy.record(0,"post",cone,{"code":rejected.value.code,"operation_index":0})
    assert policy.context(0,"post")["avoid"] == {"Post":["create:cone"]}
    frustum = {**cone, "operations":[{"op":"create",
               "params":{"id":"Post","kind":"frustum","top_ratio":.6}}]}
    policy.guard(0,"post",frustum)
    plan.check_execution(frustum,{})


def test_directional_query_routes_and_reports_hit():
    from src.scene_tools import SpatialTools

    from src.scene_world import SceneWorld
    from src.construction_actions import ObjectNames

    with SceneWorld(":memory:") as world:
        v,t = box(-1,-1,0,1,1,2)
        ident = world.put_mesh("Part", v, t, metadata={"native_id":"Part"})["id"]
        tools = SpatialTools(world)
        names = ObjectNames(world.objects())
        args = names.arguments({"target":"Part","point":[0,0,4],
                                "direction":[0,0,-2],"max_distance":3})
        assert args["target"] == ident
        assert "surface_query" in tools.catalog()
        hit = tools.call("surface_query",args)
        assert hit["hit"] and hit["point"] == pytest.approx((0,0,2))
        assert hit["distance"] == pytest.approx(2)
        assert tools.call("surface_query",{**args,"max_distance":1}) == {"hit":False}


def test_blender_frustum_repair_then_overhanging_cap(monkeypatch,tmp_path):
    import os
    from types import SimpleNamespace
    from scripts import run_scene_world_agent as agent

    blender = os.getenv("KEFDOMAIN_BLENDER")
    if not blender:
        pytest.skip("Requires Blender")
    def create(name,kind,scale,**extra):
        return {"op":"create","params":{"id":name,"kind":kind,"scale":scale,**extra}}
    cone = create("Post","cone",[2,2,4],segments=8)
    frustum = create("Post","frustum",[2,2,4],segments=8,top_ratio=.75)
    cap = create("Cap","box",[3,3,.25],location=[0,0,5])
    tasks = [
        {"id":"post","goal":"Tapered post","objects":["Post"],
         "strategy":"primitive","build":[cone]},
        {"id":"cap","goal":"Overhanging cap","objects":["Cap"],"strategy":"primitive",
         "build":[cap],"support":[{"upper":"Cap","lower":"Post",
                                  "tolerance":.001,"max_overlap":0}]},
    ]
    responses = iter([
        {"action":"plan","revision":0,"tasks":tasks},
        {"action":"execute","revision":0,"reason":"Use a flat capped taper",
         "operations":[frustum]},
    ])
    monkeypatch.setattr(agent,"request_model",lambda *args,**kwargs: json.dumps(next(responses)))
    result = agent.run(SimpleNamespace(
        goal="Make a tapered post and an overhanging cap",output=tmp_path/"run",
        blender=blender,source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=2,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "agent_finish_unverified", result
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 2
    assert result["model_turns"] == 2
    assert len(result["timings"]["workers"]) == 3  # seed + two valid batches
