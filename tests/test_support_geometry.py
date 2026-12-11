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
