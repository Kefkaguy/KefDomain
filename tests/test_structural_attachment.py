import pytest

from src.construction_plan import ConstructionPlan, measured_contact
from src.scene_mesh import TriangleMesh
from src.spatial_synthesis import attachment_delta, relative_point


def cube(lo,hi):
    x,y,z = lo
    X,Y,Z = hi
    v = [(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
    t = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
         (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return TriangleMesh(v,t)


def rule(child="Arm",parent="Post"):
    return {"child":child,"parent":parent,"anchor":[0,.5,.5],"at":[1,.5,.4],
            "tolerance":.001,"inset":.01}


def task(name,part,**extra):
    return {"id":name,"goal":name,"objects":[part],"strategy":"primitive",**extra}


def proposal(*tasks):
    return {"action":"plan","revision":0,"tasks":list(tasks)}


def test_side_attachment_keeps_selected_height():
    parent = cube((-.2,-.2,0),(.2,.2,5))
    child = cube((0,-.1,-.1),(1,.1,.1))
    shift = attachment_delta(child.vertices,parent,rule())
    assert shift == pytest.approx((.19,0,2))
    moved = [tuple(a+b for a,b in zip(p,shift)) for p in child.vertices]
    assert relative_point(moved,[0,.5,.5]) == pytest.approx((.19,0,2))
    assert attachment_delta(moved,parent,rule()) == pytest.approx((0,0,0))


def test_attachment_orders_parent_before_child():
    p = ConstructionPlan(proposal(task("arm","Arm",attachment=[rule()]),task("post","Post")),0)
    assert [t["id"] for t in p.tasks] == ["post","arm"]
    assert p.tasks[1]["attachment"] == [rule()]


def test_mixed_placement_rejected():
    with pytest.raises(ValueError,match="one automatic placement"):
        ConstructionPlan(proposal(task("post","Post"),task("arm","Arm",attachment=[rule()],
            support=[{"upper":"Arm","lower":"Post","tolerance":.01,"max_overlap":0}])),0)


def test_required_blueprint_cannot_omit_new_objects():
    with pytest.raises(ValueError,match="build"):
        ConstructionPlan(proposal(task("post","Post")),0,require_blueprints=True)
    with pytest.raises(ValueError,match="create every new"):
        ConstructionPlan(proposal(task("post","Post",build=[])),0,require_blueprints=True)
    p = ConstructionPlan(proposal(task("post","Post",build=[{"op":"create",
        "params":{"id":"Post","kind":"box"}}])),0,require_blueprints=True)
    assert p.automatic_proposal(0,set())["operations"][0]["params"]["id"] == "Post"


def test_unknown_contact_gets_computational_retry():
    class World:
        def __init__(self):
            self.calls = []
        def contact(self,a,b,*,pair_budget,tolerance):
            self.calls.append(pair_budget)
            return {"status":"unknown" if pair_budget < 250000 else "surface_contact"}
    world = World()
    assert measured_contact(world,"a","b",.001)["status"] == "surface_contact"
    assert world.calls == [4000,250000]
