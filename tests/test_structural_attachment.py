import pytest

from src.construction_plan import ConstructionPlan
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
    p = ConstructionPlan(proposal(task("arm","Arm",surface_attachment=[rule()]),task("post","Post")),0)
    assert [t["id"] for t in p.tasks] == ["post","arm"]
    assert p.tasks[1]["surface_attachment"] == [rule()]


def test_mixed_placement_rejected():
    with pytest.raises(ValueError,match="structural attachment or resting support"):
        ConstructionPlan(proposal(task("post","Post"),task("arm","Arm",surface_attachment=[rule()],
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
    from src.scene_world import SceneWorld
    assert SceneWorld.verified_contact(world,"a","b",tolerance=.001)["status"] == "surface_contact"
    assert world.calls == [4000,16000,64000,250000]


def test_automatic_blueprint_side_attachments_in_blender(monkeypatch,tmp_path):
    import json
    import os
    from types import SimpleNamespace
    from scripts import run_scene_world_agent as agent
    from src.scene_world import SceneWorld

    if not os.getenv("KEFDOMAIN_BLENDER"):
        pytest.skip("Requires Blender")
    def build(part,scale,rgba):
        return [{"op":"create","params":{"id":part,"kind":"box",
                 "scale":scale,"rgba":rgba}}]
    a = rule("ArmA")
    b = {**rule("ArmB"),"at":[0,.5,.7],"anchor":[1,.5,.5]}
    tasks = [
        task("post","Post",build=build("Post",[.4,.4,5],[.4,.2,.1,1])),
        task("arm_a","ArmA",build=build("ArmA",[1,.2,.2],[.3,.2,.1,1]),surface_attachment=[a]),
        task("arm_b","ArmB",build=build("ArmB",[1,.2,.2],[.3,.2,.1,1]),surface_attachment=[b]),
    ]
    calls = []
    def request(*args,**kwargs):
        calls.append(kwargs)
        return json.dumps(proposal(*tasks))
    monkeypatch.setattr(agent,"request_model",request)
    output = tmp_path/"run"
    result = agent.run(SimpleNamespace(
        goal="Create a post and two side-mounted arms",output=output,
        blender=os.environ["KEFDOMAIN_BLENDER"],source=None,reference=None,vision=False,
        endpoint="http://127.0.0.1:8080/v1/chat/completions",model=None,server_exe=None,
        server_model=None,moge_python=None,sam_python=None,turns=1,seconds=120,
        worker_seconds=30,worker_calls=8))
    assert result["status"] == "agent_finish_unverified"
    assert result["geometry_state"] == "milestones_verified"
    assert result["accepted_revision"] == 3
    assert result["model_turns"] == len(calls) == 1
    assert result["automatic_blueprint_accepted"] == ["arm_a","arm_b","post"]
    with SceneWorld(output/"scene-space.sqlite3") as w:
        ids = {o["metadata"].get("native_id",o["name"]):o["id"] for o in w.objects()}
        parent_lo,parent_hi = w.inspect(ids["Post"])["bounds"]
        for name,fraction in (("ArmA",.4),("ArmB",.7)):
            z = parent_lo[2]+fraction*(parent_hi[2]-parent_lo[2])
            lo,hi = w.inspect(ids[name])["bounds"]
            assert (lo[2]+hi[2])/2 == pytest.approx(z,abs=1e-5)
            assert w.contact(ids[name],ids["Post"])["status"] == "surface_contact"
