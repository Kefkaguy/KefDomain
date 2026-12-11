"""Planning references are compiled before construction, not retried blindly."""
import pytest

from src.construction_plan import ConstructionPlan


def task(name,part,**extra):
    return {"id":name,"goal":name,"objects":[part],"strategy":"primitive",**extra}


def plan(*tasks):
    return ConstructionPlan({"action":"plan","revision":0,"tasks":list(tasks)},0)


def test_forward_contact_is_deferred_and_preserved():
    rel = {"objects":["A","B"],"tolerance":.01}
    p = plan(task("a","A",contact=[rel]),task("b","B"))
    assert not p.tasks[0].get("contact")
    assert p.tasks[1]["contact"] == [rel]
    assert p.relationship_moves[0]["to"] == "b"


def test_shallow_extent_ratio_is_legal():
    p = plan(task("a","A",alignment=[{"object":"A","axis":2,"min_ratio":.3}]))
    assert p.tasks[0]["alignment"][0]["min_ratio"] == .3


def test_support_is_compiled_to_upper_task_and_orders_lower_first():
    rule = {"upper":"A","lower":"B","tolerance":.01,"max_overlap":0}
    p = plan(task("a","A"),task("b","B",support=[rule]))
    assert [t["id"] for t in p.tasks] == ["b","a"]
    assert p.tasks[1]["support"] == [rule]
    assert not p.tasks[0].get("support")


def test_unknown_contact_is_not_dropped():
    with pytest.raises(ValueError,match="unknown=.*Missing"):
        plan(task("a","A",contact=[{"objects":["A","Missing"],"tolerance":.01}]))


def test_conflicting_support_and_explicit_dependency_is_rejected():
    rule = {"upper":"A","lower":"B","tolerance":.01,"max_overlap":0}
    with pytest.raises(ValueError,match="cycle"):
        plan(task("a","A",support=[rule]),task("b","B",after=["a"]))


def test_duplicate_contact_is_deduplicated_without_weakening_tolerance():
    rel = {"objects":["A","B"],"tolerance":.01}
    strict = {"objects":["A","B"],"tolerance":.001}
    p = plan(task("a","A",contact=[rel]),task("b","B",contact=[rel,strict]))
    assert p.tasks[1]["contact"] == [rel,strict]

def test_unique_task_alias_and_case_match_are_resolved():
    rel = {"objects":["base","COLUMN"],"tolerance":.01}
    p = plan(task("base","Foundation",contact=[rel]),task("post","Column"))
    assert p.tasks[1]["contact"] == [{"objects":["Foundation","Column"],"tolerance":.01}]
    assert sum(r["kind"] == "endpoint_alias" for r in p.relationship_moves) == 2


def test_ambiguous_task_alias_is_rejected():
    base = task("base","A")
    base["objects"].append("B")
    with pytest.raises(ValueError,match="unknown=.*base"):
        plan(base,task("post","C",contact=[{"objects":["base","C"],"tolerance":.01}]))
