"""Strong operation formats and conservative normalization."""
import json
import pytest
from src.spatial_registry import decision, prompt_catalog
from src.procedural_mesh import InvalidFace, mesh_payload


def op(name,params):
    return {"op":name,"params":params}


def compile_op(name, params):
    return decision(json.dumps({"action":"execute","revision":0,"reason":"fixture",
                                "operations":[op(name,params)]}),0)["operations"][0]


def loft_params():
    return {"id":"Part","profile":[[-1,-1],[1,-1],[1,1],[-1,1]],
            "sections":[{"center":[0,0,0],"scale":[1,1]},
                        {"center":[0,0,4],"scale":[.7,.7]}]}


def test_typed_formats_lower_to_compatible_worker_operations():
    for name,p in (
        ("loft_mesh",loft_params()),
        ("sweep_mesh",{"id":"Part","path":[[0,0,0],[0,0,4]],"radii":[1,.7],"sides":8}),
        ("raw_mesh",{"id":"Part","vertices":[[0,0,0],[1,0,0],[0,1,0]],"faces":[[0,1,2]]}),
    ):
        step = compile_op(name,p)
        assert step["op"] == "mesh"
        assert mesh_payload(step["params"]) == mesh_payload(p)
        replace = dict(p)
        replace["target"] = replace.pop("id")
        assert compile_op("replace_"+name,replace)["op"] == "replace_mesh"


def test_lossless_loft_normalization_and_alias_equivalence():
    p = loft_params()
    legacy = loft_params()
    legacy["profile"].append(legacy["profile"][0])
    legacy["sections"][0]["scale"] = [1,1,1]
    legacy["sections"][1]["scale"] = .7
    legacy["vertices"] = []
    legacy["faces"] = []
    assert compile_op("mesh",legacy) == compile_op("loft_mesh",p)


def test_incompatible_real_geometry_and_nonunit_z_scale_rejected():
    p = loft_params()
    with pytest.raises(InvalidFace,match="incompatible"):
        compile_op("loft_mesh",{**p,"path":[[0,0,0],[0,0,1]]})
    p["sections"][0]["scale"] = [1,1,2]
    with pytest.raises(ValueError,match="expected 2..2, got 3"):
        compile_op("loft_mesh",p)


def test_missing_geometry_is_not_invented():
    with pytest.raises(InvalidFace,match="missing"):
        compile_op("sweep_mesh",{"id":"Part","path":[[0,0,0],[0,0,1]]})


def test_catalog_offers_distinct_formats_not_legacy_catchall():
    prompt = prompt_catalog()
    assert "\ncreate_loft(" in prompt and "\ncreate_sweep(" in prompt and "\ncreate_raw_mesh(" in prompt
    assert "\nmesh(" not in prompt and "\nreplace_mesh(" not in prompt


def test_uniform_scale_zero_z_profile_and_uniform_radius_shorthand():
    p = loft_params()
    p["profile"] = [[x,y,0] for x,y in p["profile"]]
    p["sections"][1]["scale"] = [.7,.7,.7]
    p["sides"] = 4
    assert compile_op("loft_mesh",p) == compile_op("loft_mesh",loft_params())
    step = compile_op("sweep_mesh",{"id":"Part","path":[[0,0,0],[0,0,4]],"radii":.5})
    assert step["params"]["radii"] == [.5,.5]


def test_parallel_branch_operation_names_remain_compatible():
    from src.construction_plan import MODEL_BLUEPRINT_PLAN
    from src.spatial_registry import catalog
    assert compile_op("create_loft",loft_params()) == compile_op("loft_mesh",loft_params())
    for name,required in (("create_loft",{"id","profile","sections"}),
                          ("create_sweep",{"id","path","radii"}),
                          ("create_raw_mesh",{"id","vertices","faces"})):
        assert set(catalog()[name]["parameters"]["required"]) == required
    ops = MODEL_BLUEPRINT_PLAN["properties"]["tasks"]["items"]["properties"]["build"]["items"]["properties"]["op"]["enum"]
    assert {"create_loft","create_sweep","create_raw_mesh"} <= set(ops)
    assert not {"mesh","replace_mesh","loft_mesh","sweep_mesh","raw_mesh"} & set(ops)
