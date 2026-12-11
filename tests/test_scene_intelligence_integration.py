import pytest

from src.scene_tools import SpatialTools
from src.scene_world import SceneWorld

V = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
T = [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]


def test_world_semantics_and_unchanged_import(tmp_path):
    with SceneWorld(tmp_path / "scene.db") as world:
        a = world.put_mesh("Body", V, T)["id"]
        b = world.put_mesh("Part", V, T)["id"]
        tools = SpatialTools(world)
        tools.intelligence.remember(subject=b, predicate="part_of", target=a,
                                    subject_revision=1, target_revision=1)
        assert world.put_mesh("Body", V, T, object_id=a)["revision"] == 1
        assert tools.call("dependencies", {"object_id": a})["affected"] == [b]
        world.put_mesh("Body", [(x+1,y,z) for x,y,z in V], T, object_id=a)
        assert tools.call("dependencies", {"object_id": a})["affected"] == []
        assert tools.call("knowledge", {"object_id": a, "include_stale": True})["items"][0]["status"] == "stale_revision"
        assert len(tools.call("scene_graph", {})["measured_edges"]) == 1
        with pytest.raises(ValueError, match="Unknown spatial tool"):
            tools.call("remember", {"subject": b})


def test_skeleton_tool_pagination(tmp_path):
    pytest.importorskip("skimage")
    pytest.importorskip("scipy")
    from src.implicit_geometry import compile_field, extract_mesh

    geo = extract_mesh(compile_field([{"kind":"capsule","a":[0,0,-1],"b":[0,0,1],"radius":.25}]), depth=5)
    with SceneWorld(tmp_path / "scene.db") as world:
        ident = world.put_mesh("Capsule", geo["vertices"], geo["triangles"])["id"]
        report = SpatialTools(world).call("skeleton", {"object_id": ident, "limit": 5})
        assert report["revision"] == 1
        assert len(report["nodes"]) == 5 and report["truncated"]
        assert len(report["endpoints"]) == 2
