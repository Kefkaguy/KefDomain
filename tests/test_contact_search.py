import pytest

from src.scene_mesh import TriangleMesh
from src.scene_world import SceneWorld
from src.shape_analysis import contact


def strip(z):
    vertices = []
    triangles = []
    for i in range(100):
        k = len(vertices)
        vertices.extend([(i*3,0,z),(i*3+1,0,z),(i*3,1,z)])
        triangles.append((k,k+1,k+2))
    return vertices,triangles


def test_symmetric_bounded_contact_finds_late_intersection():
    v,t = strip(0)
    a = TriangleMesh(v,t)
    b = TriangleMesh([(297.2,.2,-1),(297.2,.2,1),(297.8,.2,0)],[(0,1,2)])
    first = contact(a,b,pair_budget=10)
    reverse = contact(b,a,pair_budget=10)
    assert first == reverse
    assert first["status"] == "surface_contact"
    assert first["pairs_visited"] <= 10


def test_revision_cache_symmetry_and_isolation(tmp_path):
    v,t = strip(0)
    with SceneWorld(tmp_path/"scene.db") as w:
        w.put_mesh("A",v,t,object_id="a")
        w.put_mesh("B",[(x,y,z+1) for x,y,z in v],t,object_id="b")
        result = w.contact("a","b")
        assert result["surface_gap"] == pytest.approx(1)
        result["upper_bound"] = 999
        assert w.contact("b","a")["upper_bound"] == pytest.approx(1)
        assert len(w.contacts) == 1
        w.put_mesh("B",[(x,y,z+2) for x,y,z in v],t,object_id="b")
        assert w.contact("a","b")["surface_gap"] == pytest.approx(2)
