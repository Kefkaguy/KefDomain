from src.geometry_contracts import certify_mesh
from src.scene_mesh import TriangleMesh
from src.scene_world import SceneWorld


def test_disjoint_aabbs_do_not_exhaust_exact_pair_budget():
    vertices, triangles = [], []
    for i in range(400):
        base = len(vertices)
        vertices.extend([(i*3, 0, 0), (i*3+1, 0, 0), (i*3, 1, 0)])
        triangles.append((base, base+1, base+2))
    result = certify_mesh(TriangleMesh(vertices, triangles), "surface", pair_budget=1)
    assert result["status"] == "certified"
    assert result["pairs_visited"] == 0


def test_certificate_cache_is_revision_safe_and_immutable():
    v = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
    t = [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
    with SceneWorld(":memory:") as world:
        ident = world.put_mesh("Solid", v, t)["id"]
        report = world.certify(ident)
        report["status"] = "mutated"
        assert world.certify(ident)["status"] == "certified"
        world.put_mesh("Solid", v, t[:3], object_id=ident)
        assert world.certify(ident)["status"] == "invalid"
