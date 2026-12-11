import pytest

from src.procedural_mesh import sweep, loft
from src.scene_mesh import TriangleMesh
from src.geometry_contracts import certify_mesh
from src.spatial_synthesis import support_offset, top_at


def test_placement_uses_local_surface_not_global_bounds():
    v = [(0,0,0),(2,0,0),(2,2,2),(0,2,2)]
    t = [(0,1,2),(0,2,3)]
    assert top_at(1,.5,v,t) == pytest.approx(.5)
    assert top_at(3,3,v,t) is None
    assert support_offset([(1,.5,5)],v,t) == pytest.approx(-4.5)
    with pytest.raises(ValueError,match="No supporting"):
        support_offset([(3,3,5)],v,t)


def test_closed_straight_tapered_sweep():
    v,f = sweep([(0,0,0),(0,0,2)], [.4,.2], 6)
    tris = [(p[0],p[i],p[i+1]) for p in f for i in range(1,len(p)-1)]
    m = TriangleMesh(v,tris)
    assert m.closed_oriented and m.oriented_volume > 0
    assert certify_mesh(m)["status"] == "certified"


def test_descending_loft_has_same_geometry():
    p = [(0,0),(1,0),(1,1),(0,1)]
    s = [{"center":[0,0,0],"scale":[1,1]},{"center":[0,0,2],"scale":[.5,.5]}]
    assert loft(p,s) == loft(p,list(reversed(s)))
