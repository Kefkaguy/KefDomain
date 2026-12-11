import pytest

from src.geometry_contracts import certify_mesh
from src.procedural_mesh import InvalidFace, loft, mesh_payload
from src.scene_mesh import TriangleMesh


def test_loft_is_closed_and_outward():
    vertices, faces = loft([(0,0),(2,0),(2,1),(0,1)], [
        {"center": [0,0,0], "scale": [1,1]},
        {"center": [0,0,1], "scale": [1,1]}])
    triangles = [(f[0], f[i], f[i+1]) for f in faces for i in range(1,len(f)-1)]
    mesh = TriangleMesh(vertices, triangles)
    assert mesh.closed_oriented
    assert mesh.oriented_volume == pytest.approx(2)
    assert certify_mesh(mesh)["status"] == "certified"


def test_loft_and_raw_invalid_faces():
    with pytest.raises(InvalidFace):
        loft([(0,0),(1,1),(0,1),(1,0)], [
            {"center":[0,0,0], "scale":[1,1]}, {"center":[0,0,1], "scale":[1,1]}])
    with pytest.raises(InvalidFace, match="out-of-range"):
        mesh_payload({"vertices":[(0,0,0),(1,0,0),(0,1,0)], "faces":[(0,1,3)]})
