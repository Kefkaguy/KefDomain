from src.implicit_geometry import compile_field, extract_mesh
from src.scene_mesh import TriangleMesh
from src.shape_analysis import section_graph, topology


def test_connected_branching_shape():
    nodes = [
        {"kind": "capsule", "a": [0, 0, -1], "b": [0, 0, .2], "radius": .25},
        {"kind": "capsule", "a": [0, 0, .1], "b": [.8, 0, 1], "radius": .2},
        {"kind": "capsule", "a": [0, 0, .1], "b": [-.8, 0, 1], "radius": .2},
        {"kind": "union", "left": 0, "right": 1},
        {"kind": "union", "left": 3, "right": 2},
    ]
    result = extract_mesh(compile_field(nodes), depth=5)
    mesh = TriangleMesh(result["vertices"], result["triangles"])
    assert mesh.closed_oriented
    assert topology(mesh)["edge_connected_components"]["count"] == 1
    graph = section_graph(mesh, slices=10)
    assert len(graph["nodes"]) == 13
    assert len(graph["branch_candidates"]) == 1
