import math
import random

import pytest

from src.implicit_geometry import AdaptiveField, compile_field, extract_mesh, mesh_field
from src.scene_mesh import TriangleMesh
from src.shape_analysis import contact, section_graph, shape_fit, topology


V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def sphere(center=(0, 0, 0), radius=1):
    return {"kind": "sphere", "center": center, "radius": radius}


def test_continuous_adaptive_bounds_and_cache():
    f = compile_field([sphere()])
    a = AdaptiveField(f, max_samples=128, max_depth=9)
    rng = random.Random(51)
    for _ in range(200):
        p = tuple(rng.uniform(-1.5, 1.5) for _ in range(3))
        r = a.query(p, .03)
        assert abs(r["value"]-f(p)) <= r["error_bound"]+1e-12
        assert r["error_bound"] <= .03
        assert len(a.cache) <= 128
    for boundary in (0., .3125, 1.25):
        left = a.query((boundary-1e-8, .12, .17), .06)["value"]
        right = a.query((boundary+1e-8, .12, .17), .06)["value"]
        assert abs(left-right) < 1e-6


@pytest.mark.parametrize("op,inside,outside", [
    ("union", (-.8, 0, 0), (3, 0, 0)),
    ("intersection", (0, 0, 0), (-1.2, 0, 0)),
    ("difference", (-.8, 0, 0), (.5, 0, 0)),
])
def test_field_booleans_and_closed_extraction(op, inside, outside):
    f = compile_field([sphere((-.5, 0, 0)), sphere((.5, 0, 0)),
                       {"kind": op, "left": 0, "right": 1}])
    assert f(inside) < 0 < f(outside)
    assert f.metric == "implicit_sign_field"
    result = extract_mesh(f, depth=4)
    m = TriangleMesh(result["vertices"], result["triangles"])
    assert m.closed_oriented and m.oriented_volume > 0
    assert m.occupancy(inside, m.nearest(inside)["distance"]) == "inside"
    assert m.occupancy(outside, m.nearest(outside)["distance"]) == "outside"


@pytest.mark.parametrize("node", [
    sphere(), {"kind": "box", "center": [0, 0, 0], "half_extents": [1, .7, .45]},
    {"kind": "capsule", "a": [0, 0, -.8], "b": [.4, 0, .8], "radius": .45},
    {"kind": "cylinder", "a": [0, 0, -.8], "b": [.4, 0, .8], "radius": .45},
    {"kind": "torus", "center": [0, 0, 0], "radius": .9, "tube": .3},
])
def test_primitive_extraction(node):
    f = compile_field([node])
    r = extract_mesh(f, depth=4)
    mesh = TriangleMesh(r["vertices"], r["triangles"])
    assert mesh.closed_oriented
    assert topology(mesh)["noncycle_vertex_links"] == 0
    assert max(abs(f(p)) for p in mesh.vertices) < r["cell_size"]*1.8
    if node["kind"] == "sphere":
        assert mesh.oriented_volume == pytest.approx(4*math.pi/3, rel=.05)


def test_budget_validation_and_mesh_sign():
    with pytest.raises(ValueError):
        compile_field([{"kind": "union", "left": 0, "right": 0}])
    with pytest.raises(ValueError):
        compile_field([sphere(), sphere()])
    with pytest.raises(ValueError):
        extract_mesh(compile_field([sphere()]), max_visits=1)
    with pytest.raises(ValueError):
        mesh_field(TriangleMesh(V, T[:1]))
    f = mesh_field(TriangleMesh(V, T))
    r = AdaptiveField(f).query((.1, .1, .1), .02)
    assert r["value"] < 0 and not r["bound_certified"]
    assert abs(r["value"]+.1) <= r["error_bound"]+1e-9


def test_shape_analysis_and_real_bvh():
    pytest.importorskip("numpy")
    r = extract_mesh(compile_field([sphere()]), depth=4)
    mesh = TriangleMesh(r["vertices"], r["triangles"])
    assert mesh.nearest((0, 0, 0))["distance"] == pytest.approx(1, rel=.02)
    parts = topology(mesh)
    assert parts["edge_connected_components"]["count"] == 1
    assert parts["euler_characteristic_used_mesh"] == 2
    fit = shape_fit(mesh, samples=32)
    assert fit["primitive_candidates"][0]["kind"] == "sphere"
    assert fit["reflection_candidates"][0]["relative_rms"] < .002
    graph = section_graph(mesh, slices=4)
    assert len(graph["nodes"]) == 4 and len(graph["links"]) == 3


def test_contact_gap_crossing_and_budget():
    first = TriangleMesh(V, T)
    other = TriangleMesh([(x+2, y, z) for x, y, z in V], T)
    r = contact(first, other)
    assert r["complete"] and r["surface_gap"] == pytest.approx(1)
    crossing = TriangleMesh([(-.2, .2, .2), (.8, .2, .2), (.2, 1.1, .2)], [(0, 1, 2)])
    assert contact(first, crossing)["status"] == "surface_contact"
    small = contact(first, other, pair_budget=1)
    assert small["pairs_visited"] <= 1
    assert small["lower_bound"] <= 1 <= small["upper_bound"]
    assert small["status"] == "separated_surfaces"


def test_disconnected_and_open_components():
    mesh = TriangleMesh(V+[(x+3, y, z) for x, y, z in V], T+[tuple(i+4 for i in t) for t in T])
    assert topology(mesh)["edge_connected_components"]["count"] == 2
    assert topology(TriangleMesh(V, T[:1]))["boundary_edges"] == 3
