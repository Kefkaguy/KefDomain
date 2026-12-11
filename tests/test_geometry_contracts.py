"""Adversarial geometry fixtures for exact solid/surface certification."""


import pytest

from src.construction_plan import ConstructionPlan
from src.geometry_contracts import _in_shared_simplex, _intersection_points, certify_mesh
from src.scene_mesh import TriangleMesh
from src.scene_tools import SpatialTools
from src.scene_world import SceneWorld

V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def test_closed_solid_can_be_certified_and_budget_exhaustion_is_unknown():
    mesh = TriangleMesh(V, T)
    result = certify_mesh(mesh)
    assert result["solid_validity_certified"] and result["self_intersection_certified_absent"]
    assert result["pairs_visited"] == 6
    short = certify_mesh(mesh, pair_budget=5)
    assert short["status"] == "unresolved" and not short["solid_validity_certified"]
    with SceneWorld(":memory:") as world:
        ident = world.put_mesh("Solid", V, T)["id"]
        assert world.inspect(ident)["solid_validity_status"] == "not_checked"
        assert SpatialTools(world).call("inspect_object", {"object_id": ident, "certify": True})[
            "solid_validity_certified"]


@pytest.mark.parametrize("vertices,triangles,reason", [
    (V, T[:3], "Open boundary"),
    (V, [(a, c, b) for a, b, c in T], "Nonpositive"),
    (V, [(0, 1, 2), *T[1:]], "Inconsistent"),
    ([*V, (2, 2, 2)], T, "Unused"),
    ([*V, *((x + 3, y, z) for x, y, z in V)],
     [*T, *((a + 4, b + 4, c + 4) for a, b, c in T)], "one edge-connected"),
    ([*V, (-1, 0, 0), (0, -1, 0), (0, 0, -1)],
     [*T, (0, 5, 4), (0, 4, 6), (0, 6, 5), (4, 5, 6)], "vertex links"),
])
def test_solid_rejects_incomplete_or_singular_topology(vertices, triangles, reason):
    report = certify_mesh(TriangleMesh(vertices, triangles))
    assert report["status"] == "invalid"
    assert any(reason in failure for failure in report["failures"])


def test_surface_contract_allows_open_manifold_sheets():
    mesh = TriangleMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                        [(0, 1, 2), (0, 2, 3)])
    assert certify_mesh(mesh, "solid")["status"] == "invalid"
    result = certify_mesh(mesh, "surface")
    assert result["surface_validity_certified"] and not result["solid_validity_certified"]
    task = {"id": "sheet", "goal": "Make cloth", "objects": ["Cloth"], "strategy": "mesh",
            "geometry": [{"object": "Cloth", "kind": "surface"}]}
    assert ConstructionPlan({"action": "plan", "revision": 0, "tasks": [task]}, 0).contracts == {
        "Cloth": "surface",
    }


def test_legacy_plan_defaults_to_solid_without_closed_list():
    task = {"id": "land", "goal": "Build a peninsula", "objects": ["Peninsula"], "strategy": "mesh"}
    plan = ConstructionPlan({"action": "plan", "revision": 0, "tasks": [task]}, 0)
    assert plan.contracts == {"Peninsula": "solid"}
    with SceneWorld(":memory:") as world:
        world.put_mesh("Peninsula", V, T[:3])
        scene = {"Peninsula": {"evaluated": {"triangles": 3, "degenerate_triangles": 0,
                                             "nonmanifold_edges": 0}, "materials": []}}
        checked = plan.verify({"action": "verify", "revision": 0, "task": "land"}, 0, scene, world)
        assert checked["status"] == "rejected" and plan.completed == {}
        assert checked["diagnostics"]["Peninsula"]["topology"]["boundary_edges"] == 3


@pytest.mark.parametrize("second,shared,valid", [
    ([(0, 0, 0), (1, 0, 0), (0, -1, 0)], [(0, 0, 0), (1, 0, 0)], True),
    ([(0, 0, 0), (1, 0, 0), (.2, .2, 0)], [(0, 0, 0), (1, 0, 0)], False),
    ([(.2, .2, -1), (.2, .2, 1), (.8, .2, 0)], [], False),
    ([(0, 0, 0), (-1, 0, 0), (0, -1, 0)], [(0, 0, 0)], True),
    ([(.1, .1, 0), (.2, .1, 0), (.1, .2, 0)], [], False),
    ([(0, 0, 0), (.2, .2, -1), (.2, .2, 1)], [(0, 0, 0)], False),
])
def test_exact_triangle_intersections_include_shared_topology_and_coplanar_overlap(second, shared, valid):
    from fractions import Fraction

    def rational(rows):
        return [tuple(Fraction(v) for v in row) for row in rows]
    first = rational([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    points = _intersection_points(first, rational(second))
    assert points
    assert all(_in_shared_simplex(p, rational(shared)) for p in points) == valid


def test_overlapping_triangles_with_shared_edge_are_invalid():
    # Surface edge incidence and vertex links alone cannot detect this coplanar overlap.
    mesh = TriangleMesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (.2, .2, 0)],
                        [(0, 1, 2), (1, 0, 3)])
    result = certify_mesh(mesh, "surface")
    assert result["status"] == "invalid"
    assert result["intersection_triangles"] == [0, 1]


def test_closed_positive_volume_self_intersecting_mesh_is_rejected():
    vertices = [(2, 2, .3), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    triangles = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    mesh = TriangleMesh(vertices, triangles)
    assert mesh.closed_oriented and mesh.oriented_volume > 0
    report = certify_mesh(mesh)
    assert report["status"] == "invalid"
    assert not report["solid_validity_certified"]
    assert not report["self_intersection_certified_absent"]

    # Broad-phase traversal may discover a different invalid pair first.
    # Verify the reported witness, not its incidental position in the search.
    from fractions import Fraction

    exact = [tuple(Fraction(v) for v in point) for point in vertices]

    def invalid_pair(i, j):
        first = [exact[k] for k in triangles[i]]
        second = [exact[k] for k in triangles[j]]
        shared = [exact[k] for k in sorted(set(triangles[i]) & set(triangles[j]))]
        points = _intersection_points(first, second)
        return any(not _in_shared_simplex(point, shared) for point in points)

    i, j = report["intersection_triangles"]
    assert 0 <= i < j < len(triangles)
    assert invalid_pair(i, j)
    # Both the historical witness and the sweep's witness are genuine defects.
    assert invalid_pair(5, 6)
    assert invalid_pair(5, 9)


def test_workspace_distinguishes_legacy_intermediate_and_hash_bound_milestones(tmp_path):
    import json

    from scripts.scene_space_server import workspace_state

    (tmp_path / "accepted.json").write_text(json.dumps({"revision": 2, "checkpoint_sha256": "current"}))
    with SceneWorld(":memory:") as world:
        assert workspace_state(world, tmp_path)["geometry_state"] == "intermediate_unverified"
        (tmp_path / "milestones.json").write_text(json.dumps({
            "checkpoint_sha256": "old", "state": "milestones_verified",
        }))
        assert workspace_state(world, tmp_path)["geometry_state"] == "intermediate_unverified"
        (tmp_path / "milestones.json").write_text(json.dumps({
            "checkpoint_sha256": "current", "state": "milestones_verified",
        }))
        assert workspace_state(world, tmp_path)["geometry_state"] == "milestones_verified"


def test_random_triangle_pairs_agree_with_independent_distance_oracle():
    import random
    from fractions import Fraction

    from src.shape_analysis import _triangle_gap

    rng = random.Random(193)
    intersections = 0
    for _ in range(200):
        first = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(3)]
        second = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(3)]
        a = [tuple(Fraction(v) for v in point) for point in first]
        b = [tuple(Fraction(v) for v in point) for point in second]
        found = bool(_intersection_points(a, b))
        gap = _triangle_gap(first, second)
        assert found == (gap < 1e-10)
        intersections += found
    assert 20 < intersections < 180


def test_reported_terrain_mesh_is_rejected_with_exact_topology_counts():
    import json
    from pathlib import Path

    geometry = json.loads((Path(__file__).parent / "fixtures/nonmanifold_terrain.json").read_text())
    report = certify_mesh(TriangleMesh(**geometry))
    assert report["status"] == "invalid" and not report["solid_validity_certified"]
    assert {name: report["topology"][name] for name in (
        "boundary_edges", "nonmanifold_edges", "noncycle_vertex_links", "unused_vertices"
    )} == {"boundary_edges": 6, "nonmanifold_edges": 4, "noncycle_vertex_links": 9, "unused_vertices": 2}
