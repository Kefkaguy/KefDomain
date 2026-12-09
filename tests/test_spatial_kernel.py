import math

import pytest

from src.spatial_kernel import MeshSnapshot, cross, deform, mesh_delta, select, transform, unit


@pytest.fixture
def sheet():
    return MeshSnapshot([(0, 0, 0), (2, 0, 0), (1.4, 1, .1), (-.4, .8, 0)],
                        [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)],
                        [(0, 1, 2), (0, 2, 3)], [(0, 1, 2), (0, 2, 3)])


def test_math_and_matrix():
    assert unit((3, 4, 0)) == pytest.approx((.6, .8, 0))
    assert cross((1, 0, 0), (0, 1, 0)) == (0, 0, 1)
    matrix = [(0, -2, 0, 3), (1, 0, 0, -1), (0, 0, .5, 2), (0, 0, 0, 1)]
    assert transform(matrix, (2, 1, 4)) == (1, 1, 4)


def test_shared_vertices_displace_once(sheet):
    result = deform(sheet, [0, 0, 1, 2, 2, 3], mode="directional", amount=.2)
    assert result[0] == pytest.approx((0, 0, .2))
    assert result[2] == pytest.approx((1.4, 1, .3))
    assert sheet.points[0] == (0, 0, 0)
    updated = MeshSnapshot(result, sheet.edges, sheet.faces, sheet.triangles)
    assert mesh_delta(sheet, updated)["max_displacement"] == pytest.approx(.2)
    assert mesh_delta(sheet, updated)["max_edge_strain"] == pytest.approx(0.)


def test_selection_noise_and_distortion(sheet):
    assert select(sheet, ((0, 0, 0), (2, .5, 1))) == (0, 1)
    indices = select(sheet)
    a = deform(sheet, indices, mode="noise", amount=.1, seed=9)
    assert a == deform(sheet, indices[::-1], mode="noise", amount=.1, seed=9)
    assert a != deform(sheet, indices, mode="noise", amount=.1, seed=8)
    with pytest.raises(ValueError, match="displacement limit"):
        deform(sheet, indices, mode="directional", amount=.3, limit=.1)


@pytest.mark.parametrize("mode", ["smooth", "normal", "bend", "taper", "twist"])
def test_modes_are_finite_and_nontrivial_on_irregular_mesh(sheet, mode):
    result = deform(sheet, select(sheet), mode=mode, amount=.3, direction=(1, .2, .8))
    assert result != sheet.points
    assert all(math.isfinite(value) for point in result for value in point)


def test_open_closed_and_scale_aware_geometry(sheet):
    assert sheet.quality()["boundary_edges"] == 4
    assert sheet.quality()["signed_volume"] is None
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    solid = MeshSnapshot(points, edges, faces, faces)
    assert solid.quality()["signed_volume"] == pytest.approx(1 / 6)
    tiny = MeshSnapshot([[x * .001 for x in p] for p in points], edges, faces, faces)
    assert tiny.tolerance == pytest.approx(solid.tolerance / 1000)
    assert tiny.quality()["degenerate_triangles"] == 0
    split = MeshSnapshot([*points, (4, 4, 4)], edges, faces, faces)
    assert split.components() == ((0, 1, 2, 3), (4,))
    assert not mesh_delta(solid, split)["topology_preserved"]
