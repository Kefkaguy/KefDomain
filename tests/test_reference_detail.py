import numpy as np

from src.reference_detail import _edge_paths, facet_points, relief_mesh, thin_mask
from src.spatial_kernel import MeshSnapshot


def test_centerline_keeps_multiple_visible_forks():
    mask = np.zeros((31, 31), dtype=bool)
    mask[6:26, 13:18] = True
    mask[4:9, 5:26] = True
    skeleton = thin_mask(mask)
    paths = list(_edge_paths(skeleton))
    endpoints = [path[0] for path in paths] + [path[-1] for path in paths]
    assert any(y >= 22 for y, _ in endpoints)
    assert any(x < 9 for _, x in endpoints)
    assert any(x > 21 for _, x in endpoints)


def test_curved_relief_has_closed_positive_volume():
    y, x = np.mgrid[-1:1:.1, -1:1:.1]
    z = .6 - .20 * (x * x + y * y)
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    vertices, faces = relief_mesh(points, points.min(axis=0), points.max(axis=0))
    edges = {tuple(sorted((a, b))) for face in faces for a, b in zip(face, [*face[1:], face[0]], strict=True)}
    triangles = [triangle for face in faces for triangle in
                 ([face] if len(face) == 3 else [[face[0], face[1], face[2]], [face[0], face[2], face[3]]])]
    quality = MeshSnapshot(vertices, edges, faces, triangles).quality()
    assert quality["closed_oriented"] and quality["signed_volume"] > 0
    assert vertices[0, 2] > vertices[160, 2]


def test_facets_use_visible_extrema_and_make_room_for_hidden_depth():
    y, x = np.mgrid[-1:1:.1, -1:1:.1]
    front = np.column_stack((x.ravel(), y.ravel(), (x * y).ravel()))
    low, high = np.array([-1, -1, 0]), np.array([1, 1, 2])
    fitted = facet_points(front, low, high)
    assert len(fitted) <= 34
    assert np.ptp(fitted, axis=0).min() > 1
