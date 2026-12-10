import numpy as np
import pytest

from src.reference_reconstruction import (
    Evidence,
    attachment,
    extend_surface_region,
    fit_sphere,
    reconstruct,
    split_diagonal_corners,
    surface_alignment,
)
from src.reference_volume import crown_volume
from src.spatial_kernel import MeshSnapshot


def test_sphere_fit_with_outliers_and_flat_evidence():
    rng = np.random.default_rng(19)
    normals = rng.normal(size=(2400, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:, 2] = -abs(normals[:, 2])
    points = normals * 1.7 + [1, -.5, 8]
    points[:90, 2] += .8
    center, radius, fit = fit_sphere(points)
    assert center == pytest.approx([1, -.5, 8], abs=.025)
    assert radius == pytest.approx(1.7, abs=.025)
    assert fit["median_radial_error_over_radius"] < .01
    points[:, 2] = 8
    with pytest.raises(ValueError, match="depth variation"):
        fit_sphere(points)


def test_scene_spec_projects_region_hole_and_reports_missing_tree_depth():
    y, x = np.mgrid[:100, :100]
    rays = np.stack(((x + .5) / 100 - .5, (y + .5) / 100 - .5, np.ones_like(x)), axis=-1)
    a = np.sum(rays * rays, axis=-1)
    valid = 25 - 24 * a >= 0
    depth = (5 - np.sqrt(np.maximum(0, 25 - 24 * a))) / a
    points = depth[..., None] * rays
    ring = (abs(x - 50) < 11) & (abs(y - 50) < 11) & ((abs(x - 50) > 3) | (abs(y - 50) > 3))
    tree = (abs(x - 84) < 3) & (abs(y - 14) < 3)
    rgb = np.broadcast_to([30, 90, 170], rays.shape)
    k = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])
    evidence = Evidence(points, valid, rgb, k, {"base": valid, "ring": ring, "tree": tree}, {})
    spec = reconstruct(evidence, "base", ["ring"], ["tree"])
    assert spec["fit"]["radius_cv"] == pytest.approx(1)
    assert "tree" in spec["skipped"]
    patch = spec["objects"][1]
    vertices = np.array(patch["vertices"])
    top, bottom = np.split(np.linalg.norm(vertices, axis=1), 2)
    lo, hi = patch["relief_range_over_radius"]
    assert [top.min(), top.max()] == pytest.approx([1 + lo, 1 + hi])
    assert bottom == pytest.approx(np.full(patch["surface_vertices"], .993))
    edges = {}
    for face in patch["faces"]:
        for a, b in zip(face, [*face[1:], face[0]], strict=True):
            pair = tuple(sorted((a, b)))
            edges[pair] = edges.get(pair, 0) + 1
    assert set(edges.values()) == {2}
    assert np.linalg.norm(vertices[:, [0, 2]], axis=1).min() > .08
    assert patch["projected_cell_fraction"] == 1


def test_attachment_uses_raised_support_and_its_normal():
    x, elevation = np.meshgrid(np.linspace(-.06, .06, 11), np.linspace(.05, .25, 11))
    points = np.stack((x, np.zeros_like(x), -(1 + elevation)), axis=-1).reshape(-1, 3)
    camera = {"origin_cv": [0, 0, -5], "base_id": "base",
              "intrinsics": np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])}
    mask = np.ones((10, 10), dtype=bool)
    fitted = attachment(points, camera, mask, [("land", 1.05, mask)])
    assert fitted["support_id"] == "land"
    assert fitted["location"] == pytest.approx([0, -1.05, 0])
    assert fitted["up"] == pytest.approx([0, -1, 0])
    assert fitted["height"] == pytest.approx(.20)


def test_crown_is_closed_outward_and_projects_to_mask_profile():
    y, x = np.mgrid[:64, :64]
    mask = ((x - 31) / 7) ** 2 + ((y - 29) / 14) ** 2 <= 1
    camera = {"origin_cv": np.array([0, 0, -5]),
              "intrinsics": np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])}
    vertices, faces = crown_volume(mask, camera, np.full(mask.shape, 4.), mask, [0, .9, -1])
    edges = {tuple(sorted((a, b))) for a, b, c in faces for a, b in ((a, b), (b, c), (c, a))}
    stats = MeshSnapshot(vertices, edges, faces, faces).quality()
    assert stats["closed_oriented"]
    assert stats["signed_volume"] > 0
    u = ((vertices[:, 0] / (vertices[:, 2] + 5)) + .5) * 64
    assert [u.min(), u.max()] == pytest.approx([24, 39], abs=1.5)


def test_role_check_distinguishes_wide_shallow_regions_from_compact_props():
    mask = np.ones((12, 12), dtype=bool)
    y, x = np.mgrid[-.4:.41:.08, -.4:.41:.08]
    directions = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    center = np.array([0., 0., 5.])
    surface = directions * 1.035 + center
    assert surface_alignment(surface, mask, mask, center, 1)["surface_like"]
    assert not surface_alignment(surface + [0, 0, .16], mask, mask, center, 1)["surface_like"]


def test_surface_completion_recovers_matching_color_at_shell_depth_only():
    shape = (24, 32)
    rgb = np.broadcast_to([25, 120, 170], (*shape, 3)).copy()
    seed = np.zeros(shape, dtype=bool)
    seed[2:14, 2:10] = True
    rgb[seed] = [145, 45, 50]
    rgb[3:13, 13:21] = [90, 28, 32]
    rgb[13:23, 20:30] = [90, 28, 32]
    points = np.broadcast_to([0., 0., 4.03], (*shape, 3)).copy()
    points[13:23, 20:30, 2] = 5.
    valid = np.ones(shape, dtype=bool)
    evidence = Evidence(points, valid, rgb, np.eye(3), {}, {})
    result = extend_surface_region(evidence, seed, ~seed, np.array([0., 0., 3.]), 1.)
    assert result[3:13, 13:21].all()
    assert not result[13:23, 20:30].any()
    assert result.sum() == seed.sum() + 80


def test_grid_cells_touching_at_a_corner_have_distinct_shell_vertices():
    use = np.eye(2, dtype=bool)
    faces = np.array([[0, 1, 2, 3], [2, 4, 5, 6]])
    split, duplicates = split_diagonal_corners(use, faces)
    assert duplicates.tolist() == [2]
    assert not set(split[0]) & set(split[1])
