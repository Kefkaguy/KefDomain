import numpy as np

from src.reference_reconstruction import Evidence
from src.reference_scene import scene_masks, volume_points


def test_scene_keeps_detached_foreground_and_ignores_background_mask():
    valid = np.zeros((40, 40), dtype=bool)
    valid[16:39, 3:36] = True
    cloud = np.zeros_like(valid)
    cloud[1:10, 20:32] = True
    valid |= cloud
    partial = np.zeros_like(valid)
    partial[4:8, 23:30] = True
    ground = valid & ~cloud
    evidence = Evidence(np.ones((40, 40, 3)), valid, np.zeros((40, 40, 3), dtype=np.uint8), np.eye(3),
                        {"sky": ~valid, "cloud": partial, "ground": ground}, {})
    graph = {"instances": [{"id": key, "label": key, "mask_pixels": mask.sum(),
                            "valid_fraction": (valid & mask).sum() / mask.sum()}
                           for key, mask in evidence.masks.items()]}
    masks, names = scene_masks(evidence, graph)
    assert "sky" not in masks
    cloud_key = next(key for key, name in names.items() if name == "cloud")
    assert np.array_equal(masks[cloud_key], cloud)
    assert np.array_equal(masks["ground"], ground)


def test_planar_volume_adds_depth_along_measured_normal():
    y, x = np.mgrid[-1:1:.1, -1:1:.1]
    points = np.column_stack((x.ravel(), y.ravel(), 4 + .2 * x.ravel()))
    volume, center, thickness = volume_points(points, 1)
    assert thickness > 0
    assert np.allclose(volume[:len(points)] + center, points)
    normal = np.array([-.2, 0, 1])
    assert ((volume[len(points):] - volume[:len(points)]) @ normal > 0).all()
