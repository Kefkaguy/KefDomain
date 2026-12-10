import numpy as np
import pytest

from src.reference_reconstruction import Evidence
from src.reference_surface import visible_surface


def test_visible_surface_respects_depth_discontinuity_and_camera_uvs():
    height, width = 24, 32
    y, x = np.mgrid[:height, :width]
    depth = np.where(x < 16, 2., 5.)
    valid = np.ones((height, width), dtype=bool)
    valid[5:11, 5:11] = False
    points = np.stack((((x + .5) / width - .5) * depth,
                       ((y + .5) / height - .5) * depth, depth), axis=-1)
    k = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]])
    evidence = Evidence(points, valid, np.zeros_like(points), k, {"visible_surface": valid}, {})

    spec = visible_surface(evidence, "reference.png")
    obj = spec["objects"][0]
    relative = np.array(obj["vertices"]) - spec["camera"]["origin"]
    uv = np.array(obj["uv"])
    assert uv[:, 0] == pytest.approx(.5 + relative[:, 0] / relative[:, 1])
    assert uv[:, 1] == pytest.approx(.5 + relative[:, 2] / relative[:, 1])
    assert (np.ptp(relative[:, 1][obj["faces"]], axis=1) == 0).all()
    assert not ((uv[:, 0] > 5 / width) & (uv[:, 0] < 11 / width)
                & (uv[:, 1] > 1 - 11 / height) & (uv[:, 1] < 1 - 5 / height)).any()
