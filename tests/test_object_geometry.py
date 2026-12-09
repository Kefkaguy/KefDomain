import numpy as np
import pytest

from src.object_geometry import fuse_instances, object_coverage, validate_inventory


def fixture():
    y, x = np.mgrid[:8, :12]
    points = np.stack((x, y, 2 + x * .1), axis=-1).astype(float)
    maps = {"points": points, "valid": np.ones((8, 12), bool),
            "rgb": np.full((8, 12, 3), 80, np.uint8),
            "normal": np.broadcast_to([0., 0., -1.], points.shape),
            "normal_valid": np.ones((8, 12), bool)}
    a, b = x < 5, x > 7
    return maps, [{"mask": a, "label": "item A", "shape": "sheet", "score": .95},
                  {"mask": b, "label": "item B", "shape": "sheet", "score": .9},
                  {"mask": a, "label": "duplicate", "shape": "sheet", "score": .8}]


def test_fusion_keeps_instances_and_deduplicates():
    maps, rows = fixture()
    graph, masks = fuse_instances(maps, rows)
    assert masks.shape == (2, 8, 12)
    assert graph["instances"][0]["aliases"] == ["duplicate"]
    assert graph["instances"][0]["valid_points"] == 40
    assert graph["instances"][0]["median_rgb"] == [80, 80, 80]
    assert graph["distinct_high_score_ids"] == ["obj_001", "obj_002"]
    assert graph["instances"][0]["visible_geometry"]["centroid"][0] < (
        graph["instances"][1]["visible_geometry"]["centroid"][0])


def test_invalid_depth_is_not_fabricated():
    maps, rows = fixture()
    maps["valid"][:, :5] = False
    graph, _ = fuse_instances(maps, rows)
    assert graph["instances"][0]["visible_geometry"] is None
    assert graph["instances"][0]["valid_points"] == 0


def test_finish_structure_requires_distinct_named_meshes():
    maps, rows = fixture()
    graph, _ = fuse_instances(maps, rows)
    mesh = {"type": "MESH", "evaluated": {"triangles": 10}}
    assert not object_coverage(graph, {"objects": {"obj_001": mesh}})["minimum_structure_met"]
    assert object_coverage(graph, {"objects": {"obj_001_body": mesh, "obj_002": mesh}})[
        "minimum_structure_met"]


def test_inventory_validation():
    assert len(validate_inventory({"concepts": [{"label": "Chair", "shape": "box"},
                                               {"label": "chair", "shape": "box"}]})) == 1
    with pytest.raises(ValueError):
        validate_inventory({"concepts": []})
