import numpy as np
import pytest

from src.reference_reconstruction import Evidence
from src.reference_solids import SolidFrame, refine_bounds, solids_spec, validate_plan
from src.spatial_kernel import MeshSnapshot


def fixture():
    y, x = np.mgrid[:80, :80]
    p = np.stack((((x + .5) / 80 - .5) * 3, ((y + .5) / 80 - .5) * 3,
                  np.full_like(x, 3)), axis=-1)
    valid = (np.abs(p[..., :2]) < 1).all(axis=-1)
    evidence = Evidence(p, valid, np.full_like(p, 150),
                        np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]]), {}, {})
    frame = SolidFrame(np.eye(3), np.array([-1, -1, 3]), np.array([1, 1, 5]),
                       np.array([[50, 50, 0]]), np.array([[150, 150, 150]]), np.array([2]), 1.)
    plan = {"parts": [{"id": "test", "low": [13, 13, 0], "high": [87, 87, 100], "inferred": False}]}
    return frame, evidence, plan


def test_refinement_improves_alignment_and_outputs_closed_positive_volume():
    frame, evidence, plan = fixture()
    fitted, scores = refine_bounds(frame, evidence, plan)
    assert scores["refined_sampled_iou"] > scores["initial_sampled_iou"] + .1
    part = solids_spec(frame, evidence, fitted)["objects"][0]
    edges, triangles = set(), []
    for a, b, c, d in part["faces"]:
        edges.update(tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, d), (d, a)))
        triangles.extend(((a, b, c), (a, c, d)))
    quality = MeshSnapshot(part["vertices"], edges, part["faces"], triangles).quality()
    assert quality["closed_oriented"] and quality["signed_volume"] > 0


def test_solids_plan_cannot_flatten_or_duplicate_parts():
    _, _, plan = fixture()
    plan["parts"].append(dict(plan["parts"][0]))
    with pytest.raises(ValueError, match="unique"):
        validate_plan(plan)
    plan["parts"].pop()
    plan["parts"][0]["high"][2] = 0
    with pytest.raises(ValueError, match="collapsed"):
        validate_plan(plan)
