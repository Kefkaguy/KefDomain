import numpy as np
import pytest

from src.reference_assembly import resolve_bounds, separate_compact_members, validate_plan


def part(key, group, shape, masks, join="free", target="", end=""):
    return {"id": key, "group": group, "shape": shape, "masks": masks,
            "join": join, "target": target, "end": end}


def corners(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                     for z in (low[2], high[2])])


def test_assembly_solves_surface_contact_instead_of_leaving_original_gap():
    plan = {"up": "a", "parts": [part("base", "unit", "box", ["a"]),
            part("panel", "unit", "box", ["b"], "above", "base")]}
    validate_plan(plan, {"a": None, "b": None})
    samples = {"base": corners([-1, -1, 0], [1, 1, .2]),
               "panel": corners([-.3, -.3, 1], [.3, .3, 1.3])}
    bounds, _, interfaces = resolve_bounds(plan, samples)
    assert bounds["panel"][0, 2] == pytest.approx(.199)
    assert interfaces == [{"a": "panel", "b": "base", "kind": "above"}]


def test_inferred_bridge_connects_two_evidence_based_parts():
    plan = {"up": "a", "parts": [part("support", "ground", "disc", ["a"]),
            part("upper", "prop", "ellipsoid", ["b"], "free"),
            part("connector", "prop", "rod", [], "bridge", "support", "upper")]}
    validate_plan(plan, {"a": None, "b": None})
    samples = {"support": corners([-1, -1, 0], [1, 1, .2]),
               "upper": corners([-.3, -.3, 1], [.3, .3, 1.3]), "connector": np.zeros((0, 3))}
    bounds, rods, interfaces = resolve_bounds(plan, samples)
    low, high, radius = rods["connector"]
    assert low[2] < bounds["support"][1, 2] < high[2]
    assert bounds["upper"][0, 2] < high[2] < bounds["upper"][1, 2]
    assert radius > 0
    assert {row["b"] for row in interfaces} == {"support", "upper"}


def test_plan_rejects_bad_dependencies_before_geometry():
    plan = {"up": "a", "parts": [part("panel", "unit", "box", ["a"], "above", "missing")]}
    with pytest.raises(ValueError, match="dependencies"):
        validate_plan(plan, {"a": None})


def test_forward_reference_is_reordered_and_disjoint_hull_masks_stay_separate():
    masks = {"a": np.ones((10, 10), bool), "b": np.zeros((10, 10), bool), "c": np.zeros((10, 10), bool)}
    masks["b"][2:4, 2:4] = True
    masks["c"][6:8, 6:8] = True
    plan = {"up": "a", "parts": [part("props", "cluster", "hull", ["b", "c"], "above", "support"),
                                    part("support", "base", "disc", ["a"])]}
    resolved = separate_compact_members(validate_plan(plan, masks), masks)["parts"]
    assert [p["id"] for p in resolved] == ["support", "props", "props_02"]
    assert [p["masks"] for p in resolved] == [["a"], ["b"], ["c"]]
    assert {p["target"] for p in resolved[1:]} == {"support"}
