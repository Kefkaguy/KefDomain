"""Scene registry and validated-operation integration coverage."""
import json

import pytest

from src.scene_tools import SpatialTools
from src.scene_world import SceneWorld
from src.spatial_registry import decision, prompt_catalog


V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def test_signed_field_cache_revision_and_sleep(tmp_path):
    with SceneWorld(tmp_path / "world.db", max_cells=256, max_cell_bytes=512*1024) as world:
        ident = world.put_mesh("tetrahedron", V, T)["id"]
        tools = SpatialTools(world)
        args = {"object_id": ident, "point": [.1, .1, .1], "tolerance": .03}
        result = tools.call("signed_probe", args)
        assert result["value"] < 0 and result["revision"] == 1
        assert not result["bound_certified"]
        assert world.stats()["signed_samples"] > 0
        assert world.stats()["cached_cells"] <= 256
        assert world.stats()["estimated_cell_bytes"] <= 512*1024
        world.sleep(ident)
        assert world.stats()["signed_samples"] == 0
        assert tools.call("signed_probe", args)["value"] == result["value"]
        world.put_mesh("translated", [(x+2, y, z) for x, y, z in V], T, object_id=ident)
        changed = tools.call("signed_probe", args)
        assert changed["revision"] == 2 and changed["value"] > 0
        assert tools.call("topology", {"object_id": ident})["boundary_edges"] == 0
        open_id = world.put_mesh("open", V, T[:1])["id"]
        unknown = tools.call("signed_probe", dict(args, object_id=open_id))
        assert unknown["value"] is None and unknown["occupancy"] == "unknown"
        gap = tools.call("contact", {"object_id": ident, "other_id": open_id})
        assert gap["complete"] and gap["surface_gap"] == pytest.approx(1)


def test_signed_cache_shared_budget(tmp_path):
    with SceneWorld(tmp_path / "small.db", max_cells=8, max_cell_bytes=1024) as world:
        ident = world.put_mesh("tetra", V, T)["id"]
        for point in [(0.1, 0.1, 0.1), (0.2, 0.2, 0.2)]:
            world.signed_probe(ident, point)
            world.query(ident, point)
            assert world.stats()["cached_cells"] <= 8
            assert world.stats()["estimated_cell_bytes"] <= 1024


def test_implicit_operation_validated():
    nodes = [{"kind": "sphere", "center": [0, 0, 0], "radius": 1},
             {"kind": "box", "center": [0, 0, 0], "half_extents": [.3, .3, 2]},
             {"kind": "difference", "left": 0, "right": 1}]
    proposal = {"action": "execute", "revision": 1, "reason": "Build a volume",
                "operations": [{"op": "implicit_mesh", "params": {"id": "Part", "nodes": nodes, "depth": 4}}]}
    assert decision(json.dumps(proposal), 1) == proposal
    assert "implicit_mesh nodes:" in prompt_catalog()
    nodes[2]["right"] = 2
    with pytest.raises(ValueError, match="earlier nodes"):
        decision(json.dumps(proposal), 1)
