import random

import pytest

from src.scene_mesh import TriangleMesh
from src.scene_tools import SpatialTools
from src.scene_world import SceneWorld

V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def test_mesh_nearest_and_sign():
    mesh = TriangleMesh(V, T)
    p = (0.1, 0.1, 0.1)
    hit = mesh.nearest(p)
    assert hit["distance"] == pytest.approx(0.1)
    assert mesh.occupancy(p, hit["distance"]) == "inside"
    assert mesh.occupancy((2, 2, 2), 1) == "outside"
    assert TriangleMesh(V, T[:1]).occupancy(p, 0.1) == "unknown"
    assert max(row["normal_variation"] for row in mesh.complexity()) > 0


def test_world_revisions_sleep_bounds_and_persistence(tmp_path):
    path = tmp_path / "world.db"
    with SceneWorld(path, max_cells=8, max_resident_meshes=1) as world:
        ident = world.put_mesh("tetrahedron", V, T)["id"]
        random.seed(17)
        for _ in range(50):
            p = [random.random() for _ in range(3)]
            q = world.query(ident, p, tolerance=.03)
            e = world.exact(ident, p)
            assert abs(q["distance_estimate"]-e["distance"]) <= q["error_bound"]+1e-12
            assert q["tolerance_met"]
        assert world.stats()["cached_cells"] <= 8
        world.sleep(ident)
        assert world.stats()["cached_cells"] == world.stats()["resident_meshes"] == 0
        assert world.exact(ident, (.1, .1, .1))["occupancy"] == "inside"
        assert world.put_mesh("new", V, T, object_id=ident)["revision"] == 2
        world.add_reference({"source": "image", "uncertainty": "unknown"})
    with SceneWorld(path) as world:
        assert world.inspect(ident)["revision"] == 2
        assert world.references()[0]["evidence"]["source"] == "image"
        world.delete(ident)
        with pytest.raises(KeyError):
            world.exact(ident, (0, 0, 0))
        with pytest.raises(ValueError):
            world.put_mesh("reused", V, T, object_id=ident)


def test_tools_and_unknown_sign(tmp_path):
    with SceneWorld(tmp_path / "a.db") as world:
        ident = world.put_mesh("plane", V, T[:1])["id"]
        tools = SpatialTools(world)
        q = tools.call("probe", {"object_id": ident, "point": [.2, .2, .2], "signed": True})
        assert q["occupancy"] == "unknown"
        assert q["signed_distance_estimate"] is None
        assert tools.call("complexity", {"object_id": ident})["total"] == 1
        with pytest.raises(ValueError):
            tools.call("execute_arbitrary_code", {})


def test_payload_budgets(tmp_path):
    with SceneWorld(tmp_path / "budget.db", max_mesh_bytes=1, max_cell_bytes=1) as world:
        ident = world.put_mesh("tetra", V, T)["id"]
        assert world.query(ident, (.1, .1, .1))["tolerance_met"]
        assert world.stats()["resident_meshes"] == 0
        assert world.stats()["cached_cells"] == 0
        assert world.stats()["estimated_mesh_bytes"] == 0
        assert world.stats()["estimated_cell_bytes"] == 0


def test_sparse_scan_and_measurements(tmp_path):
    with SceneWorld(tmp_path / "scan.db", max_cells=32) as world:
        ident = world.put_mesh("tetra", V, T)["id"]
        summary = world.inspect(ident)
        assert summary["volume_estimate"] == pytest.approx(1/6)
        assert summary["surface_area"] > 2
        result = world.scan(ident, tolerance=.1, max_visits=100, max_samples=10)
        assert result["visited"] <= 100
        assert 0 < len(result["samples"]) <= 10
        assert world.stats()["cached_cells"] <= 32
        for row in result["samples"]:
            assert abs(world.exact(ident, row["xyz"])["distance"]-row["distance_estimate"]) < 1e-12


def test_reference_points(tmp_path):
    np = pytest.importorskip("numpy")
    from src.reference_space import ReferenceSpace

    directory = tmp_path / "reference"
    (directory / "moge").mkdir(parents=True)
    (directory / "sam").mkdir()
    np.savez_compressed(directory / "moge/geometry.npz", valid=np.ones((2, 2), bool),
                        points=np.ones((2, 2, 3)), normal=np.ones((2, 2, 3)),
                        rgb=np.zeros((2, 2, 3), np.uint8), normal_valid=np.ones((2, 2), bool))
    np.savez_compressed(directory / "sam/object_masks.npz", ids=np.array(["a"]),
                        masks=np.array([[[True, False], [False, True]]]))
    ref = ReferenceSpace(directory)
    result = ref.points(object_id="a", limit=10)
    assert result["valid_count"] == len(result["samples"]) == 2
    assert result["hidden_geometry"] == "unknown"
    with pytest.raises(KeyError):
        ref.points(object_id="missing")


def test_optional_vdb(tmp_path):
    import os

    library = os.environ.get("KEFDOMAIN_OPENVDB_LIBRARY")
    with SceneWorld(tmp_path / "vdb.db") as world:
        ident = world.put_mesh("tetra", V, T)["id"]
        if not library:
            with pytest.raises(RuntimeError, match="not enabled"):
                world.vdb_probe(ident, (.1, .1, .1))
            return
        probe = world.vdb_probe(ident, (.1, .1, .1), voxel=.05)
        assert probe["source"] == "openvdb_level_set"
        assert probe["active"] and probe["signed_distance_estimate"] < 0
        path = tmp_path / "test.vdb"
        world.export_vdb(ident, path)
        assert path.stat().st_size > 0
        world.sleep(ident)
        assert world.stats()["vdb_bytes"] == 0


def test_native_parity(monkeypatch):
    import os

    library = os.environ.get("KEFDOMAIN_NATIVE_LIBRARY")
    if not library:
        pytest.skip("Native backend not configured")
    monkeypatch.delenv("KEFDOMAIN_NATIVE_LIBRARY")
    reference = TriangleMesh(V, T)
    monkeypatch.setenv("KEFDOMAIN_NATIVE_LIBRARY", library)
    native = TriangleMesh(V, T)
    assert native.native_bytes > 0
    rng = random.Random(12)
    for _ in range(100):
        p = tuple(rng.uniform(-.5, 1.5) for _ in range(3))
        a, b = reference.nearest(p), native.nearest(p)
        assert a["distance"] == pytest.approx(b["distance"], abs=1e-12)
        assert reference.occupancy(p, a["distance"]) == native.occupancy(p, b["distance"])
