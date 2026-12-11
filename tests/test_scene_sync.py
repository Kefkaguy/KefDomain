import json
from src.scene_sync import import_snapshot
from src.scene_world import SceneWorld


def test_snapshot_sync_preserves_identity_and_revision(tmp_path):
    path, db = tmp_path / "snapshot.json", tmp_path / "scene.db"
    row = {"name": "Panel", "vertices": [[0,0,0],[1,0,0],[0,1,0]],
           "triangles": [[0,1,2]], "unit_scale": 1, "display_color": [.2,.3,.4,1]}
    path.write_text(json.dumps([row]))
    import_snapshot(path, db, "run")
    import_snapshot(path, db, "run")
    with SceneWorld(db) as world:
        obj = world.objects()[0]
        assert obj["revision"] == 1
        ident = obj["id"]
    row["vertices"][0][2] = 1
    path.write_text(json.dumps([row]))
    import_snapshot(path, db, "run")
    with SceneWorld(db) as world:
        assert world.objects()[0]["id"] == ident
        assert world.objects()[0]["revision"] == 2
    path.write_text("[]")
    import_snapshot(path, db, "run")
    with SceneWorld(db) as world:
        assert world.objects() == []
