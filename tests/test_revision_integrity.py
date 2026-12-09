import pytest

from src.revision_integrity import verify_transition

HASHES = {"report.json": "report", "scene.blend": "blend"}
BEFORE = {"objects": [{"id": "lid", "triangles": 188}, {"id": "body", "triangles": 12}]}


def candidate():
    return {
        "objects": [
            {"id": "lid", "triangles": 188, "mesh_fingerprint": "rounded"},
            {"id": "body", "triangles": 188, "mesh_fingerprint": "new"},
        ],
        "topology_operation": {"object_id": "body"},
        "transition": {
            "parent_report_sha256": "report",
            "parent_blend_sha256": "blend",
            "unchanged_mesh_ids": ["lid"],
            "attribute_edit_connectivity_preserved_ids": ["lid"],
            "before_mesh_fingerprints": {"lid": "rounded", "body": "old"},
        },
    }


def test_preserve_prior_beveled_mesh():
    result = verify_transition(BEFORE, candidate(), "body", HASHES)
    assert result["protected_triangle_counts"] == {"lid": 188}


def test_reject_changed_protected_mesh():
    after = candidate()
    after["objects"][0]["mesh_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_transition(BEFORE, after, "body", HASHES)


def test_reject_wrong_parent():
    after = candidate()
    after["transition"]["parent_blend_sha256"] = "wrong"
    with pytest.raises(ValueError, match="parent hashes"):
        verify_transition(BEFORE, after, "body", HASHES)


def test_reject_lost_attribute_topology():
    after = candidate()
    del after["topology_operation"]
    with pytest.raises(ValueError, match="connectivity"):
        verify_transition(BEFORE, after, "body", HASHES)
