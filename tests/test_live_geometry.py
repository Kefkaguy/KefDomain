import ast
import hashlib

import pytest

from src.live_geometry import (
    FRAME_CODE,
    GEOMETRY_PAGE_CODE,
    MEASURE_CODE,
    apply_geometry_page,
    compact_measurement,
    delta,
    geometry_pages,
)


def fixture(name="Part", triangles=12, face_count=6, material_faces=6):
    return {
        "name": name, "vertices": 8, "faces": face_count, "triangles": triangles,
        "boundary_edges": 0, "nonmanifold_edges": 0, "zero_area_faces": 0,
        "bounds_world": [[-1, -1, -1], [1, 1, 1]], "geometry_hash": "abc",
        "materials": [
            {"index": 0, "name": "Material A", "faces": material_faces},
            {"index": 1, "name": "Material B", "faces": face_count - material_faces},
        ],
        "face_material_counts": {"0": material_faces, "1": face_count - material_faces},
    }


def scene(*meshes):
    return {
        "meshes": list(meshes), "mesh_objects": len(meshes),
        "triangles": sum(m["triangles"] for m in meshes), "cameras": 0, "lights": 0,
    }


def test_fixed_blender_scripts_parse():
    ast.parse(MEASURE_CODE)
    ast.parse(FRAME_CODE)
    ast.parse(GEOMETRY_PAGE_CODE.replace('KEFDOMAIN_REQUESTS', repr('[]'), 1))
    for script in (MEASURE_CODE, GEOMETRY_PAGE_CODE, FRAME_CODE):
        for node in ast.walk(ast.parse(script)):
            assert not isinstance(node, ast.Lambda)
            if isinstance(node, ast.Import):
                assert all(alias.name in {'bpy', 'json', 'math'} for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module == 'mathutils'


def test_delta_detects_noop_and_added_mesh():
    first = scene(fixture())
    assert delta(first, first)["measured_mesh_unchanged"]
    result = delta(first, scene(fixture(), fixture("Other")))
    assert result["added"] == ["Other"]
    assert result["triangle_delta"] == 12
    assert not result["measured_mesh_unchanged"]


def test_delta_detects_material_assignment_without_triangle_changes():
    result = delta(scene(fixture()), scene(fixture(material_faces=4)))
    assert result["changed"] == ["Part"]
    assert result["triangle_delta"] == 0


def test_compact_measurement_preserves_face_usage():
    result = compact_measurement(scene(fixture(), fixture("Small", triangles=4)), 1)
    assert result["mesh_objects"] == 2
    assert result["omitted_meshes"] == 1
    assert result["meshes"][0]["materials"] == [
        (0, "Material A", 6), (1, "Material B", 0),
    ]


def test_pages_batch_and_split_meshes():
    meshes = [
        {"name": "A", "vertices": 3, "edges": 2, "faces": 1},
        {"name": "B", "vertices": 2, "edges": 1, "faces": 0},
    ]
    pages = list(geometry_pages(meshes, page_size=4))
    assert [sum(row[3] for row in page) for page in pages] == [4, 4, 1]
    assert pages[0] == [["A", "vertices", 0, 3], ["A", "edges", 0, 1]]
    assert pages[1] == [
        ["A", "edges", 1, 1], ["A", "faces", 0, 1], ["B", "vertices", 0, 2],
    ]


def test_host_hash_independent_of_page_size_and_sensitive_to_vertex_changes():
    mesh = {"name": "A", "vertices": 3, "edges": 0, "faces": 0}

    def fingerprint(records, size):
        hashes = {"A": hashlib.sha256()}
        for page in geometry_pages([mesh], page_size=size):
            rows = [[name, kind, start, records[start:start + count]]
                    for name, kind, start, count in page]
            apply_geometry_page(hashes, page, rows)
        return hashes["A"].hexdigest()

    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert fingerprint(vertices, 1) == fingerprint(vertices, 3)
    assert fingerprint(vertices, 3) != fingerprint(vertices[:2] + [[0, 2, 0]], 3)


def test_incomplete_geometry_page_rejected():
    hashes = {"A": hashlib.sha256()}
    with pytest.raises(ValueError, match="Incomplete geometry records"):
        apply_geometry_page(
            hashes, [["A", "vertices", 0, 2]], [["A", "vertices", 0, [[0, 0, 0]]]],
        )
