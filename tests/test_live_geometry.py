import ast

from src.live_geometry import FRAME_CODE, MEASURE_CODE, compact_measurement, delta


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
