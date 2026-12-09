from src.spatial_kernel import MeshSnapshot, select


def test_selection_float32_boundary():
    mesh = MeshSnapshot(
        points=(
            (-1.0, -0.5, 0.0),
            (0.800000011920929, -0.3, 0.0),
            (0.0, 0.6000000238418579, 0.0),
            (-0.1, 0.0, 1.3),
        ),
        edges=(),
        faces=(),
        triangles=(),
    )
    bounds = ((0.0, -0.5, 0.0), (0.8, 0.6, 1.3))
    assert select(mesh, bounds) == (1, 2)

    empty = ((0.3, -0.5, 0.5), (0.8, 0.6, 1.3))
    assert select(mesh, empty) == ()
