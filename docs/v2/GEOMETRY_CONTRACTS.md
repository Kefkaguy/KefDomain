# Construction geometry contracts

Every object in a construction plan defaults to a solid. The legacy `closed` field
remains readable. Omitting it no longer disables solid checks.

A task can declare an intentional surface explicitly:

```json
{
  "id": "cloth",
  "goal": "Build an open cloth sheet",
  "objects": ["Cloth"],
  "strategy": "mesh",
  "geometry": [{"object": "Cloth", "kind": "surface"}]
}
```

An assembly task has an empty `objects` list and checks dependencies or contact
between previously constructed objects. A single solid object must have one
edge-connected component. Represent separate solid parts as separate objects.
Conflicting geometry types for the same object are rejected during plan validation.

## Checks before publication

The Blender worker checks changed evaluated meshes at the end of the complete edit
batch, before saving a candidate checkpoint. A solid requires closed consistently
oriented edges, manifold vertex links, no unused vertices or duplicate triangles,
one connected component, positive oriented volume and a completed self-intersection
check. Surface contracts allow open boundaries and require orientable manifold
surface topology without self-intersection.

Rejected edits return `code: geometry_contract`, per-object diagnostics, triangle
indices for a detected intersection, and suggested repair operations. The previous
checkpoint and scene revision stay authoritative. Repair operations in the same batch
can turn an incomplete proposed mesh into valid geometry before publication.

The low-level transaction API continues supporting open meshes for existing callers.
The planned runner supplies contracts to that API. The `--direct` baseline retains
its unplanned behavior and its checkpoints have an unverified geometry state.

## Certification scope and work budget

`SceneWorld.certify` and the `certify` spatial tool return `certified`, `invalid`,
or `unresolved`. Certification uses exact rational predicates on the stored binary
float vertex coordinates. Triangle pairs include coplanar overlap and contact beyond
their shared topological edge or vertex. Coordinates inherit the uncertainty of the
source geometry.

The default budget is 50,000 triangle pairs and the face ceiling is 4,096 triangles.
A face or pair budget failure returns `unresolved` and cannot complete a planned
solid milestone. Pair limits can be selected for an explicit spatial tool request,
up to 500,000. An invalid result may return early before testing intersections.

Lightweight `inspect_object` reports `solid_validity_status: not_checked`. Set
`certify: true` and optionally `kind: surface` to obtain a bounded certificate.
The workspace Measure button selects the object's planned geometry type.

## Checkpoint and milestone states

`accepted.json` describes an intermediate checkpoint. Contract-checked edits record
`geometry_state: contract_checked_intermediate` and certificates for changed objects.
Source checkpoints and unplanned transactions use `intermediate_unverified`.

`milestones.json` records verified task revisions separately and binds the state to
the accepted checkpoint hash. The workspace displays `construction_in_progress`,
`milestones_verified`, or `intermediate_unverified`. A checkpoint from an older run
without milestone state is shown as unverified. Later edits recheck completed tasks,
and the final finish gate rechecks the full plan before artistic review.

## Repair

- `recalculate_normals` fixes face orientation on an otherwise closed mesh.
- `repair_mesh` removes unused vertices and recalculates winding. With
  `fill_holes: true`, it fills simple boundary loops of at most 32 vertices, with at
  most 16 loops per operation.
- `repair_mesh` rejects ambiguous nonmanifold edge connectivity. Use `replace_mesh`
  to rebuild such topology under the existing object identity.

Every repair still passes the object's contract before publication. Hole repair
does not guarantee the requested shape or artistic quality.

## Regression commands

```powershell
python -m pytest -q tests/test_geometry_contracts.py tests/test_geometry_contract_blender.py tests/test_construction.py
python -m benchmarks.geometry_contract_benchmark
```

Set `KEFDOMAIN_BLENDER` for the Blender tests. The fixtures cover missing faces,
inverted winding, nonmanifold links, disconnected shells, unused vertices,
self-intersection with closed oriented edges and positive volume, shared-edge
coplanar overlap, explicit surfaces, exhausted budgets, and checkpoint rollback.
