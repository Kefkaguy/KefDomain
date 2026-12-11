# Planar support and prerequisite recovery

Resting support now uses projected intersection of actual, oriented bottom cap
triangles and projected lower surface triangles in world XY, rather than rays through upper-object vertices.
It reports contact area, both cap areas, fraction and vertical correction.
The default minimum supported fraction is 0.05; override it in a support rule
with min_fraction. This is not a center-of-mass, collision, or strength test.
Flat seats at local heights are supported; inclined or nonplanar joints and
multi-support interfaces require separate attachment contracts. A budget exhaustion is not a pass.

A missing lower seat can reopen a completed prerequisite, invalidate dependent
milestones and request an identity-preserving mesh repair. The same relation
is reopened at most once per run. The model must choose the geometry; no
semantic templates or automatic invented dimensions are used.

A generic frustum primitive supports positive top_ratio up to 1.
Read-only surface, directional surface_query and support queries are advertised
in the spatial catalog. A known upright cone feeding a later support rule is
rejected before worker execution when no intervening edit can change it.
Recovery avoids that incompatible primitive family, rather than all primitives.
The initial planning prompt now encourages declaring all tasks while supplying
only the first batches. This is a prompt policy, not a hard token guarantee.

Run: python -m pytest tests/test_support_geometry.py
Run the full suite and Blender integration tests before merging.
