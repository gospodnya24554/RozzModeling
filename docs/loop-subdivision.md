# One saved Loop subdivision step

A version-1 JSON project can wrap one existing direct indexed `mesh` in one
`loop_subdivide` modifier. The coarse position and index arrays remain in the
saved project. `render` and static `export` use the subdivided result; GLB is
regular baked static geometry, not an editable modifier. You can apply the same
geometry envelope through `modify_object` in a JSON command or an existing
`.rozz` `edit` block. To remove the effect, replace the envelope with the
original `source` mesh. No external model or asset is needed to reopen the saved
scene.

```json
{
  "kind": "modified",
  "source": {
    "kind": "mesh",
    "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    "indices": [0, 1, 2]
  },
  "modifiers": [{"kind": "loop_subdivide", "levels": 1}]
}
```

This is a one-sided untextured mesh with scalar material, no authored normals,
UVs, vertex RGB, other modifier, packed geometry, rig, or texture bindings on
that object. No attribute is silently discarded. Other objects retain their
ordinary roles, properties and bindings. The operation does not weld points,
repair topology, detect crossings, retopologize, choose LODs, or change rigs.

## Geometry and bounds

The source must be a nondegenerate consistently oriented indexed triangular
manifold with open boundaries or closed rings. Disconnected components are
allowed only when each used index has one connected incident face fan. A
boundary vertex needs exactly two boundary neighbors. A duplicate face (even
with opposite winding), a split fan, a misoriented or nonmanifold edge, and an
unused index cause a typed refusal. Distinct indices are not welded by position.

An interior old vertex of valence `n` uses one-ring Loop weights with
`beta = (5/8 - (3/8 + cos(2*pi/n)/4)^2) / n`. Boundary old vertices keep 3/4 of
their position and take 1/8 from each boundary neighbor. New interior edge
vertices take 3/8 of each endpoint and 1/8 of each opposite corner; boundaries
use the midpoint. The old vertex IDs remain first. Then new vertices are ordered
by lexicographic sorted endpoint IDs of each unique edge. For each original
ordered face `a,b,c`, children are emitted as `[a,ab,ca]`, `[b,bc,ab]`,
`[c,ca,bc]`, `[ab,bc,ca]`. Local weights use f64 and narrow once to local f32.
Object translation is added once; output normals are recomputed from the placed
f32 triangles, as for a direct mesh. Local or placed f32 collapse and unnormalizable
faces are errors, never a partial or lower-level result.

A source can have at most 16,384 faces, with no more than `3F` positions. The
usual scene caps of 262,144 vertices and 524,288 faces include the per-object
upper bounds `V+3F` and `4F` before Loop work starts. This conservative vertex
bound can refuse a very large scene below the exact `V+E` result. Adjacency
scratch consists of bounded arrays of edge incidences, corner fans, child edge
IDs and vertex rings; no recursively discovered topology or welded data is
stored. The temporary coarse validation mesh is freed before the output mesh is
allocated. Limits cover topology and geometry element counts, not process RSS.

## Verification

`python3 -B tools/verify_loop_subdivision.py /path/to/rozzmodeling` reads the
checked-in independent baked mesh controls and runs actual CLI GLB/CPU PNG,
source-free reopen, removal, malformed/late command no-publication, and MCP
revision/history tests. `--red` uses the pinned issued R132 Linux release and
expects the new modifier to be missing while the coarse and baked controls
render normally. Separate native crate tests compare every RGB and raw inverse-z
f32 depth word for each fixture in two cameras and exercise exact face/scene
limits. These are bounded Linux CPU checks, not interactive editing, hardware
performance, external GLB renderer or Windows verification.
