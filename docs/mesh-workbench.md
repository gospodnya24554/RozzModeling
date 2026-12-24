# Mesh workbench: Sculpt, reduced LOD and connected UV0

Open **window → F2 → Sculpt** on [the small clay mesh](../examples/r148-sculpt.scene.json). Select a direct indexed mesh in the ordinary editor before opening the panel. The panel shows that object's control vertices projected in local XY, YZ or ZX. Click a dot for **Smooth** or **Inflate**; drag a dot and release inside the panel for **Grab**. The scene changes once on release. The axis and radius buttons cycle view and radius. Exit Studio, then **Ctrl+Z / Ctrl+Y** to undo/redo. **LOD 75%** and **UV atlas** are also single, undoable edits.

This is a vertex-centred stamp on a dedicated orthographic point view, not a pressure-sensitive or continuous brush on the main perspective viewport. Among coincident screen dots, the closest projected point wins, then the frontmost local depth; change axes to disambiguate. Grab is in the displayed plane. The UI shows untextured, direct meshes with at most 4,096 vertices / 8,192 triangles and no authored vertex attributes.

## Native commands

Open the same version-1 command envelope in the F2 **Agent** console, a live editor transaction, or the ordinary CLI. Example:

```json
{"version":1,"commands":[{"op":"sculpt_mesh","id":"clay","center":[0,0,0.5],"radius":1,"brush":{"kind":"smooth","strength":0.4}}]}
```

```
rozzmodeling apply --scene examples/r148-sculpt.scene.json --commands stroke.json --out clay-edited.json
```

- **smooth**: one synchronous vertex-neighbour average, scaled by strength 0…1. Maximum pre-falloff displacement is radius × strength.
- **inflate**: `{"kind":"inflate","amount":0.12}`. Signed metres along the area-weighted incident surface normal; absolute amount ≤ radius.
- **grab**: `{"kind":"grab","offset":[0.25,0,0]}`. Vector length ≤ radius, not component-by-component clipping.
- Radius is in local metres, in (0, 256]. All three use falloff `(1 − distance²/radius²)²` strictly inside the sphere; outside vertices keep their words. The UI chooses a quarter, an eighth, or half of the source's largest extent (capped at 256 m); smooth strength 0.4, inflate amount 12% of the radius. A stroke that changes no vertex, collapses a triangle or turns a face through ≥90° is rejected. This is not a self-collision solver.
- **simplify_mesh**: `{"op":"simplify_mesh","id":"clay","target_triangles":54}`. Replaces the selected mesh with the first deterministic lower-resolution level meeting the requested ceiling. Use a new output file to keep the original. It produces ordinary persisted geometry; no camera-distance switching, QEM/error budget, attribute baking or reversible on-disk progressive stream is implied.
- **unwrap_mesh**: `{"op":"unwrap_mesh","id":"clay"}`. Also available as `rozzmodeling auto-uv0 --scene input.json --object clay --out new.json`. This CLI creates a new file and refuses to replace an existing destination.

Native sculpt and simplification admit plain, oriented, edge-manifold indexed triangles without bow-tie vertex fans, duplicate positions, UVs, colors, authored normals or attached textures. Never weld or discard these attributes silently. Native limits: 49,152 vertices / 16,384 triangles. Derived normals are regenerated; object ID, placement, material, other objects, light and camera are untouched. Work is bounded to eight strokes and one LOD or UV build per batch. Invalid batches do not publish a prefix. Studio retains the existing bounded Undo history; an edit too large for one entry is rejected.

## How simplification and UVs work

LOD collapses shortest legal interior edges to their midpoints in disjoint neighbourhoods. It fixes open-boundary vertices and both ends of a 60°-or-sharper crease in each pass; a manifold link, duplicate-face checks and positive surviving face orientation are required. Source edge counts change by two, so an odd ceiling may be undershot by one. High valence (>64), 32 passes, or a four-million neighbour-work-unit budget can make a requested ceiling unreachable. There is no partial result in this case; distant self-intersection is not tested. On sufficiently smooth meshes this reduces vertex/triangle count; on an all-boundary or hard-edged mesh it can refuse every collapse.

UV islands join consistently wound faces across shared indexed edges with the same signed dominant projection axis and dihedral angle <60°. Duplicate input rows (existing seams), boundary edges, opposite facing and hard creases separate islands. Within each connected island, corners of one source vertex share one saved UV. Different islands duplicate only the seam rows. If a cycle of smooth edges would reconnect a protected hard/nonmanifold cut, the incident faces become separate islands. Multi-face atlases use one common scale and deterministic height-sorted shelf packing with gutters; interior overlap and collapsed/reversed faces in the final f32 UVs are rejected (eight-million candidate-visit cap). This is a bounded box projection, not conformal unfolding, artist-marked seams, or minimum-distortion packing. When every face is its own island, the exact R147 isometric, face-ordered layout remains available automatically. Existing UVs or bound maps are not overwritten. Original per-corner positions and authored/derived normals are retained at seams.

The geometry kernels live in the standalone `rozz-modeling` Cargo workspace crate. File publication, selection, Undo and transports are engine responsibilities; no platform or renderer feature is required for the geometry operations.

Verification:
```
cargo test --locked -p rozz-modeling
python3 tools/verify_r148_modeling.py /path/to/rozzmodeling
# On an empty private Linux/X11 display:
python3 tools/verify_sculpt_studio.py /path/to/rozzmodeling
```
