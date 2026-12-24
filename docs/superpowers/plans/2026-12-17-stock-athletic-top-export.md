# Opt-in stock athletic top in animated GLB — implementation plan

**Historical R83 slice:** immutable authored fixture, offline generator/verifier
and an unwired bounded reader only. This plan also records the later narrow
R84-based native export contract; it adds no scene schema, editor attachment,
preview or import.

**Goal:** export one independently addressable, untextured opaque torso
primitive on the unchanged stock skin for a narrowly declared authored
Walk/Run profile. This is not animation playback/cloth simulation in the
native editor. See `assets/stock-athletic-top.PROVENANCE.md` for the pinned
shape and exact asset definition.

## Task 1 — verify the authored fixture (ready)

- [x] Get exactly the stored body and rig via repo-local, bounded and SHA-pinned reads.
- [x] Reproduce the exact verified geometry from those inputs only. Independently
  decode exact POSITION, indices and skin weights; normals are a deterministic
  area-weighted authoring stream, transparent channels are absent.
- [x] Corrupt header/counts/reserved/CRC, finite/nonfinite coordinates, normals,
  influences and triangle records. Verify unchanged sentinel and absence on
  bad source, and inject a failed atomic replace without leaked temporary file.
- [ ] When the module is wired, run its Rust-only reader tests. This preparatory
  slice did not compile or exercise Rust.

```sh
python3 tools/prepare_stock_athletic_top.py
python3 tools/verify_stock_athletic_top.py
```

## Task 2 — opt-in gate and one additive primitive

**Opt-in CLI name:** `--stock-athletic-top`, only on animated GLB
`export-animation`, with explicit `--clip walk|run --fps 60`. Retain the
old parser/default/status/output behavior when the flag is absent.

**Preflight:** direct unmodified stock Human at its proven origin, exact
height/build/shoulder width/age tuple `[1.76, .12, .16, 38]`, original
163-joint palette and frozen asset. Require no saved pose, point bend or
bake, custom joint/pose/clip, geometry modifier, texture role or Wave/Jaw
profile. Do not silently default the special option to other FPS, clips
or body variants. A scoped typed refusal (proposed
`stock_garment_profile` and `stock_garment_asset`) or existing
`output_format` must precede opening a temporary output. Validate the data,
sizing, selector and output format before invoking `write_atomic`.
There is no arbitrary garment-asset or external file URL option.

**Writer handoff:** `stock_garment::stock()` provides a verified borrowed
44-byte vertex stride and u16 index stream. Use one additional
TRIANGLES primitive/material on the already skinned character mesh.
Add no skin, joints or animation sampler and do not split/hide/rebuild body
geometry. Keep PBR constant color with alpha 1 and OPAQUE mode; no maps,
normal maps, transforms, BLEND, MASK, UV or double-sided mode is part of
this proof. The garment's normals are geometry vertex normals.
One accepted primitive needs these accessors in its own views:

- POSITION FLOAT vec3 at 0, true encoded bounds in accessor;
- NORMAL FLOAT vec3 at 12;
- JOINTS_0 UNSIGNED_BYTE vec4 at 24, not normalized;
- WEIGHTS_0 FLOAT vec4 at 28, exact prevalidated f32 bits (do not
  normalize again: that changes 43 proved values);
- indices UNSIGNED_SHORT scalar, exact order.

Prefer append after legacy animation bytes/pad to preserve old offsets
and paths; in any layout compare decoded accessor content rather than
assuming byte offsets remain. Ordinary body indices/influences and
animation canonicalization retain every existing operation. Do not route
existing saved, held, Wave, custom, or absent-flag calls through a
different output path just to append optional data.

## Task 3 — verify the actual emitted files, then decide on integration

**Set a pinned previous CLI and candidate CLI.** Run release and strict
checks only after root grants a compiler slot; use one-way, isolated
test output directories. Freeze the exact stock docs and readback script.
For each Walk and Run run these distinct calls:

```sh
SCENE=examples/human.scene.json
"$OLD" export-animation --scene "$SCENE" --actor adult_manikin --clip walk --fps 60 --out old-walk.glb
"$NEW" export-animation --scene "$SCENE" --actor adult_manikin --clip walk --fps 60 --out legacy-walk.glb
cmp old-walk.glb legacy-walk.glb
"$NEW" export-animation --scene "$SCENE" --actor adult_manikin --clip walk --fps 60 --stock-athletic-top --out clothed-walk.glb
```

Repeat for Run; byte-compare absent flag and separate previously supported
Wave, Jaw, held/saved, and other affected routes. The accepted optional
paths must return structured size/counts and actual geometry, not an
unattached preview or sibling static file.

**Independent non-render read-back of both real new files:**
1. Parse GLB length, JSON/BIN alignment and buffers independently.
   Verify exactly one existing skinned mesh node and the second
   PBR OPAQUE triangle primitive in that mesh. No new image/URI/sampler
   tracks. Check stable mesh/material ownership and all index ranges.
2. Compare each decoded body accessor's metadata and raw scalar bytes
   (positions, normals, indices, joints, weights) against old output.
   Compare nodes/joint hierarchy, inverse binds, key times, each animated
   channel's targets/interpolation and raw translation/rotation accessor
   bytes; test that the origin wrapper semantics have not changed.
3. Check all new accessor types, finite normals, exact binary indices
   and four weights. Inflate U8 joint IDs to little-endian U16 only for
   the frozen geometry fingerprint comparison; compare raw FLOAT
   weights, positions and the additional exact normal bytes to RZV1.
4. Read the emitted skeleton and sample emitted tracks via independent
   shortest-arc interpolation/LBS: compare actual output stock and
   garment geometry at bind, first/last and earlier adversarial keys
   and fractions; repeat geometry/24 coverage oracle on real readback,
   retaining the old negative at actual Walk40. Matching rig and exact
   accessor bytes would connect the prior 232 finite sample evidence to
   this file; it would not create a continuous-motion or visual proof.
5. Test wrong actor/profile/morph and nonzero origin, an actual bad
   texture/point bend/saved/custom state, unsupported clip, absent or
   wrong FPS, wrong format/command, and a fault-injected malformed
   embedded asset (internal test seam only; no input flag). Before each
   rejected call create one existing output with a sentinel and test a
   second absent output. Assert typed refusal unchanged existing bytes,
   absent remains absent, no temp orphan, and for internal malformed
   asset no writer invocation. Test late write failure separately using
   the ordinary atomic-write regression path.

**Not covered by this plan:** continuous interpolation clearance between
sampled times, physical cloth/drape, appearance/movement in an external
DCC, skinned import or editor playback/attachment, other bodies or motions,
Windows or physical-device performance. This option does not turn the
asset into a general editable-clothing workflow.
