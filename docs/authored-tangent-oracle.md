# Authored tangent-space normal prototype evidence (standalone)

This records the original standalone R16 math leaf and pre-feature oracle.
That leaf did not wire the importer or renderer. For the integrated narrow
profile and public entry-point checks, see
[authored normal maps](authored-normal-map.md).

## Narrow mathematical profile

The module consumes an already-authored unit normal and float4 tangent; W
is exactly ±1. It notably does not reconstruct MikkTSpace or re-create
missing attributes. Per-source handedness must agree across a triangle;
source and transformed frames must be valid and the triangle axes must stay
within the supported coherence cones. A nonsingular linear node transform
applies a vector transform to T, the inverse transpose to N, and its
determinant sign to W exactly once. Triangle winding is a separate concern.
Identity and positive uniform scale preserve the authored frame bytes.

For an accepted fragment, callers may supply N/z and T/z (including the same
positive reciprocal-depth factor) and one raw linear RGB8 sample, **not
sRGB-decoded color**. The helper orthonormalizes T against N, uses
B = cross(N,T) × W, applies (2 × sample / 255 − 1) and the supplied XY
scale, then normalizes the world-space result. Scale is in [0,2]; blue must
be ≥128; incoherent, singular, nonfinite, or degenerate bases are rejected.
These limits are a deliberate local profile, not general glTF constraints.
[glTF 2.0 mesh attributes and additional textures](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html).

## Independent fixtures

`python3 tools/verify_authored_normal_fixture.py OUTDIR` builds PNG data
with Python stdlib, decoupled from the application. It writes matching
GLBs with two mirrored UV charts that share a geometric seam but not
indices. The authored GLB contains distinct base-color and data images, an
asymmetric 2×2 marker, and authored float4 tangents. Additional assets vary
reflection, zero scale, missing tangents, invalid W, and triangle-mixed W.
The current marker SHA-256 is
`a44413a7760985a4c19c347e3cfb9ec31ad4c5abc9ca27f538df0bcfd315ed0e`
for `authored-normal.glb`.

The pre-feature check intentionally expects **rejection**, and verifies an
existing destination and original input stay unchanged:
```sh
python3 tools/verify_authored_normal_fixture.py OUTDIR --pre-feature-binary BASELINE
```
It also imports and renders separate geometry-normal controls on the same
real CPU CLI, then decodes pixels with FFmpeg. Those ordinary GLBs bake
reference directions from independent Python into NORMAL (not normalTexture)
for the four texels of each chart. Wrong-hand and wrong-gamma controls vary
only the authored shading normals; a flat geometry control checks the camera
and subdivision do not explain the tested pixel differences.

Pinned evidence came from the exact R17 debug baseline SHA-256
`1a308de01d053fac7a13b390ee87354e9ba2020f7a574b3d8a2064800b31ef82`.
Its normal-map attempt returned `unsupported_texture`, as expected for this
branch. At 65×65, FFmpeg independently recovered all marker RGB bytes and read
eight fixed probes. The linear control differs from flat in 8/8, from the
sRGB-bug control in 8/8, and from wrong W in 3/4 probes on the negative-W
chart (0/4 on the positive-W chart). At probe (15,21), correct RGB is
(36,46,56), wrong handedness is (112,147,176), and wrong gamma is (45,57,68).
These are reference renders, not a functioning Rozz normal-map render.

Blender 4.3.2 independently loaded the valid and reflected input assets:
```sh
blender --background --factory-startup --disable-autoexec --threads 1 \
  --python-exit-code 1 --python tools/verify_authored_normal_fixture_blender.py -- \
  OUTDIR/authored-normal.glb OUTDIR/authored-reflection.glb
```
It saw a data (Non-Color) normal image and sRGB color image, eight vertices,
four triangles, and two seam positions with distinct loop UVs. Its recalculated
loop signs were opposite across the charts, using Blender's native V direction.
It also recognized the reflected node transform. Blender recomputed this
reference tangent frame; this is not proof that it honors arbitrary provided
TANGENTs, and it was not used as a bit-exact BRDF or tone-map oracle.

The Rust tests next to the module use the existing glam crate, standalone
`rustc --test -D warnings`, and no application build. They cover source
validity, reflection, nonuniform scale, invalid frames, raw linear samples
versus a gamma mistake, and perspective weighting. Before integration,
compare actual normal-map CPU output with the independent probes and add
near-clip/perspective, export/import, native save, and malformed-input tests
through the public app paths. Windows, GPU, tracing, and general glTF PBR
are not claimed.
