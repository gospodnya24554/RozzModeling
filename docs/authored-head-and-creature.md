# Author a head or creature in R147

Open `examples/r147-articulated-cast.scene.json` in the editor: it contains two
different adult body/head settings and a seven-legged creature. Move the camera
closer to judge the eye and mouth detail. The geometry is generated locally,
not fetched from a provider.

## Human

On a direct `kind: "human"` geometry, `facial_form` still takes the two required
signed controls `jaw_width` and `cheek_depth`; use zero if not needed. New
optional signed controls in **−1…1** are `skull_width`, `nose_length` and
`asymmetry`. The latter raises one side of the cheek volume and lowers the
other, not merely a color jitter. New floating-point weights in **0…1** are
`eye_size`, `hair_volume`, `smile` and `brow_raise`. Omitting the feature
keeps the R146 bind and animation; an explicitly authored zero expression is
an editable neutral expression. Explicit null is not a weight.

The eye/lid and scalp regions change the surface as well as color. The
sclera, iris, pupil and short hair cap follow the body rig. These are basic
surface features, **not** separate eyeballs with gaze, hair strands, a groom
simulation or a scan-quality face. Identity controls preserve the 13,380 bind
vertices and existing 163-joint skin. Extended heads work with the existing
valid adult height/build/shoulder/age ranges. Legacy jaw/cheek-only heads keep
their R146 profile. A head form does not compose with a local point bend,
saved/custom joint, external texture binding or stock shirt in this release.

Static export and the final tracer get ordinary scalar material regions on the
existing shaded triangles, with normals preserved; an animated GLB has a
single skinned primitive with interpolated vertex colors. The `Walk`/`Run`
GLB contains standard editable `Smile` and `BrowRaise` POSITION and NORMAL
morph targets applied before skinning. The mesh weights store the authored
expression; changing a viewer's sliders does not double-apply it. The walking
clip remains skeletal: no fabricated lip-sync, facial performance or weight
animation track is included. Static GLB bakes the current pose, as before.
Native round-trip of arbitrary third-party morph-target GLBs is not claimed.

```text
RozzModeling.exe export-animation --scene examples/r147-articulated-cast.scene.json --actor Mika --clip walk --fps 24 --out Mika-walk.glb
```

## Creatures

The existing `dune_runner` and `ridge_stalker` take optional native fields
`legs` (any integer **0…12**), `eyes` (**0…4**), `wings` and `horns`
(booleans). Omit all four to keep the original family exactly, including
joint order, skin and animation output. Authoring a number creates that
many actual hip/knee/paw chains; an odd count ends in one central front
limb. Dense configurations spread their foot tracks instead of sharing
fused feet. Two wings add two skin-weighted joints that articulate during
the supported Idle and Walk. Horns and the selected number of orbital
lobes are part of the continuous generated shell. The existing `tail_ratio`
controls the tail's length; this is not an unbounded anatomical grammar.
Zero-legged forward motion is explicitly a glide, not planted-foot walking.
There is no flight solver or dynamic physical collision simulation.

```text
RozzModeling.exe inspect-rig --scene examples/r147-articulated-cast.scene.json --actor Asterwing
RozzModeling.exe export-animation --scene examples/r147-articulated-cast.scene.json --actor Asterwing --clip idle --fps 24 --out Asterwing-idle.glb
```
