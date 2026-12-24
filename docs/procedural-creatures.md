# Native procedural creatures: runner and ridge stalker

A version-1 project can save and edit a creature recipe on a direct object. It
contains a fixed family, a deterministic unsigned seed, nominal size in metres
and three bounded anatomical controls. No mesh file is needed to open it again.
The ordinary CPU renderer and static GLB export use the generated indexed skin.
For example, a RozzModeling Script operation takes the same values as JSON:

```text
creature "runner" {
  family: dune_runner
  seed: 48291
  length: 2.4m
  build: 0.15
  limb_span: 1.04
  tail_ratio: 1.0
}
```

In JSON the same geometry object has `kind: "creature"`. All six other keys are
required. `family` is `dune_runner` (four limbs, raised head and longer ears) or
`ridge_stalker` (six limbs, broad lower body and dorsal ridges). `seed` is an
integer from 0 to 4,294,967,295. `length` (0.8–4 m) sets the whole nominal scale;
actual nose-to-tail extent also depends on the recipe. `build` (−1…1) controls
trunk/upper-limb girth, `limb_span` (0.8…1.2) controls side spread, and
`tail_ratio` (0.8…1.2) controls reach behind the body. Seven derived independent
seed values also affect actual body and appendage proportions. This is a fixed
seed-to-result mapping, not a guarantee of pairwise uniqueness for all seeds.

```sh
rozzmodeling apply --preset empty --script creature.rozz --out creature.scene.json
rozzmodeling inspect-rig --scene creature.scene.json --actor runner
rozzmodeling render --scene creature.scene.json --actor runner --clip idle --time 0.8 --out rest.png
rozzmodeling export-animation --scene creature.scene.json --actor runner --clip idle --fps 24 --out idle.glb
rozzmodeling render --scene creature.scene.json --actor runner --clip walk --time 0.44 --out pose.png
rozzmodeling export-animation --scene creature.scene.json --actor runner --clip walk --fps 24 --out runner.glb
```

The body, head, paws, tail and other anatomical regions are sampled as one
blended field. A consistent tetrahedral partition yields a bounded welded
indexed shell with normals computed from its real triangles. Native validation
rejects open, disconnected, inconsistently oriented and degenerate results
rather than silently switching models. The output cap is 16,384 vertices and
32,768 triangles per creature, charged conservatively against the scene budgets.
The lowest bind skin position sets the local floor anchor once when the recipe
is evaluated. Object placement is bounded to ±8 m per axis.

The parent-first skeleton is generated from the same anatomical recipe: torso,
head, three tail joints and hip/knee/paw for each leg. The generated envelope
blends bounded joint weights. `Walk` moves the root forward in +Z over one step
cycle; phase-offset two-bone IK holds the stance paw *joint target* and raises
the swing joint. Walk remains the default animated export. A direct creature's
explicit `Idle` loops over 2.5 seconds (Dune Runner) or 3 seconds (Ridge Stalker).
The loop starts and ends at the original bind transforms. A small torso settle,
head tilt, and phased tail movement use the original skeleton and skin. In the
analytic pose, IK leaves all four or six paw bind frames anchored, without
moving the root in X/Z or moving the object's placement.

The native CPU pose and the standard animated GLB use the same weights and
joint keys. Animated export accepts 4–60 integer fps. Idle checks the actual
low skin, the full bind floor and emitted face orientation at each requested
native pose, exported key and exported-interval midpoint; it refuses invalid
poses before publication rather than clamping the model. The checked floor is
the creature's own placed bind plane, not a scene collision test or terrain
alignment. GLB players interpolate the exported joint keys; the midpoint
check is not a certificate for every interpolated instant or arbitrary player.
Other clips, manual/saved joint controllers, modifiers around the creature,
textures and double-sided material are not supported. Normal scalar material
and world placement remain authored in the scene.

## Export one static sampled pose

```sh
rozzmodeling export --scene creature.scene.json --actor runner --clip walk --time 0.44 --out runner-posed.glb
rozzmodeling import --asset runner-posed.glb --out runner-editable.json
```

All five named options are required for a pose export; use explicit `--time 0`
for the first sample. Choose `Idle` or `Walk` and a finite time from zero
through that family's clip endpoint. Times are seconds, not frame numbers.
The source is one saved native scene. The object ID must identify a direct
Creature even if the scene also contains other actors. No edit batch, script,
preset, rig override, bend or alternate output format is accepted.

The new GLB contains only that one actor's CPU-skinned indexed mesh, with its
world placement, exact posed normals and scalar PBR material already baked.
It contains no other scene objects, camera, light, skeleton, weights or
animation. The existing ordinary GLB importer and editor can open and edit its
static geometry. Making the GLB never saves any change to the original scene.
The input must be a regular file; the final bytes are checked again before an
atomic new-file publication on a filesystem that supports hard links. An
existing destination is never replaced. This source check is not a file lock.

Ordinary `export` without `--clip` or `--time` still writes the static scene;
`export-animation` is the separate route for the rig and animation tracks.

## Existing desktop timeline

Select a direct creature object to preview its native skin in the existing
timeline. A newly selected creature starts paused at the beginning of Idle.
Click the clip name (or use **[** / **]**) to choose Idle or Walk, use
**Play** / **Pause** (or **T**) to preview, and drag the time strip to scrub.
Idle repeats seamlessly. Walk plays
once and stays paused at its final +Z pose; scrub back to replay it. Selecting
an object that is not a timeline actor leaves the current actor in the timeline.
Switching timeline actors restores a departing creature's authored rest mesh.
These previews do not edit the project, write pose data, or add undo steps.
The timeline does not align either clip to room or terrain geometry.

This route is covered by the desktop model and native offscreen preview tests.
Live OS-window and physical GPU behavior are not asserted by those tests.

The two recipes are bounded, original generated fantasy families. They are not
arbitrary dragons, realistic zoological reproductions, general anatomy/skin
physics, a new human identity generator or proof of photorealism. Existing
human and fixed Amberback scenes retain their own paths. No native Windows or
hardware performance claim is made by this slice.

`tools/verify_procedural_creatures.py` verifies the original R134 human/reference
controls, seed variation, native exports and the actual generated Walk with an
independent f64 GLB skin reader. `--math-red` and `--corner-red` run independent
analytic field/admission witnesses without an engine build. The candidate gate
uses `--exe CANDIDATE --old ISSUED_R134 --receipt NEW.json`.
