# Canonical adult jaw and cheek form

A version-1 JSON project can retain two editable face-form values on the direct
canonical adult. `jaw_width` adjusts the left and right outer lower jaw in X;
`cheek_depth` adjusts the bilateral cheeks in Z (+ is forward). Both are required
when the object is present and must be finite values within `[-1,1]`. An absent
option or two zeros (including signed zero) is the original form; when saved,
that neutral option is omitted. Removing the field restores the original native
shape and original GLB. This is the same authored mesh, not a generator for
new identities or a control for facial expressions.

Example `geometry` for the supported active profile:

```json
{
  "kind": "human",
  "height": 1.76,
  "build": 0.12,
  "shoulder_width": 0.16,
  "age": 38,
  "facial_form": {"jaw_width": 0.8, "cheek_depth": -0.5}
}
```

You can put this geometry in `modify_object` in a JSON command or an existing
`.rozz` `edit` block. `apply` saves the active numbers, not a replacement mesh;
opening the saved scene only needs the engine with its bundled canonical assets.
Ordinary CPU preview renders the changed static bind. The normal static GLB
export bakes these positions and normals. Native `render --clip Walk|Run` and
`export-animation --clip Walk|Run` use the same changed bind, with the original
skeleton, skin weights, clip clocks and motion unchanged. GLB does not contain
editable sliders. `inspect-rig` and `pick-rig-surface` use the revised bind
geometry (the rig pivot positions are not moved).

The active profile accepts only this exact adult body setting (height 1.76 m,
build `.12`, shoulder width `.16`, age `38`), a direct one-sided scalar actor,
and up to ±8 m world translation on each axis. It is not compatible with other
modifier stacks, authored textures, the stock top, local bends, saved joint
poses or custom joints on this actor. The native desktop editor, manual joint
overrides and active Idle/Wave/Jaw snapshots or animated exports are explicitly
refused for this first profile. Other ordinary scenes are unchanged. There are
no new animations, skin/material/texture, face expression, anatomical hinge,
sculpting editor, retargeter or external-rig claims.

## Geometry and checkable scope

Both displacements are compact smooth products of three symmetric quartic
bell functions on the bundled packed local positions. The field only changes
selected lower-jaw X and cheek Z before the existing uniform height. The paired
lower-jaw landmark IDs are 11775 / 5161 (+X / −X), cheek IDs 11909 / 5304; the
original position/index order remains. The paired sole controls 5796 / 12393
and every position below the influence stay exact. Recomputed face normals can
change only at vertices of triangles incident to a changed position.

The actual CPU render, save/reopen, ray pick, native animated GLB and refusal
checks are in `tools/verify_facial_form.py` (NumPy used by the independent
witness only). Run:

```
python3 -B tools/verify_facial_form.py /path/to/candidate --old /path/to/issued-r134 --with-intersections --receipt NEW.json
```

Use `--red --with-intersections` with the issued R134 binary instead to reproduce
the pre-change refusal and the independently baked controls. The crossing
witness compares proper noncoplanar relative triangle interiors and strict
coplanar overlap near the changed-face set against the original. It is a
bounded geometry witness, not a collision or anatomical validity certificate.
Native crate tests also compare whole packed RGB and raw inverse-z depth for
two fixed cameras and check unmodified rows in Walk and Run. This does not
establish editor UI, Windows, physical GPU, weak-PC performance or arbitrary
animated models.
