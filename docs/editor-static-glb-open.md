# Open a static GLB in the desktop editor

```text
rozzmodeling window --asset model.glb
```

This opens an unsaved project in the existing desktop editor. It uses the
same bounded, self-contained static GLB importer and camera framing as
`import --asset model.glb`. Select a supported object and use the normal
editor controls. Opening and editing do not write to the GLB and do not
automatically save a project.

**Ctrl+S** makes a new `rozz-project-….json` in the working directory on
the first save. Later saves use that JSON, not the GLB. The usual **Save as
copy** action creates a separate JSON. You can reopen a saved project with
`rozzmodeling window --scene saved.json`; embedded admitted images are in
that project.

Use a single binary glTF 2.0 (`.glb`) with an embedded static model. The
importer's existing unsupported-content and bounded-size checks still apply.
If the importer would warn that it is ignoring or changing data, direct open
refuses the asset instead of hiding the warning. Use the existing explicit
`import --asset model.glb --out reviewed.json` command to review any warnings
before opening the resulting native project. This is not a GLB save/export,
external-resource import, animation, skinning, or morph editor. Do not mix
this startup form with other window modes, native scenes, scripts or reload
sources. The existing `--smoke-frames N` may be used for bounded native
startup checks.
