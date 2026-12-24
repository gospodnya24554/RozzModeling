# Merge one static GLB in the desktop editor

```text
rozzmodeling window --scene starting-point.json --asset detail.glb
```

Open one existing native JSON scene and append one supported static GLB as
a single unsaved edit. The original scene keeps its camera, lighting, objects
and image bindings. The ordinary GLB importer appends geometry and embedded
images and gives colliding imported IDs distinct names. The editor does not
reframe the project for the asset. It refuses an import that would require
review, an incompatible input profile, or an edit that will not fit the
existing native-scene and undo-memory limits.

**Ctrl+Z** removes the whole startup merge; **Ctrl+Y** restores it through
ordinary editor history. Nothing is written during open, edit or undo.
**Ctrl+S** makes a new `rozz-project-….json` in the working directory on
the first save. Later saves use that copy, not either input. Reopen the
saved file using `window --scene saved.json`; admitted embedded images
travel with it. To open a GLB on its own, still use `window --asset detail.glb`.

Only one .json and one .glb are admitted. Do not combine this with scripts,
presets, alternate window viewers, recovery or reload modes. The existing
`--smoke-frames N` may still bound a native startup check. This does not add
GLB export, animated import, external resources or a second editor.
