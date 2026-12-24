# Ordinary editor: material and medium preview, native file drop, text-only AI

`rozzmodeling window --scene examples/trace-composed-media.scene.json`
opens the normal editor. An all-features build tries its native wgpu Surface
without an extra render mode. With an admitted adapter the viewport draws
the actual generated mesh materials, including mixed plain, PNG base-color,
normal, and metallic/roughness bindings already accepted by the GPU renderer.
Native Human/Creature preview poses invalidate resident geometry; an idle
camera-only change does not cause a pose upload. Live terrain, held stock
garments, vertex-RGB/double-sided meshes and depth-authoring tools retain the
CPU fallback. Unsupported adapters fall back rather than substituting a
different GPU material. Ordinary screenshots (P) remain the CPU preview;
they are not Surface readbacks. No physical Windows/GPU speed is implied.

## Finite fog and named subsurface owners

The normal Surface, standalone Surface and offscreen GPU render/bench use
the existing `trace_media` document block, without a new flag. GPU fog uses
the positive camera-ray chord of the finite box, clipped at the visible
surface, with `exp(-extinction * chord)`; sky rays stop at the box exit.
For each of up to eight named direct boxes/spheres, its generated mesh's
actual vertex range selects the interior, even if another object has
identical material constants or GPU packing reorders UV/tangent streams.
A finite box/sphere chord, extinction, albedo and strength drive a
deterministic single-sample subsurface preview. Material/texture binding
identity and linear color conventions are shared with the authored scene.

**This is not a GPU path tracer.** The raster preview estimates incident
lighting; it does not trace medium shadow rays, repeated scattering, bounced
light or a CPU denoising pass. CPU `trace` is the final-lighting reference.
The window title identifies the approximate medium preview, or explicitly
says that media are not shown on the CPU raster fallback.

## F2 Studio

- **Scene** is the actual scene-root/object list (four rows per page). Select a
  row to see its kind and local position; the three pairs of +/- buttons
  edit X/Y/Z in 0.25-unit steps. Each accepted step is an ordinary undoable
  edit. Materials continues to edit the same selected object. This is not
  transform reparenting or a skeleton hierarchy.
- Drop **one local `.glb`** onto the open empty Agent, Scene or Library tab to
  append its supported static primitives in one Undo transaction. Drop a
  **native `.json`** to open its content as a fresh document. Unsaved changes
  must first be saved or undone. The dropped JSON never becomes a writable
  source path. Bad input, file changes and rejected imports leave the existing
  scene/history intact. Neither drop calls a provider. Streaming asset-page
  and specially armed F8 windows do not accept this shortcut.
- The common importer admits only the existing lossless GLB profile; no URL
  fetching, external sidecars or directory scanning. It opens only the
  user-supplied path, uses the pinned local regular-file backend, checks
  identity again before commit, and limits input to 16 MiB GLB / 2 MiB JSON
  with the existing scene and undo limits. Linux X11 uses Xdnd v3-v5
  `text/uri-list` **copy**; Windows x64 uses `WM_DROPFILES` and the existing
  local fixed NTFS reader. Windows Explorer must be at the same process
  privilege level. This is not Wayland/macOS file-drop support.

## Opt-in OpenAI-compatible text panel

Local JSON commands in Agent still never contact anyone. **AI** is separately
disabled unless the person explicitly configures all four process environment
settings before launching the editor:

| Setting | Meaning |
| --- | --- |
| `ROZZ_STUDIO_PYTHON` | Absolute path to a trusted Python 3.10+ executable. No shell is invoked. |
| `ROZZ_STUDIO_ENDPOINT` | Explicit Chat Completions base URL such as `https://api.openai.com/v1`; HTTPS or exact loopback HTTP only. No userinfo, query or fragment. |
| `ROZZ_STUDIO_MODEL` | Explicit provider model ID, 1..64 ASCII characters. |
| `ROZZ_STUDIO_MAX_TOKENS` | Required per-reply limit, integer 1..512, sent as `max_tokens`. |
| `ROZZ_STUDIO_API_KEY` | Credential read by the trusted Python SDK adapter only at request time. Supply privately at launch, not in the project or the chat. A local mock may use a dummy value. |

F2 → AI → type up to 256 UTF-8 bytes → **Send text**. Enter, opening a project,
selecting a mesh and opening Studio **do not send anything**. The UI shows
the configured endpoint/model and cap. The only payload is one fixed system
instruction and the typed text. There are no images, object names, project
paths, camera values, transcripts, tools or edit permissions. The embedded
copy of the same `sdk/openai_adapter.py` runs under isolated Python; no
selectable adapter script, project import path or shell is executed.

At most four attempts per window session, one pending at a time; no automatic
retry or HTTP redirect. The network timeout is 8 s and a 12 s owner deadline
terminates the helper. The HTTP response is limited to 64 KiB before parsing;
a text reply is sanitized and limited to 512 characters with a More button.
The panel displays text only: tool calls are rejected and a command-looking
reply cannot modify the scene, read a file or execute code. A provider can
decline the requested token parameter; its actual billing is its own. No
vendor availability or live API run was used for acceptance.

## Reproducible checks

- `tools/verify_gpu_finite_media.py ROZZ_BINARY [--baseline R147]` tests actual
  GPU pixels, a full scalar finite-fog oracle and same-material owner isolation.
- On a **private** password-protected local X11 display with no other windows:
  `tools/verify_studio_native_drop.py ROZZ_BINARY --backend gpu` (or `cpu`)
  uses real Xdnd/XTest and exactly one synthetic HTTP loopback reply. It
  does not accept a vendor URL or real credential.
- `tools/verify_studio_actor_surface.py ROZZ_BINARY` checks two paused samples
  and playback from the normal GPU window, using the existing Human rig.
- `python3 -m unittest discover -s tools -p 'test_studio_provider.py'`
  checks opt-in bounds and inert replies with injected transports.
- `tools/verify_gpu_mask_material_surface.py ROZZ_BINARY --surface`
  verifies MASK camera coverage and cast shadows against physically cut
  geometry, with raw metallic/roughness and optional normals on the same
  primitive. Offscreen checks exercise fixed and soft shadow filters; the
  ordinary Surface uses its normal fixed-shadow preview. The final test
  opens the unmodified canonical composed-media scene in that same window.
