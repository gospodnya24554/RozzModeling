# Finite authored height viewport (Linux x86-64, CPU/X11)

    rozzmodeling window --scene terrain.json --height-atlas map.rzhf

This is a read-only 640×360 window. The arrow keys move the saved camera and target together by half a chunk along world X/Z; Home returns to the saved camera, Escape closes. An isolated key edge makes one request. The route does not edit the project, write files, generate procedural replacement heights, preload its surroundings or accept indexed route files.

Supply one direct untextured, one-sided Terrain (with optional [small static landmarks](#hills-with-two-fixed-landmarks), no images), a JSON descriptor of at most 64 KiB, `resolution: 8` or `16`, and `lod_pixels: 0`. The finite saved terrain extent must fit wholly in the explicitly named [RZHF1](height-atlas-rzhf1.md) file. The **camera target** owns the first tile, not the eye. Each successful request fetches it and at most one neighbor towards positive X and Z, clipped at the upper edges (1, 2 or 4 tiles). Only intersecting complete height blocks and their derivative halo are validated; unrelated payload is not scanned. An optional rejected input never causes a procedural or best-effort draw.

The owner is located between **actual emitted native f32 vertex boundaries**, lower inclusive and upper exclusive. No idealized quotient, epsilon or border clamp is used. A nonfinite target, out-of-window target, or a nonfinite/collapsed boundary is refused. At origin 0.1 and chunk size 1.1, the native lower edge for tile −2 is −2.1000001430511475, and that exact target belongs to −2. The outer upper edge is excluded. On source replacement, a corrupt requested block, an invalid request or an unacknowledged submit, the previous camera, RGB and reciprocal f32 depth remain together. Both initially opened source identities are checked before and after the synchronous native submission. A source change while idle is checked on demand, not polled continuously.

Both resolutions, half-open outer/seam edges and ±1 ULP, six camera visits per resolution, derived-halo geometry, rejected submission, source replacement before/during submit and late damage in a previously untouched row have offscreen tests. The 12 views were compared to separately built R127: all 2,764,800 RGB pixels and corresponding raw f32 depth words matched. Original direct CPU PNGs and indexed packs stayed byte-identical in the replay. Per-visit logical reads ranged from 2,924 to 18,264 bytes on the two small fixtures. These are source-request bytes, not RSS, physical I/O, frame time or a full-world streaming benchmark.

Reproduce with a frozen R127 binary, a new candidate binary and the unmodified R127 sources; the optional source argument enables the separate raw-depth build. Inputs and outputs are confined to a new proof directory and a temporary reference build.

    python3 tools/verify_finite_height_view.py --reference /path/to/r127 --candidate /path/to/candidate --reference-source /path/to/RozzModeling-recovery-127 --proof-dir /path/to/new-proof

## Checked record reuse between acknowledged frames

The viewport retains the complete 260-byte CRC-checked records from only the last successfully submitted tile packet. A staged packet can copy overlapping addressed records from that immutable cache. It reads only its previously unchecked required records from the same pinned atlas. The 64-byte header is still read and checked once per stage; the initial open also checks a header. Cached bytes undergo the same CRC, finite-float, and padding validation as newly read bytes. Neither a rejected/superseded frame nor an unacknowledged submit is allowed to supply subsequent hits. Both source identities are checked on all requests, including same-packet hits, and before and after submission.

On the existing fixed relative camera route `(-1.45,-0.75) → (-1.20,-0.75) → (-0.95,-0.25)` this changes the actual positioned height-record requests per visit as follows (header tracked separately):

| Cells/tile | Cold start | Same packet | Cross X/Z seam |
| --- | ---: | ---: | ---: |
| 8 | 19 → 19 | 19 → 0 | 19 → 8 |
| 16 | 70 → 70 | 70 → 0 | 70 → 32 |

The Linux x86-64 viewport's exit receipt reports separate header bytes, newly read height records/bytes, reused records, retained payload and packet metadata for the last submitted frame. One committed packet and one staged packet may coexist. Each contains at most 70 × 260 = 18,200 bytes of retained record payload. Rectangular addressing metadata and the slice descriptor are reported separately (48 bytes per packet on the checked Linux x86-64 build). These are not whole-process memory, physical disk I/O, FPS or weak-device measurements.

An optimized offscreen replay compares exact ordered position/normal/index/material words, RGB and reciprocal f32 depth on the same six cropped frames. The original CLI's direct authored PNG and packed indexed archive are also checked separately; the ordinary editor, RZIMT1 viewer and finite bounds are unchanged. To collect candidate proof, set `R129_HEIGHT_VIEW_OUT` to a new directory and run `cargo test --release --locked --bin rozzmodeling write_checked_view_overlap_witness -- --ignored`. Compare it to the retained R128 RED witness with `tools/verify_finite_height_overlap.py --help`.

CPU/offscreen equivalence does not establish physical display latency, GPU results, native Windows or weak-device performance. The ordinary editor and the independent baked RZIMT1 viewer are unchanged.

## Hills with two fixed landmarks

Use the read-only local example on Linux x86-64/X11:

```sh
python3 tools/make_finite_landmark_atlas.py --out hills.rzhf
rozzmodeling window --scene examples/finite-landmarks.scene.json --height-atlas hills.rzhf
```

The square red threshold crosses both native tile boundaries at its position.
The blue survey cairn is an authored triangular mesh, not a reskinned box.
Use the arrows to pan and Home to return to both landmarks. The explicit local
height file is generated with the script and not embedded in the descriptor.

The same descriptor can include one direct full-detail Terrain and up to
eight named, one-sided, untextured native `box` or `mesh` landmarks. Their
combined limit is 2,048 additional vertices and 4,096 triangles, within the
existing 64 KiB descriptor cap. Packed meshes, procedural props, images,
material maps, vertex colors and modifiers are not part of this mode. Native
mesh winding, transforms and scalar materials stay authored. Terrain tiles are
drawn first in native order, followed by the static landmark rows in descriptor
order. Landmarks load once from the same pinned descriptor and do not count as
streamed tiles. They can extend beyond the currently selected terrain, which
does not fill in missing ground. Headless `render --height-atlas` and the
separate indexed commands retain their existing profiles.

The two landmarks and the previous acknowledged frame remain stable across a
finite tile seam. New terrain demand verifies the same source and record
cache before acknowledgement; a damaged record or a changed source does not
promote the staged view. The isolated Linux CPU witness compares the actual
controller against separately baked and rendered inputs for all six N8/N16
views. It checks ordered positions, normals, indices and material words, exact
RGB and every raw f32 depth word, plus landmark occlusion and cast shadows on
the selected ground. This is not a full-world renderer, a live X11 performance
measurement, or a claim about Windows or GPU behavior.

For the cross-build QA replay, provide the frozen R129 witness directory and a
new output directory. With the normal Cargo environment for this checkout:

```sh
R130_HEIGHT_PROOF=/path/to/frozen R130_HEIGHT_OUT=/path/to/new-raw \
  cargo test --release --locked --bin rozzmodeling write_finite_landmark_viewport_witness -- --ignored
python3 tools/verify_finite_landmark_view.py \
  --reference /path/to/issued-r129 --candidate /path/to/new-rozzmodeling \
  --frozen /path/to/frozen --green /path/to/new-raw --proof-dir /path/to/new-proof
```
