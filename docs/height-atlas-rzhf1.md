# Local RZHF1 finite height atlas

The optional CPU-only command on Linux x86_64 and Windows x64:

    rozzmodeling render --scene examples/terrain.scene.json --height-atlas map.rzhf --out view.png

uses one saved, finite Terrain placement. The existing scene supplies its window, material, camera and light. The external file supplies only scalar heights; the ordinary Surface triangulator, LOD and CPU rasterizer still run. The flag does not persist paths, infer assets, generate a replacement if a read fails, support the editor/MCP/GPU/trace, or modify the source. Use an explicit local regular file and keep it immutable while it is read.

RZHF1 is a RozzModeling fixture format, not prior atlas compatibility. Format:
- 64-byte little-endian header: magic at 0 is RZHF1 followed by three zero bytes. Offset 8 is u32 header size 64, 12 u32 flags 0; 16,20 i32 minimum tile x/z; 24,28 u32 tile width/height; 32 u32 cells per tile; 36 stores f32 chunk size bits; 40..60 reserved zeros, 60 u32 IEEE CRC-32 of bytes 0..60.
- One shared scalar f32 grid, in row-major blocks of 64 samples. Grid length in each dimension is tile count times cells plus three; it includes a derivative halo on both sides. Each 260-byte record has u32 little-endian CRC-32/IEEE followed by 256 bytes of f32 LE heights; trailing unused samples in a row are +0.0. The file length is exact; 256 MiB source cap, 256 tiles per dimension, cells 8/16/32/64, scene renderer/geometry caps unchanged.
- On Linux the reader compares the regular open descriptor and name (device/inode/size/mode/mtime/ctime) before and after the selected reads and before returning the generated snapshot. The Linux output behavior is unchanged.
- On Windows x64 the atlas and destination must be on fixed local NTFS. Use direct relative or drive-absolute names; UNC, devices, alternate streams, traversal, reparse points on the atlas/destination paths and multi-link atlas sources are not supported. The adapter holds the opened directories and a no-write/no-delete-sharing input handle, verifies its identity, size and timestamps, and reads only by explicit byte offset. Use a new PNG destination; the same pinned source is rechecked before rename under the held destination directory. This is the synchronous headless route only; it does not enable Windows atlas viewing, editor streaming, or indexed packing.
- Only header and selected blocks undergo integrity checking. No mmap, scanning the whole source, networking, or claim of protection against a privileged concurrent writer. Changed/unreadable input, corrupt sample, unsupported route and output alias are typed refusals before PNG publication.

For the separate bounded read-only Linux window, see [Finite authored height viewport](finite-height-view.md). The ordinary editor does not infer a height atlas.

## Bake a finite authored window for indexed routes

On Linux x86-64, a separate explicit opt-in converts the named scene window to a new ordinary RZIMT1 archive:

```sh
rozzmodeling pack-indexed --scene terrain.scene.json --height-atlas heights.rzhf --out terrain.rzim
rozzmodeling render-indexed --atlas terrain.rzim --route visits.json --out visit.png
```

The native scene must have exactly one untextured, one-sided direct Terrain. Set `lod_pixels: 0` and `resolution: 8` or `16`. The RZHF1 cell count and exact chunk-size bits must match; the entire named window must lie within the source extent. `position` and the scalar material still come from the scene. The shared atlas grid supplies heights and its one-sample derivative halo supplies continuous seam normals. There is no resampling, automatic LOD, surface fitting, or procedural-height fallback. A 32-cell full-detail tile already has 1,089 vertices and exceeds the existing RZIMT1 1,024-vertex cap. Native window and both wire-format caps are unchanged.

Only tile world positions, authored normals, indices and the scalar material are written. No camera, light, height source or JSON are embedded. Tile ordinals are X-fastest, then Z, relative to `terrain_window.min_chunk`; camera, light and the one/two requested tile IDs are authored separately in `visits.json`. You can still add a supported existing static context on that route. The `.rzim` archive and routes use the same readers and viewer as any other indexed pack, without requiring the original RZHF1 file. This is a finite build step, not a way to stream or edit an arbitrary RZHF1 world in the viewer.

The producer keeps both opened source identities through the final guard against replacement/modification and publishes only a completed new file. Existing targets and source aliases are not replaced. Integrity checks cover the header and the whole records intersecting the requested window plus halo, not untouched parts of the atlas. The optional-pack receipt adds `terrain_window` and `height_atlas`; the latter counts actual requested logical bytes and retained height samples, not all geometry, renderer RAM, RSS or physical disk I/O. For one independently authored 3×2 test window the producer requested 18,264 bytes from a 3,407,884-byte source; 7,140 bytes of heights were retained. All six emitted tiles were byte-matched to an independent native surface, including seven shared edges. Rendering and composition were checked without a live display.

Reproduce pressure evidence with:

    python3 tools/verify_height_atlas.py PATH_TO_ROZZMODELING --baseline PATH_TO_OLD_ROZZMODELING --proof-dir proof-atlas

The tool writes every logical record of a 69,273,164 B file and authors the visible window and its halo with exact f32 values from an independent normal PLY export. Actual Linux debug child AS limit 50,331,648 B. Rendered 192×128. Ordinary R21, ordinary new and atlas new PNGs were byte-identical; independently decoded FFmpeg RGB matched, and a CRC-valid active region alteration changed pixels. Reported actual atlas I/O: 394 requests / 102,244 logical bytes, 68,644 B retained heights and 324 B staging. Peak atlas child RSS 14,688,256 B in this run, not physical I/O, whole-device RAM, or a speed or Windows claim. Loader sample/staging fields exclude tessellation scratch, generated geometry, rendering, and OS filesystem cache. An additional distant conventional-camera check retained matching pixels at 14,720 vertices / 27,360 faces instead of 17,424 / 32,768; selected read counts did not grow.
