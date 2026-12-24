# Stock athletic top in the editor

Open the bundled example to preview the stock top. Make a copy first if you want to keep your own changes:

    rozzmodeling window --scene examples/human-stock-top.scene.json

Select the stock character, then choose a **Top color** swatch in the inspector. This changes only the top, not the character's skin color. Undo and Redo work with the color change. Use Save to keep the new color in the scene.

The scene explicitly attaches this stock top to one undeformed stock character at the origin. There is no attach/detach tool or general garment texture editor in this mode. In the inspector, use **Bind**, **Walk key 40**, or **Run key 45** to preview three held poses on that same character. The last two are individual frames at approximately 0.661 s and 0.743 s. Use **Play Walk** or **Play Run** to loop through the authored keys. **Pause** holds the last submitted pose, and **Bind** restores the original position. Playback uses discrete keys without interpolating between them; it can skip keys when the editor falls behind. There is no arbitrary time selection or cloth simulation. Starting, changing or pausing playback does not modify the document; saving preserves the top color, and reopening returns to Bind without starting playback.

The color, held-pose and playback controls require the Linux X11 input path. On other backends, the editor can display the static garment scene when supported, but does not offer these controls. Automated input and CPU display checks use an offscreen fixture, not a live window.

The separate `export-animation --stock-athletic-top` mode still supports the original stock scene without the editor attachment. It does not import the editor color or export the attached editor scene.

## Import a top texture from the command line

The standalone command supports Linux x86-64 and Windows x64 on a direct fixed local NTFS drive. Use an opaque square sRGB PNG at 64 × 64, 128 × 128 or 256 × 256. The included pattern is a self-authored example:

    rozzmodeling stock-top-texture --scene examples/human-stock-top.scene.json --png examples/stock-top-pattern-64.png --out my-textured-top.scene.json
    rozzmodeling window --scene my-textured-top.scene.json

Choose an output path that does not exist. This leaves both original files untouched and embeds the PNG in the new scene. Use direct local paths; Windows rejects UNC, traversal, device paths, alternate streams, directory reparse points and linked input files. Windows holds both input files through validation and checks their names and identity again before publishing the new project without replacement. This does not enable the separate F8 reload or in-window editing controls on Windows. You can move the new scene to another directory or remove the loose PNG and still open the scene. The existing top color multiplies the texture in linear color. The body material is not textured by this command.

The frozen chart uses a 64-unit reference grid. At 64 × 64, the grid cells below are literal texels; scale the entire layout and its gutters by 2 or 4 for the larger textures. The engine does not resize the PNG. These inclusive, zero-based ranges are measured from the top left:

- Front: x 3–28, y 3–40.
- Back: x 35–60, y 3–40.
- Sides: x 3–13 and x 18–28, y 47–60.
- Shoulders: x 34–44 and x 49–59, y 47–60.

The default 64 example remains the lightest choice. The paired `stock-top-detail-256.png` and `stock-top-detail-64.png` examples use the same self-authored artwork; the 64 control averages the artwork in linear light. Source PNG limits are 256 KiB for 64 and 128, and 272 KiB for 256. Existing scene-wide budgets still apply. Textures load on scene open. The [manual F8 reload](stock-top-live-reload.md) replaces the already embedded PNG without reopening; it is not automatic streaming.

This command imports into a new scene, not through an in-window file chooser. The manual F8 reload is separate and is undoable. The explicit textured GLB export works on the committed project;
the older untextured stock export stays unchanged:

    rozzmodeling export-animation --scene my-textured-top.scene.json --actor adult_manikin --clip walk --fps 60 --stock-top-textured --out walking-top.glb

Use `--clip run` with a different output for running. The GLB embeds the
original PNG in the file, with the editor tint and unchanged stock UV
chart. Only the exact stock actor and its attached top are exported, not
room geometry, other models, or terrain. Each file contains one clip, one
skin, an untextured body and one OPAQUE textured garment. The 40 UV-seam
rows copy the same bind and skin data; they do not add bones. Use a
different output path from the source project. No loose PNG is required
once the native project was saved. This is not a general textured
animation exporter. This exact stock profile has a separate
[opt-in round trip](import-stock-animation.md#штатная-майка-со-встроенной-текстурой).

For the reproducible offscreen comparison, run the ignored
`authored_detail_motion_and_close_quality_witness` test in release mode.
It compares the two versions of the same art at one chest close-up and
12 whole-character Walk/Run poses, against a three-times-resolution
reference sampled in linear screen color. On this art and fixture the
larger image reduced error on the close-up and on every sampled motion
frame. This is not a guarantee against shimmering for arbitrary art.
For a matched render-time comparison, run the existing
`stock_top_cpu_same_work_replay` with `RM_REPLAY_STOCK_DETAIL=64` or
`256`. Leave that variable unset to replay the original 64 pattern.

For the included 256px example, an independent Blender importer check is
available on systems with Blender installed:

    blender --background --factory-startup --python-exit-code 17 --python tools/verify_stock_top_textured_blender.py -- walking-top.glb examples/stock-top-detail-256.png Walk

Use the equivalent `Run` argument for a run export. The check looks for
the packed image and actual garment-vertex changes at two evaluated
animation times. The editor and exporter do not require Blender. This
private/offscreen validation doesn't establish Unreal Engine or Windows
behavior.

For exact data readback, export the same clip from the untextured stock
human with `--stock-athletic-top`, then compare that file with the
textured GLB and the committed native project:

    python3 tools/verify_stock_top_textured.py --legacy walk-untextured.glb --textured walking-top.glb --scene my-textured-top.scene.json

This compares the frozen garment and atlas tables, the embedded PNG,
the body and all emitted tracks against the untextured control. It does
not replace a general glTF conformance validator.
