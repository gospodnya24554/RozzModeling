# Embedded PNG Opaque Base Color Implementation Plan

> Use test-driven development. Implement and verify this in an isolated workspace.

**Goal:** Preserve a static GLB primitive's embedded opaque base-color PNG through native JSON and GLB re-export and paint it in the CPU preview.

**Architecture:** texture.rs owns encoded image, cheap checked metadata and shared lazy bounded RGB/RGBA decode. Object and generated Mesh carry an optional binding, leaving numerical Material copyable. The importer validates the BIN image/texture/sampler graph and caps before full decode; exporter links original aligned PNG bytes. CPU clipping and perspective rasterization carry UV0; unsupported render backends and material variants reject explicitly.

**Constraints:** RGB8/RGBA8 static PNG bufferView only; no URI (including Data URI), missing/alternate TEXCOORD_0, alpha blending/mask, dual-sided, secondary maps, or texture-transform extensions. Optional sampler means repeat and local nearest filtering; accept explicit repeat+nearest. Retain opaque alpha bytes/factor unchanged and sample RGB only. Max 16 textures/images; width/height 1024, 262144 texels per image and 1048576 texels plus 768 KiB original encoded bytes per scene. Native JSON 2 MiB limit unchanged. No unsafe or new dependency. Preserve old payloads when the scene has no textures.

- [x] Run python3 tools/verify_embedded_png.py with baseline binary; expect import refusal for valid BIN input.
- [x] Implement binary- and native-JSON image/sampler validation and preserve image bytes in GLB round trip. Keep malformed scenes atomic.
- [x] Carry UV through clip intersections and use perspective-correct interpolation in CPU spans. Decode sRGB before multiplying by authored factor.
- [x] Reject trace and wgpu until those backends sample the texture.
- [x] Run witness, Cargo fmt, relevant CLI tests and standard suite when coordinated. Report measured values and exact base/patch.

Independent Recovery08 integration gate: all-features tests, rustfmt, Clippy -D warnings, FFmpeg pixel readback, Blender's glTF importer, signed UV/native/USDA regression witnesses. Windows and hardware GPU are separate gates.
