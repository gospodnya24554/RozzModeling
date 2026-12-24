# Native GPU opaque PNG implementation plan

> Isolated Recovery19 development. No changes to MASK or normal/TANGENT support.

**Goal:** Render the existing static OPAQUE RGB(A) PNG UV0 subset through native wgpu; never silently flatten unsupported MASK or unsafe UVs.

**Architecture:** Share the bounded CPU decode, upload exact-size sRGB textures and a separate float32 UV stream. Ordered camera runs choose a shared per-image bind group; both opaque shadow passes still use the original one draw. Allocate a new textured batch under error scopes and only install it after validated submission. Do not retain old images across uploads once their work drains.

- [x] Confirm negative CLI behavior on the immutable prior binary using the mixed 3×2 and 2×3 RGB(A) fixture. Confirm actual software EGL/GL wgpu initialization separately.
- [x] Validate scene role and finite UV magnitude before staging, reject MASK, preserve existing headless refusal. Keep previous image caps and separate PNG/UV logical resident sizes.
- [x] Use one nearest/repeat sampler, LOD0 and sRGB texture-to-linear sampling; multiply only RGB by the existing linear material factor. Keep draws in source order, both shadow paths intact, old untextured vertex format unchanged.
- [x] Verify real Mesa pixel geometry, RGB(A), repeats, perspective clip, opaque-alpha behavior, fixed and soft shadows, CPU/native round trips, invalid MASK/UV failures, cold/warm resource replacement, and old frame parity. Vulkan, Windows and physical GPUs are untested unless separately measured.
