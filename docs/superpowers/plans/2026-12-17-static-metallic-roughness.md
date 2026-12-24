# Static OPAQUE CPU metallic-roughness implementation plan

> Isolate this plan and observe CLI RED before production edits. Do not use Cargo until the shared compiler slot is granted.

**Goal:** Preserve a single standard data-role texture and authored factors in static conversion, and apply exact G/B inputs in the CPU shader.
**Architecture:** One optional image binding; existing storage and shared role budget. No shader changes outside the CPU camera renderer.
**Spec:** `docs/superpowers/specs/2026-12-17-static-metallic-roughness-design.md`.

- [ ] Readable RED: `tools/verify_metallic_roughness.py` against exact incumbent, with one valid OPAQUE MR GLB and old native output preserved.
- [ ] `src/{texture,scene,import_glb,glb}.rs` and JSON schemas: retain original factors and image orientation/references; add MR to normal/base image dedup and all non-supporting output guards.
- [ ] `src/render.rs` only: use the existing f64 repeat/nearest UV, G/B raw, factors after sampling, existing BRDF floor, no sun/depth change; handle normal+MR and no-base MR without changing previous paths. Test same-renderer shadow identity.
- [ ] Native source proof: 3×2 asymmetric data vs independently tessellated scalar factors, same-image color alias tested vs sRGB-wrong and G/B swapped controls, unequal 2×3 color footprint and mirrored near clip, RGBA ignored channels, exact low factors + PNG hashes through JSON/GLB/textual glTF. Reject bad profile, GPU/trace/export role before replacing output. Run a Blender readback and old byte parity.
