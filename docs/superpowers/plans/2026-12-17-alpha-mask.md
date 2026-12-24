# Static base-color cut-out implementation plan

> Implement this in the isolated Recovery12 lane using superpowers:executing-plans.

**Goal:** Make a bounded glTF MASK texture survive native save, paint/cast visible holes on CPU, and re-export to GLB without losing its metadata or original bytes.
**Architecture:** `texture::Mask` holds the float32 alpha factor and cutoff and tests an 8-bit alpha sample. Camera and light rasterization share UV-plane helpers. The shadow cache matches camera-independent geometry plus mask-specific weak image identity, parameters and exact UVs.
**Stack:** Rust 1.90+, existing glam/png/serde; no dependency, unsafe, or budget changes.
**Spec:** `docs/superpowers/specs/2026-12-17-alpha-mask-design.md`.

- [x] Verify original fail-first CLI on the archived Recovery12 baseline and record the positive geometric controls.
- [x] Extend import/scene/export to round-trip MASK using `Binding::alpha_cutoff: Option<f32>`; reject invalid sizes/references/mode/cutoff, including unsupported tRNS. OPAQUE JSON/GLB remain byte-identical. Verify cutoff 0.5 (omitted), 0, fractional equality and >1, plus RGB alpha=1.
- [x] Gate camera depth and actual shadow writes with the same alpha rule. Verify perspective and clipped UVs plus receiver visibility against independently authored holes and shadows. Leave legacy opaque spans unchanged.
- [x] Add exact mask-aware cache keys with weak image identity, per-mesh cutoff/factor and per-vertex UV snapshots only for masked meshes. Reuse one Renderer to mutate each component, compare warm/fresh draws, and force clipping coverage. Verify RGB-only edits can reuse the shadow map.
- [ ] Update machine-readable schemas and docs; test rejected formats using a sentinel output. Run complete feature tests, lint, fmt, CLI, independent FFmpeg and Blender checks; coordinate linked compile with parent. No hardware performance or Windows claims.
