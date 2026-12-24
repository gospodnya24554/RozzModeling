# Native GPU authored normal-map implementation plan

> **For agentic workers:** Execute this isolated source-only until the compiler slot is granted. Run RED before production changes and have the parent review cumulative integration.

**Goal:** Apply bounded OPAQUE authored tangent-space PNGs in native GPU cameras without changing sunlight or old untextured/PNG/MASK paths.
**Architecture:** Material-role preflight and compact vertex order share the existing scene/batch. Dedicated camera variants read raw normal data; authored normals still define shadow projection.
**Tech Stack:** Rust, wgpu 31 WGSL, headless/private software OpenGL Mesa & FFmpeg.
**Spec:** `docs/superpowers/specs/2026-12-17-gpu-authored-normal-design.md`.

- [ ] `tools/verify_gpu_normal.py`: verify deliberate normal-bearing baseline refusal, then independently bake uniform geometry reference normals for both raw/sRGB and mirrored charts. Use same PNG twice as a role-alias witness; preserve close eye/near plane invariants. Add drop-before-save GPU UV/duplicated-role budget negatives.
- [ ] `src/gpu_paint.rs`, `src/texture.rs`: validate image/frame/UV and dual-role budget; retain per-role texture resources and exact f32 tangent/scale for only authored normal vertices. Write unit assertions for source order and compact index/UV addresses.
- [ ] `src/gpu.rs`, `src/gpu.wgsl`, `src/gpu_entry.rs`, `src/main.rs`: pass preflight to scene upload, validate new fixed/soft camera programs in existing transaction, leave both sunlight programs unchanged and original authored normals as shadow receiver basis.
- [ ] Prove exact native GL analytic witnesses and raw unchanged blockers, no-adapter typed rejection, normal-only and base+normal, repeat/mirror/near coverage, upload rollback, 1× draw, plus original OPAQUE/MASK/CPU/headless witnesses and all-feature/lint. Do not claim performance or platform support from these.
