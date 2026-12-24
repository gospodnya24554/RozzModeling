# RozzModeling Vertical Slice Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Deliver a measured and reproducible editable 3D rendering loop.
**Architecture:** Versioned scene → indexed generated world geometry → reusable renderer → native viewer and headless tools. Keep hardware acceleration independent of the reference path.
**Tech stack:** Rust Stable, Cargo, glam, serde, minifb, PNG.
**Spec:** docs/superpowers/specs/2026-12-16-vertical-slice.md

## Execution
- [ ] Scene: deterministic island and ordinary geometry, finite validated material/camera/light values, bounded inputs and indexed allocations, atomic JSON edits.
- [ ] Renderer: transform, clip and rasterize depth-tested geometry; direct energy-aware material and shadows; reusable bounded pixel and shadow storage.
- [ ] Viewer: native camera input, measured frame/RSS display and idle behavior, capture, smoke-test exit path.
- [ ] CLI: scene inspection, commands, observable image output, measurement, structured validation errors.
- [ ] Verify: formatting, lint, full tests, release build, native and headless entry points, portable deliverables.
- [ ] GPU: if usable, prove adapter and output, compare results without presenting software adapter metrics as hardware metrics.

## Review focus
- Oversized scenes, dimensions or edits reject before expensive allocations.
- Failed command batches do not shift prior scene state.
- Geometry in front of the camera works when triangles cross the near plane.
- The same seed and parameters remain deterministic.
- Repeated rendering retains working buffers; idle does not continuously draw.
