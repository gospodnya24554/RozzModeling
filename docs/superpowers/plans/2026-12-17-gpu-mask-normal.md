# GPU Binary MASK and Authored Normals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Draw the same static authored normal and binary MASK material offscreen without losing holes or shadows.

**Architecture:** One independent camera-only material class. Reuse both MASK sunlight passes, the normal vertex path and the normal material texture layout. Validate the shader variants in the existing upload transaction; obtain per-frame bindings only for a drawn slot.

**Tech stack:** Rust, wgpu/WGSL, Linux software Mesa GL, FFmpeg.

## Constraints

- Same embedded RGB8/RGBA8 PNG, nearest/repeat UV0 ±128 and the current 4 MiB
  transfer-role budget. Two physical views when color and raw share an image,
  no new images or tangent/cutoff buffers. Their original roles do not change.
- Use the existing integer first visible alpha byte, reject before normal
  sample and depth, retain the geometric plane for shadow receiver bias.
- No human editor, trace, BLEND, double-sided, MR+MASK, physical GPU,
  Vulkan or Windows changes or fallback claims.
- Raw Rust test depth probe uses a test-only 1× retained depth attachment;
  shipping camera targets still use transient depth and discard.

## Test-first stages

- [x] Prove RED on an immutable preceding binary: a valid combined scene
  reaches the typed pre-adapter rejection; previous output survives.
- [x] Exercise physical mask removal, exact rear at both draw orders, active
  normal signs, reflection through the near plane, both types of receiver
  shadows, identical color/raw PNG and original static GLB/glTF bytes.
- [x] Reuse the original fixed/light-blocker programs. In the camera branch,
  bind the existing normal view and cutoff, test alpha before authored normal
  sampling, retain the original PBR floor and geometric visibility bias.
- [x] Check the actual camera depth attachment and raw blocker RGBA under Mesa.
  Calibrate the nearest depth comparison against known clears; do not change
  the shipped transient depth path. Compare earlier camera PNGs byte for byte.
- [ ] Repeat the all-features and native verification on the cumulative source.

## Review focus

- A legal same-image alias consumes one encoded source and two GPU views,
  not two uploads per use; one more texel past the GPU role ceiling fails.
- Mutating only normal RGB/strength changes shading, not either shadow path.
  Alpha, its factor, the cutoff and UV edits invalidate actual coverage.
- Retain separate per-draw cutoffs for adjacent runs sharing the same maps.
- A completed switch to an old scene drops the combined camera entries;
  rejected update retains the old batch and programs.
