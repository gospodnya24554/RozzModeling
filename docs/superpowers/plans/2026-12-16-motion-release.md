# RozzModeling 1.1 release verification plan

1. Render optics gallery with fixed and adaptive sampling against a longer independent reference. Verify deterministic output, HDR and actual GPU captures with supported adapters.
2. Check all four character clips through export and playback. Validate GLB with Khronos. Require motion at low export FPS, clean loop boundaries and predictable memory.
3. Drive the camera across live terrain boundaries. Check retained meshes while jobs run, deterministic seams when returning, bounded allocations and safe world limits.
4. Verify triangle score, transparent PNG handling and MCP previews across angles. Prospective validation must not commit scene changes.
5. Run formatting, strict Clippy, headless and all-feature Linux tests, native window smoke/input, and Windows x64 release build. Exercise staged deliverables and verify the single ZIP. State Windows and hardware coverage without extrapolation.
