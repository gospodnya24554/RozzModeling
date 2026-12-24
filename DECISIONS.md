# Decisions

1. Start with one focused crate in a Cargo workspace. Split by independently useful capabilities, not by prospective names.
2. Keep a driver-independent render path. A hardware backend must not be required to open or edit a project.
3. Prefer deterministic generators and indexed meshes. Keep procedural descriptions separate from cached runtime geometry.
4. Agent input is versioned JSON with a bounded edit vocabulary, not shell scripts. The caller decides which local input and output paths are available.
5. Give performance numbers a command, a scene, a sample count and a platform. Never infer real-hardware FPS from a software adapter or virtual display.
6. Budget the scope by working increments. A demo scene, shader or binary does not constitute the 12-stage engine in the PDF.
7. Terrain streams procedurally generated chunks; no opaque disk cache or on-disk project mutation in the live viewer. Keep old geometry visible during regeneration.
8. Geometry rating counts faces passing explicit checks. It is not a beauty score. Compare images separately and only on matched inputs.
9. Keep the compact CPU window as default and keep offline render and GPU timings separate from window responsiveness.

10. The optional external two-weight static snapshot blends the per-joint
    inverse-transpose directions separately from positions (Khronos Sample
    Renderer convention). It refuses nearly canceled directions instead of
    inventing replacement normals. This is not a stored rig or playable clip.
