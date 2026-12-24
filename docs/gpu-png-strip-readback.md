# GPU PNG: bounded strip readback

With the `gpu` feature and a compatible wgpu adapter:

```text
rozzmodeling render --scene example.scene.json --backend gpu --width 1920 --height 1080 --gpu-png-strip-readback --out frame.png
```

This opt-in changes how the existing **offscreen GPU PNG** is transferred, not
what is drawn. It uses the same scene, camera, shaders, color format (sRGB
RGBA8), antialiasing and shadow settings as ordinary GPU PNG capture. It
renders once. Ordered full-width strips of the resolved image reuse one mapped
staging buffer and are fed to the existing streaming PNG encoder row by row.
The padding at the end of each copied row is not written to the file. The
finished PNG is atomically published by the usual output writer.

At 1920×1080 a 7680-byte row allows 136 rows per strip. The one staging buffer
is 1,044,480 bytes instead of 8,294,400 bytes for the ordinary padded full
readback; eight transfers cover the frame, including a 128-row tail. Smaller
frames may already fit in a single strip. The GPU render targets and the
encoder's small working buffers still exist. The cap applies only to the
renderer-owned readback buffer, not process RSS, driver allocation, physical
VRAM, or device/OS transfer internals. Sequential mapping can take longer
than ordinary capture.

The opt-in JSON field `gpu_png_strip_readback` reports the row pitch, rows per
full strip, strip count, staging buffer size, and corresponding ordinary
full-frame padded size in bytes. No flag changes the legacy default. The flag
is not accepted on CPU, JPEG, bench, trace, MCP, or the native window route;
it does not add support for previously refused scene/material types. It is
not presentation or display FPS measurement.
