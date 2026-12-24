# Switchback stock top artwork

These are original procedural color maps: warm chest slashes, cool rear
chevrons, and quiet seams with short staggered stitches. No source pictures,
fonts, marks, or external assets were used. The artwork and its generation
script are dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
This does not change the license of the body, rig, or garment geometry.

Both textures use the existing `stock_athletic_top_uv_v1` chart without any UV
changes. Chart rectangles keep their offsets from the top left. One 64px
texel cell maps to one aligned 4×4 block at 256px; the whole outer cell ring
and gutters use one identical cloth color. The shoulder and side islands
keep subtle interior details and join the same color at their boundaries.
The 64px file is the same art, averaging each 4×4 block in linear light
and rounding back to sRGB, not another design or a nearest-neighbor shrink.
These are opaque RGB8 base-color PNGs, not normal or material maps.

| File | Bytes | SHA-256 |
|---|---:|---|
| `stock-top-detail-256.png` | 26,835 | `5cadeaaf7852c002127c769c437ed8f0850910cdf0344a56f58a76d8f3bf031f` |
| `stock-top-detail-64.png` | 3,012 | `e6fd01047b17657b16ccb5ae9a7f9003a2e0f0f8bab1eb60defadf197c5a0258` |

Use `python3 tools/make_stock_top_detail.py` from the repository root to
reproduce and compare both outputs without writing. Add `--write` to replace
just these example files. This tool uses only the Python standard library.
Byte equality was checked with Python/zlib 3.12.16/1.4 and 3.13.5/1.3.1.
The compressed stream can depend on the zlib implementation; hashes for
the decoded row-major RGB8 bytes (256/64 respectively) are:

- `d77f82f949f4cbe1f859352b4f2af3290cb34c869c8b3c5867dc2069fd5ec86c`
- `41dd36e9d55d3b6dee35a3b602bdaf405c99f8b5393bee3fd7df10e6eb6947c2`
