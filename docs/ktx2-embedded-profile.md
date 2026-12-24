# Embedded KTX2 data reader (standalone)

`src/ktx2_embedded.rs` accepts one bounded, uncompressed KTX v2 profile; it is
not a general KTX decoder or a renderer. The entry point takes a borrowed slice
containing **exactly one complete KTX2 document**. Its output borrows all pixel
data and the original key/value bytes; there are no heap allocations. No URI
downloads, pixel reorientation, gamma conversion, premultiplication, or mip
synthesis are performed.

- 2D, non-array, single face, vkFormat 43 (RGBA8 sRGB), typeSize 1, no
  supercompression or global data; canonical Khronos basic DFD v2 only:
  RGBSDA, BT.709 primaries, sRGB transfer, straight alpha, linear alpha sample.
- At least one explicitly supplied level; complete and partial authored
  pyramids accepted. Three example dimensions: 5×3 → 2×1 → 1×1. The index is
  largest first; on-disk pixels smallest first. Returned levels are indexed
  largest first and remain byte-for-byte identical to each on-disk stream.
- At most 1024 pixels per edge, 262144 base texels, 2 MiB total file, 16 KiB
  metadata. No untrusted offset is used for seeking or allocation.
- Empty KVD or strictly ordered, well-formed `KTXorientation=rd`,
  `KTXswizzle=rgba`, and/or UTF-8 `KTXwriter`. Original metadata is exposed.
  Missing orientation remains **unspecified** at this API; explicit right/down
  is reported separately. Unknown metadata, alternate orientations/swizzles,
  non-BT.709 primaries, alternate DFD encodings, premultiplied alpha,
  levelCount=0 (runtime mip generation), and all compressed formats are not
  supported. This is **not** support for glTF `KHR_texture_basisu`.
- Errors distinguish malformed/unreadable input, features outside this
  narrow profile, and resource limits.

## Test

No dependencies are needed:
```sh
rustc --edition=2021 -D warnings --test src/ktx2_embedded.rs -o /tmp/rozz-ktx2-test
/tmp/rozz-ktx2-test
```

`tools/make_ktx2_fixture.py` builds the 316-byte marker fixture. It deliberately
encodes visible RGB behind zero alpha and independently colored authored mips.
Its SHA-256 is
`107d83c44dfa119fa46324deef2c26a5ec1a38f3f4ae78a3041fe6140630019d`.
The other, 388-byte, fixture was written by Khronos KTX-Software 4.4.2;
SHA-256 `10735f549568f1de1919721f5796f258a858f95b512a88759946df75cc356825`.

Optional independent verification with the official `ktx` 4.4.2 CLI:
```sh
d=$(mktemp -d)
python3 tools/make_ktx2_fixture.py "$d/hand.ktx2" --raw-prefix "$d/in"
ktx validate "$d/hand.ktx2"
for n in 0 1 2; do
    ktx extract --raw --level "$n" "$d/hand.ktx2" "$d/ref-$n.rgba"
    cmp "$d/in-$n.rgba" "$d/ref-$n.rgba"
done
ktx create --raw --format R8G8B8A8_SRGB --width 5 --height 3 --levels 3 \
  --assign-tf srgb --assign-primaries bt709 --assign-texcoord-origin top-left \
  "$d/in-0.rgba" "$d/in-1.rgba" "$d/in-2.rgba" "$d/official.ktx2"
ktx validate "$d/official.ktx2"
cmp "$d/official.ktx2" tests/fixtures/ktx2-khronos-4.4.2-rgba8-srgb-5x3.ktx2
```
The verifier and its binary distribution are not part of the module or fixtures.
The pinned [official release](https://github.com/KhronosGroup/KTX-Software/releases/expanded_assets/v4.4.2)
Linux x86-64 .tar.bz2 SHA-256 was
`a8781bad05f9624edbf910b7f258cd0a4ba7d3e63b49ecc0a0ab440bf6a0a245`.

[KTX spec v2.0.4 §§3–5](https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html),
[canonical format mapping](https://github.com/KhronosGroup/KTX-Software/blob/v4.4.2/external/dfdutils/vk2dfd.inl),
[canonical DFD fields](https://github.com/KhronosGroup/KTX-Software/blob/v4.4.2/external/dfdutils/createdfd.c),
[Vulkan registry](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/include/vulkan/vulkan_core.h),
[glTF KHR_texture_basisu format boundary](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_texture_basisu).

## Separate local-file conversion command

`texture-convert --asset FILE.ktx2 --out FILE.png [--mip N]` reads one bounded
complete input, selects an authored level (default 0, the base), and passes the
borrowed RGBA8 byte slice directly to the existing streaming PNG writer.
The PNG includes an sRGB chunk (perceptual intent) and exact unassociated alpha
samples; it does not carry the other mips or generic KTX key/value data.
Output is atomically published only after successful validation and encoding.
Existing unrelated outputs can be replaced; the original texture is not.
No scene, window, GPU, or network is involved. The shell-visible JSON lists all
authored level numbers/dimensions in logical order, selected level, explicit
orientation if present, and the source metadata size. It does not claim that
other mips or metadata were copied. No material importer or viewer is implied.

Independent black-box check against both fixtures, using a standard-library
PNG scanline decoder (no PNG/KTX dependency):

```sh
python3 tools/verify_texture_convert.py path/to/rozzmodeling
```

Failure cases preserve existing files. CLI errors use `ktx2_invalid` for bad
structure, `ktx2_unsupported` for out-of-profile data, `input_too_large` for
resource limits, and `mip_out_of_range` for unavailable authored levels.

## Reverse conversion: explicit sRGB PNG into one KTX2 level

`texture-convert --asset FILE.png --out FILE.ktx2` stores one authored base
level in uncompressed `VK_FORMAT_R8G8B8A8_SRGB` KTX2 with `KTXorientation=rd`.
It neither resamples nor builds mipmaps. Non-interlaced static 8-bit RGBA keeps
all four channels exactly, including RGB under transparent pixels. Non-interlaced
8-bit RGB keeps RGB exactly and adds opaque alpha (255). No other input layout
is accepted; `--mip` applies only to KTX2 inputs.

PNG must explicitly declare `sRGB`. Optional `gAMA` and `cHRM` chunks must be the
standard sRGB fallback values. Untagged or gamma-only PNGs, conflicting color
tags, ICC/cICP profiles, animation, palette, grayscale, interlace, 16-bit, color-key
transparency, other ancillary chunks, and trailing data are not supported.
We validate chunk CRCs, the zlib checksum, and the exact decompressed scanline
count. The input is limited to 2 MiB, 1024 pixels per edge, 262144 texels total,
and at most 4096 chunks after IHDR. PNG metadata such as rendering intent is
not put into KTX key/value records; intent is reported as a number in the CLI
JSON. Effective sRGB color and orientation are explicitly represented by the
KTX descriptor/metadata. The pixel data is written without a second full-frame
copy. The output is atomic and no metadata is retrieved from external files.

`png_invalid` indicates structural/checksum failure, `png_unsupported` an image
outside this narrow profile, and `input_too_large` a resource limit.
The existing `texture-convert --asset FILE.ktx2 --out FILE.png [--mip N]`
direction is independent of these PNG input restrictions.

```sh
python3 tools/verify_png_to_ktx2.py path/to/rozzmodeling
# Optional independent validation with an existing official Khronos CLI:
python3 tools/verify_png_to_ktx2.py path/to/rozzmodeling --khronos path/to/ktx
```

[PNG 3 chunks and color metadata](https://www.w3.org/TR/png-3/),
[PNG 3 filtering](https://www.w3.org/TR/png-3/#9Filters).
