# Embedded CPU metallic-roughness data for static OPAQUE meshes

Preserve one standard glTF metallicRoughnessTexture (RGB8/RGBA8 embedded PNG,
UV0, nearest/repeat) through native JSON, GLB, and one-file textual glTF.
The role can stand alone or accompany the supported OPAQUE base and authored
normal textures. No other new material slot. G is linear roughness, B is
linear metallic; multiply by the original [0,1] factors, ignore R/A and
gamma metadata for this role. Base RGB is still sRGB. The original PNG
bytes and factors, including roughness below .04, roundtrip unmodified;
the existing CPU .045 BRDF floor remains a display decision only.

Use a native optional image reference and share the existing bounded decoded
pixel storage/cache. Add a role-aware CPU camera path after a depth test;
do not make metallic/roughness part of occlusion, position, depth writes or
shadow certificates. Explicitly keep the existing typed refusal for MR+MASK
on one material and for BLEND, GPU, trace, animated or geometry-only output.
Apply existing total image, texel and native project caps. No new vertex
or per-pixel auxiliary buffers, no throughput or platform claim.
