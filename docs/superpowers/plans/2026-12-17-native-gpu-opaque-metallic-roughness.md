# Native GPU static OPAQUE metallic-roughness implementation

**Scope:** same bounded UV0 RGB(A)8 PNG role as the CPU/static glTF route.
Existing albedo, MASK and normal draws, caster depth, receiver bias and the
Sun/SunWithBlockers shader functions must stay unchanged. No trace or platform
claims. Isolated copies only; get the shared compiler slot first.

- [ ] Red against exact R46: valid CPU metallic-roughness import, hardware-independent native refusal with prior-file bytes preserved.
- [ ] Extend native plan's unique encoded/decode and per-transfer-format budgets. Once per raw RGBA8Unorm if either a normal map or metallic-roughness PNG shares exact bytes; separate RGBA8UnormSrgb when used as base. Keep current 4 MiB authored image residency. Reject UV >128, malformed/frame/alpha and totals before requesting adapter.
- [ ] Specialize two camera shader families: MR only and authored normal+MR. Base texture or shared white texel, optional authored tangent stream, one nearest/repeat UV0. Preserve exact source assets, existing packed GPU factors, alpha behavior and both sunlight draw orders. Apply G/B before the existing GPU BRDF floor, no CPU floor duplicated.
- [ ] Confirm fixed/contact and 1×/4× Mesa correctness: independent tessellation with scalar factors, 1 RGB code maximum, opaque neutral data exact, separate below-floor and above-floor distinguishability with faint sun, true depth and blocker readback, warm rejection and byte-identical prior PNGs.
