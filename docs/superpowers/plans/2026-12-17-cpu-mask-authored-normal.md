# Binary MASK and authored normal map on one static CPU material

**Scope:** R50 existing embedded RGB8/RGBA8 UV0 nearest/repeat, static
triangles with the original valid NORMAL/TANGENT frame. Accept MASK with
normal texture in CPU preview and native/static GLB and text glTF. Keep
other material and every geometry limit, same source bytes, both roles'
validation, and original count/decoded storage. BLEND, double sided,
skinning, normal+MASK on GPU or trace and MASK+metallic data are unchanged.

- [ ] Observe exact old CLI refusal before production edits, with valid
  cutoff factor, an explicit PNG alpha boundary, and previous destination.
- [ ] Remove only the alpha/normal exclusion from GLB reader, native
  validator, CPU preflight and static GLB/text layout. Material fields
  already serialize independently. Keep a separate GPU pre-adapter error.
- [ ] In the authored-normal camera span accept base MASK alpha before
  sampling/shading normals and before writing camera depth/RGB. Do not
  touch the light raster or shadow key logic. Keep one shared f64 UV sample,
  and independent base sRGB/alpha and raw normal semantics.
- [ ] Pixel witness with physical holes and independent baked world normals,
  explicit linear/sRGB alias, equality/default/0/over-1, clipped mirrored
  foreground/background both orders, nonzero normal contrast, real receiver
  shadow and warm/cold cache bytes. Verify GLB/text/native/compact roles and
  Blender importer graph, previous OPAQUE normal and MASK proofs. No
  compiler until the root grants an exclusive slot.
