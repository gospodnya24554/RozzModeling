# Authored UV0 normal maps on static meshes

One embedded RGB8/RGBA8 PNG normal map may be used alone or alongside an
opaque base-color texture on an authored static glTF/GLB triangle mesh.
CPU raster and native offscreen GPU also support the same normal map alongside
binary MASK on that material. Both source roles pass their original RGB/alpha rules even when
they use a single shared PNG: sRGB RGB and linear alpha for base color,
raw RGB (ignoring alpha) for the normal map.
The normal texture requires UV0, repeat/nearest, authored unit NORMAL and
float4 TANGENT attributes with coherent orientation and a constant ±1 sign
within each triangle. There is no MikkTSpace generation. Tangent direction is
transformed as a vector, the normal as a covector; reflection flips the
authored sign once, independently of correcting triangle winding. UV seams
remain split. Each data texel must point forward (blue at least 128) and
normal strength is limited to [0,2]. The normal texture uses original raw
RGB bytes, ignoring its alpha and color-space chunks for glTF's normal role;
base color keeps the existing sRGB interpretation and MASK path.

The native scene stores an optional object `normal_texture` binding with
image index, strength and a bounded float4 stream. Existing mesh, mesh_packed
and mesh_compact encodings, positions, UV and vertex order remain unchanged.
The optional mesh_compact_uv encoding keeps the same authored float32 UV frame.
A bound object's command-driven geometry replacement is rejected so an old
frame cannot incidentally attach to a different mesh. Static GLB and
self-contained glTF preserve the original PNGs, UV0, strength and the
transformed authored basis. The separate role shares the existing 16-image,
768 KiB encoded and 1,048,576 texel scene budget, plus a 32768 authored
tangent vertex limit and existing 2 MiB native project cap.

CPU and native offscreen GPU cameras use the tangent-space map for
lighting. On CPU and GPU a MASK hole is rejected before normal-map sampling or
depth writes. On GPU this is a camera-only shader; it reuses the original
fixed PCF and contact-hardening blocker passes. Their coverage depends on the original
base alpha, and shadow positions and bias do not depend on normal-map edits.
The GPU uses nearest/repeat UV0 within
[-128,128]; wider repetitions remain on CPU. A GPU normal image is uploaded
as raw RGBA8Unorm (not the sRGB base-color format). The combined authored
color and normal GPU images are bounded to 4 MiB; the same PNG may need one
view/storage allocation per role and counts twice. This is separate from
the CPU encoded/decoded input budgets above. The optional f32 tangent
stream costs at most 512 KiB, and a normal-only draw may need a four-byte white
color texel. These are logical buffer sizes, not measurements of device memory.

The CPU editor's existing opaque-only geometry picking still refuses
declared MASK. Targets without native GPU support still reject GPU rendering. BLEND, explicit double-sided materials,
skinning, invalid/missing tangents and geometry-only exports remain outside
this profile. Offline CPU trace has a separate [single OPAQUE normal-map
option](trace-authored-normal-map.md); it does not support MASK or mixed maps. A metallic-roughness map on the same MASK
material remains unsupported.
There is no claim of complete PBR, procedural tangent generation, GPU FPS,
physical hardware, Vulkan or Windows validation for the GPU normal route.

The independent public check `python3 tools/verify_normal_map.py BIN` uses
synthetic marked texture bytes, exact GLB/glTF/native/compact roundtrips,
and independent CPU pixel probes decoded by FFmpeg, including clipped
geometry and zero-strength controls. It also verifies atomic refusals.
[Pre-feature authored tangent oracle](authored-tangent-oracle.md).

For a native GPU check on Linux software Mesa OpenGL:
`WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 MESA_SHADER_CACHE_DISABLE=true python3 tools/verify_gpu_normal.py BIN`.
This is separate from the CPU roundtrip witness. It compares the GPU shade
with independent uniform-normal geometry, including ambient clip/mirror
probes and physically tilted directly lit geometry in both shadow filters.

For independent CPU MASK+normal checks use
`python3 tools/verify_mask_normal.py BIN --proof-dir mask-normal`, then
`blender -b --factory-startup --disable-autoexec -t 1 --python-exit-code 1 --python tools/verify_mask_normal_blender.py -- mask-normal/factor-round.glb mask-normal/factor-round.gltf`.
These checks exercise physical holes, actual receiver shadows, the shared
sRGB/raw PNG, and reflected near clipping with both depth draw orders.

For the same-material GPU check on Linux software Mesa OpenGL:
~~~sh
export WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export MESA_SHADER_CACHE_DISABLE=true
python3 tools/verify_gpu_mask_normal.py BIN --proof-dir gpu-mask-normal
cargo test --locked --all-features gpu::mask_normal_tests::gpu_live -- --ignored --test-threads=1
~~~
This is separate from CPU and OPAQUE normal checks. The camera uses the same
integer alpha-byte condition as both sunlight passes. Only surviving
fragments read the raw normal map; it cannot change the caster shape,
shadow-receiver bias, or the GPU roughness floor.

## Заменить PNG без перестроения касательного базиса

Команда заменяет PNG-карту нормалей у одного выбранного объекта и пишет
отдельный проект. Файловая команда предусмотрена для Linux x86-64 и
Windows x64 с обычными путями на фиксированном локальном диске NTFS:

```sh
rozzmodeling texture-normal --scene room.scene.json --object panel --png panel-normal.png --out panel.scene.json
rozzmodeling render --scene panel.scene.json --out result.png
rozzmodeling export --scene panel.scene.json --out panel.glb
```

У объекта уже должны быть действующая авторская карта нормалей и готовые
UV0 на сохранённой статической сетке. Команда не добавляет касательные
и не перестраивает базис. Векторы касательных, знак ориентации,
масштаб карты, нормали и геометрия сохраняются. Выбранный объект в
режиме MASK не поддерживается этой командой; другие объекты и карты
не меняются.

Исходный PNG RGB8 или RGBA8 встраивается побайтно. В роли карты
нормалей RGB читается как данные, без преобразования sRGB; альфа не
влияет на направление. Синий канал каждого пикселя должен быть не ниже
128, даже когда этот PNG уже используется другим слотом. Существующие
бюджеты и безопасная запись в новый файл те же, что у [цветовой
карты](base-color-binding.md). Не изменяет исходные файлы, не
перезагружает карты в открытом окне и не меняет поведение обычной трассировки. Для финального CPU-кадра с
одной непрозрачной картой используйте отдельный
[`--authored-normal-map`](trace-authored-normal-map.md).

Воспроизвести сравнение CPU со старой сборкой и сверить исходный PNG,
масштаб и f32-касательные внутри GLB:

```sh
python3 -B tools/verify_normal_binding_release.py ENGINE FROZEN_ENGINE NEW_DIRECTORY
```

Проверка типов для Windows не подтверждает запуск на Windows. Для
нативной проверки на NTFS предусмотрен `cargo test --locked --test normal_texture_cli`.
