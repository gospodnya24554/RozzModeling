# Static OPAQUE metallic-roughness PNG data

`pbrMetallicRoughness.metallicRoughnessTexture` accepts one embedded RGB8
or RGBA8 PNG with UV0, nearest and repeat. G/255 multiplies the authored
roughness factor; B/255 multiplies metallic. R and A and the PNG's color
metadata do not affect this data role. The same PNG, when bound separately as
base color, still receives sRGB decoding there. Normal maps can coexist on
supported authored OPAQUE meshes. No occlusion/emissive map or other
material extension is added.

Use `"metallic_roughness_texture":{"image":0}` in native scenes. Shared CPU
budgets remain 16 images, 768 KiB encoded, 262,144 texels per image,
1,048,576 combined texels, and a 2 MiB native project. The original image and
both float32 factors in [0,1] are retained in both static GLB and textual
glTF. The CPU raster BRDF retains its 0.045 roughness minimum, applied only after
sampling and multiplication. Camera depth and the shadow map remain based
on unchanged geometry and existing base-alpha coverage rules. The [CPU tracer](trace-metallic-roughness.md) supports this OPAQUE data role without normal maps. Animated and geometry-only export do not support it; these paths fail
before replacing the destination. BLEND and MASK on the same material are
outside the profile. An existing MASK material on a separate mesh is unchanged.

The offscreen GPU also samples this static OPAQUE data using raw RGBA8Unorm
and its existing 16-bit packed raster material factors. It multiplies the
G/B inputs before the GPU BRDF roughness floor of 0.045. Color textures use
a distinct sRGB allocation, but normal and metallic-roughness data can share
the same raw allocation when the PNG bytes match. The GPU limit is 4 MiB for
the sum of authored color and raw-format images, in addition to the existing
UV0 range of [-128,128]. The small white sampler fallback is four bytes and
normal-map frames retain their own existing bound. Texture alpha in OPAQUE
does not change either camera or shadow depth. Rendering an invalid GPU
binding fails before output; there is no performance, physical adapter,
Vulkan or Windows claim for this feature.

Verification (not a frame-time result):

```sh
python3 tools/verify_metallic_roughness.py ENGINE --proof-dir mr-proof
blender -b --factory-startup --disable-autoexec -t 1 --python-exit-code 1 --python tools/verify_metallic_roughness_blender.py -- mr-proof/roundtrip.glb mr-proof/roundtrip.gltf
```

[glTF 2.0 material slot specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#materialpbrmetallicroughnessmetallicroughnesstexture)

Native software GL check (Linux, with FFmpeg installed):
`WGPU_BACKEND=gl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 MESA_SHADER_CACHE_DISABLE=true python3 tools/verify_gpu_metallic.py ENGINE --proof-dir gpu-mr`.

## Назначить локальный PNG выбранной сетке

Команда добавляет или меняет карту металличности и шероховатости у
одного объекта. Файловая команда предусмотрена для Linux x86-64 и
Windows x64 с обычными путями на фиксированном локальном диске NTFS:

```sh
rozzmodeling texture-metallic-roughness --scene room.scene.json --object panel --png panel-mr.png --out panel.scene.json
rozzmodeling render --scene panel.scene.json --out result.png
rozzmodeling export --scene panel.scene.json --out panel.glb
```

Нужна напрямую сохранённая статическая сетка с готовой UV0. У выбранного
объекта не должно быть режима MASK. Команда не меняет цвет, нормали,
геометрию, коэффициенты материала или привязки остальных объектов. Если
прежний PNG нужен другому слоту (даже у этой же сетки), прежние байты и
индекс сохраняются. Оригиналы проекта и PNG не меняются, выходной JSON
должен отсутствовать. Действуют те же требования к локальным файлам и
бюджеты, что у [цветовой карты](base-color-binding.md).

PNG сохраняется целиком, без перекодирования. При затенении только в этой
роли зелёный и синий каналы читаются как данные: значения G/255 и B/255
умножаются на заданные коэффициенты шероховатости и металличности.
Красный, альфа и цветовое пространство не меняют расчёт в этой роли.
Если те же байты назначены и цветовой карте, у неё сохраняется прежнее
чтение в sRGB. Это операция записи отдельного файла, не загрузка в
открытом окне и не расширение поддерживаемых режимов трассировки:
например, карта нормалей у выбранного объекта и MASK у другого объекта могут остаться допустимыми
в CPU-растре и статическом GLB, но не поддерживается прежней трассировкой.

Воспроизвести сравнение RGB с вручную заданными коэффициентами в прежней
сборке и проверить отдельный слот внутри GLB:

```sh
python3 -B tools/verify_metallic_roughness_binding.py ENGINE FROZEN_ENGINE NEW_DIRECTORY
```

Проверка типов для Windows не подтверждает запуск на Windows. Для
нативной проверки на NTFS предусмотрен `cargo test --locked --test metallic_roughness_texture_cli`.
