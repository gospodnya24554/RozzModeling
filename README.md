# RozzModeling 1.2.0-preview.1

![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x64-0078D6?style=flat-square)
![Rust](https://img.shields.io/badge/rust-1.90%2B-orange?style=flat-square)
![Graphics](https://img.shields.io/badge/GPU-Vulkan%20%7C%20DX12%20%7C%20Metal%20%7C%20wgpu-blueviolet?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

**English summary:** Lightweight, offline-first **Rust 3D engine & desktop editor** (`wgpu` / Vulkan / DX12 / Metal) featuring PBR rendering, **ray tracing (DXR / Vulkan RT / WGSL BVH)**, **Lumen-lite 32³ 3D global illumination**, GPU-driven virtual geometry (`RZVG`), million-poly sculpting + normal/AO baking, `glTF 2.0` skeletal animation, `XPBD` physics (cloth, joints, ragdoll), capsule character controller (`rozz-runtime`), and AI/MCP automation — running smoothly even on integrated **Intel UHD Graphics**.

Лёгкий автономный 3D-движок и настольный редактор на Rust для процедурных сцен, локального PBR/path-tracing рендера, **трассировки лучей (DXR / Vulkan RT / WGSL BVH)**, **скульптинга миллионов полигонов**, **виртуальной геометрии `RZVG`** и AI-first редактирования. Работает без аккаунта, ключей API и сети для редактирования, импорта, экспорта и рендера.

## Быстрый старт (только движок, ~8 МБ)

Скачайте архив под свою систему в разделе **Releases** (тяжёлые `.glb`-ассеты и витрины не включены — только движок, лаунчеры, примеры и схемы):

- **Windows x64:** `RozzModeling-1.2.0-preview.1-Windows-x64.zip` → распаковать → запустить `Start RozzModeling.cmd` (или `Studio.cmd`, `Island.cmd`, `Live Terrain.cmd`, `Optics Studio.cmd`, `Sculpt Million.cmd`, `Ray Tracing.cmd`).
- **Linux x64:** `RozzModeling-1.2.0-preview.1-Linux-x64.tar.gz` → `tar -xzf RozzModeling-*-Linux-x64.tar.gz && cd RozzModeling && ./start-rozzmodeling.sh`.
- **Сборка из исходников (Windows / Linux / macOS):**
  ```bash
  # Ubuntu / Debian deps:
  sudo apt-get install -y libx11-dev libxext-dev
  # Build with GPU backend:
  cargo build --locked --release --all-features
  ```

Подробное руководство по новым возможностям 1.2.0-preview.1 (`F7` GI, `F11` Sculpt, `RZVG`) — в [START_HERE.md](START_HERE.md).

- **Бинарник:** `target/release/rozzmodeling.exe` (~`17.6 МБ`, `thin LTO`, `strip = "symbols"`), **13** крейтов Cargo Workspace (включая `rozz-pbr`, `rozz-mega-geo`, `rozz-gi-cascade`, `rozz-physics` и `rozz-runtime`).
- **Производительность (проверено на `Intel(R) UHD Graphics`, Vulkan, Win11 x64, 640×360, `Fifo`):** **59.89–60.30 FPS** на всех 7 сценах `window-gpu` (`submit p50 0.45–0.59 мс`, `18.6–20.1 МБ` логической GPU-памяти, `135–147 МБ` RSS, `0` пропусков).
- **Оптимизации `1.2.0-preview.1` без потери качества:** ранний выход пикселей неба/дальних поверхностей/кромок в `gpu_post.wgsl` (экономия 9–21 чтений текстур/глубины на пиксель неба) + предвычисление `PreparedIdentity` / `PreparedFacialForm` 1 раз на персонажа — офскрин-рендер `island` (960×540, 4× MSAA) занимает **20.8 мс**, `portrait` (640×640, 4× MSAA) — **14.8 мс**.
- **Лицензия:** MIT ([LICENSE](LICENSE)).

## Галерея примеров (рендер прямо на `Intel(R) UHD Graphics`)

Все кадры ниже отрендерены самим движком на встроенной графике `Intel(R) UHD Graphics` (Vulkan) без сторонних рендереров и постобработки:

![RozzModeling 1.2.0 Courtyard Mini-Demo: сканы Poly Haven, XPBD-ткань на ветру, стекло Beer-Lambert с каустикой, фонарь с bloom, Lumen-lite 3D GI и 16x Halton TAA](docs/showcase/minidemo-hero-frame.png)
*Мини-демо двора (`1280×720`, **`16` эфф. сэмплов/пиксель** = `4× MSAA + 4× Halton TAA`, `97K` тр., `312 мс` на Intel UHD): живой XPBD-баннер на ветру, `Lumen-lite 32³`, стекло с back-face thickness + RGB-каустикой, блум фонаря, MPFB2-персонаж и CC0-сканы.*

### Босс-дракон `Elder Dragon` (Blender Voxel-Remesh ZBrush-пайплайн + `32 spp` GPU)

![Elder Dragon на базальтовой скале на фоне грозового вулканического заката, Lumen-lite 32³ GI и 32 эфф. сэмпла](docs/showcase/dragon-real-boss.png)

| Эволюция (`v1` трубки → `v2 Apex` → `v3.1 Voxel-Remesh`) | Крупный план головы, глаза с вертикальным зрачком и клыков |
| :---: | :---: |
| ![Эволюция дракона в RozzModeling от первых трубок к органическому Voxel-Remesh скульпту](docs/showcase/dragon-before-after.png) | ![Крупный план головы Elder Dragon с рептильим глазом, органической чешуёй, клыками и рогами](docs/showcase/dragon-real-closeup.png) |
| *`105 984` тр., `66 981` верш., **`741 мс`** на `Intel(R) UHD Graphics`: единое тело через Blender `VOXEL REMESH` (без стыков труб), вплавленные вентральные пластины шеи/груди, согнутые лапы с 4 когтями, крылья по кривым Безье вплотную к костям и вулканический утёс.* | *Органическая 1K матовая чешуя, веки и огненная радужка с вертикальным зрачком, изогнутые конические клыки из состаренной кости и роговая корона.* |

### Готовый процедурный набор ассетов `pack_v1` + общая локация (`Intel UHD GPU`, `32 spp`)

![Обзор процедурного набора ассетов RozzModeling pack_v1: дракон, набор предметов, орбитальная астролябия и героиня Aria](docs/showcase/pack-overview-grid.png)
![Общая локация-святилище, объединяющая все ассеты pack_v1 в одном кадре с HDRI, Lumen-lite 32³ GI, стеклом и 32 эфф. сэмплами](docs/showcase/pack-05-grand-showcase-location.png)
*Все **11 готовых к вставке `.glb`** (`wyvern_dragon_real`, `astrolabe_relic`, `ranger_aria`, `lantern_iron`, `chest_ironbound`, `vase_ceramic`, `book_grimoire`, `sword_relic`, `props_showcase` и др.) собираются кодом и импортируются одной командой MCP `scene_import_glb`. Общая сцена-святилище: `1280×720`, `173 670` тр., `32` эфф. сэмпла/пиксель (`4× MSAA + 8× Halton TAA`), `Lumen-lite 32³ GI` — **`675 мс`** на `Intel(R) UHD Graphics`.*

### Загрузочное окно в стиле Godot (`src/splash.rs`)

![Анимация рукописного появления логотипа RozzModeling при запуске редактора](docs/showcase/splash-screen.gif)
*Чистый Rust (0 новых зависимостей, `60 FPS`, переменная толщина пера по касательной, светящийся кончик пера, плавный росчерк и полоска загрузки). Пропускается мгновенно по клику / `Esc` / `Space` / `Enter` или через `ROZZ_NO_SPLASH=1` (автоматически отключено для `--smoke-frames`). Раскадровка: [splash-animation-strip.png](docs/showcase/splash-animation-strip.png).*

### Эволюция процедурного Python-скульпта (`01 Sci-Fi Soldier`: `v2 → v3.2`)

![Прогресс процедурной 3D-сборки Sci-Fi Soldier: референс, v2 и v3.2 с полной броней, карбоновым комбинезоном и SMG](docs/showcase/scifi-soldier-v3-progression.png)
*Честный разбор: в `v2` была масса багов кода (`female_sportsuit01` вырезал ноги из `basemesh`, `hair_spec.zones` передавался списком вместо `dict`, швы/зебра на текстуре). В `v3.2` (`121 540` тр., `52` меша, `32` эфф. сэмпла/пиксель, `533 мс` на Intel UHD) всё исправлено — наплечники, наручи, бёдра, колени, поножи, `1K` потёртая сине-стальная PBR-броня, SMG и портрет [scifi-soldier-v3-portrait.png](docs/showcase/scifi-soldier-v3-portrait.png) выросли на порядок. Одновременно на кадре честно виден потолок Python/`bmesh` по сравнению с ручным ZBrush-скульптом.*

![Masterpiece Courtyard 1080p: сканы Poly Haven, стекло Beer-Lambert с каустикой, фонарь, блум, wet puddles, Lumen-lite 3D GI и MPFB2 персонаж](docs/showcase/masterpiece-1080p.png)
*Флагманская сцена (`1920×1080`, `4× MSAA`, `RZIMG1+RZGEO1`, `HDRI PMREM`, `Lumen-lite 32³`, depth-sorted `BLEND` стекло с back-face thickness + Jacobian RGB-каустикой, hardware instancing, CAS-lite sharpening).*

| ИИ-волосы из коробки (`hair_card_generator.py`) | ИИ-шрамы, щетина и асимметрия (`face_spec` + `hair_spec`) |
| :---: | :---: |
| ![Волокнистые hair-card причёски bob_wispy и short_messy](docs/showcase/hair-bob-short-final.png) | ![4 ракурса асимметричного героя со шрамами, щетиной и hero_strands](docs/showcase/ai-scar-hero-4view.png) |
| *100% MIT/CC0 процедурные 4-уровневые пряди (BVH-посадка на реальный череп, 1024² атлас волокон, `4× MSAA A2C` + `Kajiya-Kay`).* | *Попиксельная 3D-проекция шрамов в цвет + нормаль, `baby_hair`, `tuck_behind_ear`, `hero_strands` и `4`-ракурсный lookdev.* |

| Хвост + `baby_hair` + веснушки (`ai-hair-spec-ponytail-4view.png`) | Halton(2,3) TAA (`1×` vs `8×`, 32 эфф. сэмпла/пиксель) |
| :---: | :---: |
| ![4 ракурса гладкого хвоста с baby_hair, веснушками и шрамом на переносице](docs/showcase/ai-hair-spec-ponytail-4view.png) | ![Сравнение 2× зум: 4× MSAA vs 8× Halton TAA](docs/showcase/taa-before-after.png) |
| *Кольцевая посадка по линии роста волос, шрам на переносице и румянец.* | *CLI `--taa-samples 1..16` + реалтайм ping-pong TAA (reprojection + `3×3 YCoCg clamp`) в интерактивном окне.* |

| Физика: суставы, рэгдолл и баннер (`rozz-physics`) | Персонаж с плащом и `HairStrand` на ветру |
| :---: | :---: |
| ![Маятник на Distance-суставе, 5-тельный рэгдолл, зашитый баннер и стек ящиков](docs/showcase/physics-joints-ragdoll-strip.png) | ![Плащ XPBD и пряди HairStrand на реальном персонаже](docs/showcase/character-wind-physics.png) |
| *`Distance`/`Pin`/`Hinge` суставы, `build_ragdoll`, сон тел и 4-точечный контакт (`7/7` тестов).* | *`simulate-physics --config examples/physics/character_wind_sim.json` поверх `base_scene`.* |

| Игровой рантайм: квест `play-sim` (`rozz-runtime`) |
| :---: |
| ![Капсульный контроллер, прыжок, сбор реликвии, триггер, открывающиеся ворота, патруль NPC и баннер](docs/showcase/runtime-gameplay-strip.png) |
| *`rozzmodeling play-sim --config examples/runtime/courtyard_quest.json --out frame.scene.json --events events.json --audio quest.wav` — ECS, 1st/3rd-person `CharacterController`, `raycast`, `TriggerVolume`, JSON-правила, `score=750`, **`44.1 kHz PCM .wav` звук** (`11/11` тестов `rozz-runtime + rozz-physics`).* |

### Мимика и эмоции (`MPFB2 FACS` + `HumanService.refit`)

![6 базовых эмоций на реальных анатомических FACS-таргетах MakeHuman/MPFB2: neutral, warm, joy, angry, smirk, surprised](docs/showcase/facial-expressions-showcase.png)
*`tools/mpfb2_generate_human.py` теперь подключает **34 реальных анатомических FACS-таргета CC0** из MPFB2 (брови вверх/вниз/домиком, прищур, ноздри, рот, асимметрия, платизма) с автоматическим `HumanService.refit()` — брови, ресницы, глаза и зубы двигаются вместе с кожей. Доступны пресеты `neutral`, `warm`, `smile`, `joy`, `grin`, `smirk`, `determined`, `grim`, `angry`, `scowl`, `sad`, `weary`, `surprised`, `fear` и прямые веса `expression_units`. (Честная оговорка: на широко открытом рту дефолтные зубы `teeth_base` внутри тёмной полости рта выглядят серовато.)*

### Честный стресс-тест: 8 концепт-референсов vs процедурная 3D-сборка + рендер в RozzModeling GPU

![Сравнение 1/2: Sci-Fi Soldier, Dark Hooded Knight, Emerald Insectoid, Granny Witch on Giant Goose](docs/showcase/comparison-sheet-1.png)
![Сравнение 2/2: Old Bearded Knight, Toaster-Head Businessman, Forest Bark Dryad, Four-Armed Demon King](docs/showcase/comparison-sheet-2.png)
*Все 8 моделей собраны **процедурно** (без ручного скульпта в ZBrush и без внешних 3D-сканов персонажей): MPFB2 + оболочки брони из реального меша + процедурные 512² PBR-текстуры (albedo/normal/ORM) → экспорт `.glb` → **рендер в `rozzmodeling.exe --backend gpu --gi-cascade --taa-samples 6` за `219–251 мс` на `Intel(R) UHD Graphics`**. Честная оценка: движок уверенно тянет PBR-материалы, HDRI/GI, реальный отсвет от светящихся сфер (`08 Demon King`), стекло/крылья и тени, но процедурный Python/bmesh-силуэт естественно проще живописного AI-концепт-арта (особенно у маскотов вроде `04 Granny on Goose` и `07 Dryad` с рефракцией стекла на крыльях). Для AAA-ассетов в движок импортируются готовые `.glb` из Blender/Maya/Substance.*

### Архивные / ранние витрины

![Hero Sanctuary: rozz-pbr, 16x анизотропия, bake-sculpt 523K->1.3K, golden_hour PMREM и Lumen-lite 3D GI](docs/showcase/hero-sanctuary.png)
*Цельная сцена `Hero Sanctuary` (`1024×576`, 4× MSAA, `256²` `rozz-pbr` с `16×` анизотропией + запечённый `523 264 → 1 296` тр. **`512²`** медальон + `golden_hour` 5-mip PMREM + `Lumen-lite 32³` (`1 572` вокс., `770 048` лучей за `46.3 мс`, `512 КиБ` VRAM)): **69.5 мс** загрузка, **41.3 мс** рендер, `205.6 МБ` RSS на встроенной `Intel UHD`.*

| Сравнение PBR: только скаляры (`pbr-before.png`) | Полные карты `rozz-pbr` (`albedo + normal + ORM`) |
| :---: | :---: |
| ![Скалярный PBR без текстурных карт](docs/showcase/pbr-before.png) | ![Процедурный PBR с картами нормалей, ORM и albedo](docs/showcase/pbr-after.png) |
| *Та же геометрия, свет и камера без карт.* | *Генерируются с нуля командой `rozzmodeling gen-pbr` (`160×160`, `brick`, `stone`, `brushed_bronze`, `scales`, `oak`) + **16× анизотропия и mip-цепочки**: **12.5 мс** загрузка (LUT), **22.0 мс** рендер на `Intel UHD` (Vulkan, 4× MSAA), **0** внешних файлов.* |

| Разные люди из одного `.rozz` ([showcase-cast.rozz](examples/showcase-cast.rozz)) | Глобальное освещение `trace-gi` (`wgsl_bvh`, 32 spp) |
| :---: | :---: |
| ![3 непохожих студийных персонажа](docs/showcase/cast.png) | ![Studio GI с отражениями и непрямым светом](docs/showcase/studio-gi.png) |
| *`Elena`, `Marcus`, `Sora` (`960×540`, `126 053` тр., **53.5 мс**): `Charlie Sheen BRDF` на одежде, `4× MSAA A2C` волосы, SDF-подрезка (`shirt`/`jacket`/`t_shirt`, `pants`/`shorts`, ботинки), борода и глаза.* | *`trace-gi --scene examples/studio.scene.json --backend auto --samples 32`: цветной отскок, отражения на золоте и 2-проходный bilateral denoise.* |

| Крупный портрет ([alexander.rozz](examples/alexander.rozz)) | Портрет с `Lumen-lite` 3D GI (`portrait-lumen.png`) |
| :---: | :---: |
| ![Портрет с радиальными глазами, перьевыми бровями, губами, щетиной и SDF-воротником](docs/showcase/portrait.png) | ![Портрет со studio.hdr PMREM, радиальными глазами, полными губами и Lumen-lite 3D GI](docs/showcase/portrait-lumen.png) |
| *640×640, 4× MSAA (**44.8 мс**, `43 437` тр.): `128×128` радиальная радужка + `Clearcoat`, перьевые брови, верхние+нижние ресницы, сатиновые губы, `256×128` щетина, 26 3D-прядей с `4× MSAA alpha-to-coverage` + Kajiya-Kay и `Charlie Sheen` воротник.* | *640×640, `studio.hdr` PMREM + `32×32×32` 3D GI (`49.1 мс`, `512 КиБ` VRAM): **39.6 мс** на `Intel UHD`, мягкие тени кожи, `Clearcoat`-глаза и мягкие пряди волос.* |

| Существо с чешуёй ([creature-showcase.rozz](examples/creature-showcase.rozz)) | Скульпт → Normal/AO бейк (`bake-sculpt`, **404×** легче) |
| :---: | :---: |
| ![Dune runner с Taubin-сглаживанием и 3D-Вороной чешуёй](docs/showcase/creature.png) | ![523K скульпт розетки, запечённый на 1 296 тр.](docs/showcase/sculpt-baked.png) |
| *800×500, **13 644 тр.** (`1→4` сабдив + 3× Taubin + 3D-Вороной чешуя): **42.8 мс** на `Intel UHD`.* | *`523 264 → 1 296` тр., `512×512` `normal + AO + ORM` за **2.54 с**: **14.0 мс** на `Intel UHD`.* |

| Без 3D GI (`studio-hdri.png`, только HDRI PMREM) | **Lumen-lite 3D GI + Reflections (`studio-lumen-gi.png`)** |
| :---: | :---: |
| ![Студия только с HDRI PMREM без локального GI](docs/showcase/studio-hdri.png) | ![Студия с локальным 32x32x32 Lumen-lite GI и отражениями стен/потолка](docs/showcase/studio-lumen-gi.png) |
| *720×405, 5 mip `Rgba16Float` PMREM (без полюсной ряби): **17.0 мс** на `Intel UHD`.* | *`32×32×32` `gi_volume` + `gi_surface_cache` (**512 КиБ VRAM**, `770 048` лучей за **49.8 мс**, `2 937` вокс., без RT-ядер): **36.6 мс** рендер — реальное цветное кровотечение И **зеркальные отражения красной/бирюзовой стен, синей сферы, потолка и пола** (активно и в живом окне редактора, и в MCP-превью).* |

| SDF-скульптура ([sdf-sculpture.rozz](examples/sdf-sculpture.rozz)) | GPU-driven Cluster-LOD (`mega-gpu-cull --render-out`, **523K** тр.) |
| :---: | :---: |
| ![Гладкая SDF/CSG-скульптура](docs/showcase/sdf.png) | ![523K скульпт через WGSL compute culling и draw_indexed_indirect](docs/showcase/mega-gpu-indirect.png) |
| *720×540: `SmoothUnion` Surface Nets + 2 прохода Taubin.* | *`@compute` отбросил **2 624 / 4 088** кластеров прямо на GPU → `draw_indexed_indirect` (`2.79×`, **31.0 мс** полный цикл).* |

| HDRI `.hdr` + 3D Radiance Cascades GI (`--env-hdr --gi-cascade`) | Скульпт → Normal/AO бейк (`bake-sculpt`, **404×** легче) |
| :---: | :---: |
| ![Остров с золотым закатом из golden.hdr и 3D GI](docs/showcase/island-hdri-gi.png) | ![523K скульпт розетки, запечённый на 1 296 тр.](docs/showcase/sculpt-baked.png) |
| *Тёплый горизонт `golden.hdr` (5 mip PMREM) + 4-октавные волны + пена + `32×32×32` 3D GI (`35.3 мс`, `512 КиБ` VRAM): **38.8 мс** GPU-рендер.* | *`523 264 → 1 296` тр., `512×512` `normal + AO + ORM` за **2.54 с**: **14.0 мс** на `Intel UHD`.* |

| Референс-портрет **Eclipse Knight** (`tools/build_eclipse_knight.py`) |
| :---: |
| ![Eclipse Knight: 1K наплечник Затмение, 512px PBR-лицо с порами и шрамом, Bokeh DOF, Charlie Sheen и A2C волосы](docs/showcase/eclipse-knight.png) |
| *`768×960`, **`6.8 МБ`** сцена (`2K / 16 МиБ` разблокированы): **`1024²`** наплечник, **`512²`** лицо (`albedo + pore/scar normal + T-zone ORM`), **`512×256`** `4× MSAA A2C` волосы, `Charlie Sheen`, `Clearcoat`, `Bokeh DOF` и `Lumen-lite 32³`.* |

### Воспроизвести витрину за 2 команды

```powershell
# 1. Студийная сцена с 3 разными персонажами (из чистого .rozz)
.\RozzModeling.exe demo --preset empty --out empty.json
.\RozzModeling.exe apply --scene empty.json --script examples\showcase-cast.rozz --out cast.scene.json
.\RozzModeling.exe render --backend gpu --scene cast.scene.json --width 960 --height 540 --out cast.png

# 2. Случайная линейка из 4 непохожих людей одной командой + универсальный сустав на предплечье
.\RozzModeling.exe random-human --seed 101 --count 4 --out lineup.scene.json
.\RozzModeling.exe add-joint --scene examples\human.scene.json --object adult_manikin --id forearm_twist --point 0.26,1.12,0.02 --parent auto --radius 0.032 --axis y --angle 12 --out human-joint.json

# 3. Реальное глобальное освещение (DXR / Vulkan RT на дискретной GPU, или wgsl_bvh на iGPU)
.\RozzModeling.exe trace-gi --scene examples\studio.scene.json --backend auto --samples 32 --width 640 --height 360 --out studio-gi.png
```

## Реальные замеры `window-gpu` (`Intel(R) UHD Graphics`, Vulkan, 640×360)

| Сцена | Треугольники | `submit p50` | `present_queue_fps` | `logical_gpu` | `rss after_run` |
|---|---:|---:|---:|---:|---:|
| `daylight-bindery` | 632 | 0.485 мс | **60.14** | 18.6 МБ | 146.6 МБ |
| `island` | 67 896 | 0.505 мс | **60.17** | 20.1 МБ | 135.3 МБ |
| `dense-forest` | 27 388 | 0.515 мс | **60.09** | 19.2 МБ | 136.9 МБ |
| `alexander.rozz` | 29 486 | 0.450 мс | **59.89** | 19.2 МБ | 135.0 МБ |
| `sdf-sculpture.rozz` | 7 492 | 0.478 мс | **60.11** | 18.8 МБ | 135.3 МБ |
| `open-sea-dawn` | 32 768 | 0.587 мс | **60.30** | 19.3 МБ | 135.1 МБ |
| `island-ocean-record.rozz` | 6 604 | 0.537 мс | **59.92** | 18.8 МБ | 135.4 МБ |

Полные таблицы (включая все 7 эталонных сцен §16, `RZWORLD1` и CPU path tracing) — в [BENCHMARKS.md](BENCHMARKS.md).

## Быстрый старт (готовый Windows x64 пакет)

1. Распакуйте `RozzModeling-1.2.0-preview.1-Windows-x64.zip` целиком в отдельную папку на Windows 10/11 x64.
2. Запускайте готовые ярлыки:
   - **Start RozzModeling.cmd** — основное окно (остров).
   - **Portrait Styled.cmd** — портрет со стилизованной 3D-причёской и 3D-глазами.
   - **Studio.cmd** — студийная сцена.
   - **Island.cmd** — тропический остров с гладкими биомами.
   - **Live Terrain.cmd** — потоковый ландшафт (`L` / `WASD`).
   - **Optics Studio.cmd** — проверка освещения и оптики.
   - **Character.cmd** — скелетная анимация (163 сустава, 4 клипа).
3. Добавьте **+ Box** или **Sphere**, выберите объект слева и измените числовые поля в инспекторе. **Clone** копирует объект, **Del** удаляет выбранный, **Save** сохраняет проект. **Save copy** сохраняет отдельный проект. Новый проект сохраняется как JSON.

## Примеры `.rozz` (RozzModeling Script)

- [examples/alexander.rozz](examples/alexander.rozz) — параметрический портрет (`build`, `eye_color`, `hair.style`, `hair.color`, `skin.color`).
- [examples/ai-studio.rozz](examples/ai-studio.rozz) — студия с именованными PBR-материалами (24 пресета) и светом `light { mood }` (7 схем).
- [examples/sdf-sculpture.rozz](examples/sdf-sculpture.rozz) — гладкая SDF/CSG-скульптура (`SmoothUnion` + 2 прохода Taubin).
- [examples/creature-showcase.rozz](examples/creature-showcase.rozz) — существо `dune_runner` с рельефной чешуёй (`scales`).
- [examples/island-ocean-record.rozz](examples/island-ocean-record.rozz) — остров с океаном для проверки стриминга и `window-gpu`.

## Новые CLI- и MCP-команды (1.1.0 → 1.2.0-preview.1)

```powershell
# Трассировка лучей и GI (DXR / Vulkan RT / WGSL BVH) — клавиша F7 в редакторе
.\RozzModeling.exe rt-info
.\RozzModeling.exe trace-gi --scene examples\studio.scene.json --backend auto --samples 32 --width 640 --height 360 --out room.png

# Скульпт миллионов полигонов (до 4.19M вершин / 8.39M тр.) — клавиша F11 в редакторе
.\RozzModeling.exe sculpt-batch --sphere 1024 --strokes examples\rosette-strokes.json --out relief.ply

# Запекание high-poly скульпта в normal + ray-traced AO + ORM (+ лёгкая low-poly сцена JSON)
.\RozzModeling.exe bake-sculpt --mesh relief.ply --projection sphere --size 512 --ao-samples 16 --out-dir baked --low-out low.scene.json

# Портативный Cluster-LOD в стиле RTX Mega Geometry (Мортоновская кластеризация, normal cone culling, BLAS sharing)
.\RozzModeling.exe mega-geo --mesh relief.ply --eye 0,0.4,3.8 --target 0,0,0 --fov 42 --height 540 --error-px 2.0 --budget 65000

# Аппаратный GPU Compute Cluster-LOD culling + реальный draw_indexed_indirect рендер
.\RozzModeling.exe mega-gpu-cull --mesh relief.ply --eye 0.9,0.55,3.2 --target 0,0,0 --fov 40 --width 720 --height 540 --render-out indirect.png

# Рендер с реальным Radiance HDRI (.hdr) и 3D Radiance Cascades GI отскоком прямо в gpu.wgsl
.\RozzModeling.exe render --backend gpu --scene examples\island.scene.json --env-hdr golden.hdr --gi-cascade --width 960 --height 540 --out island-hdri-gi.png

# 3D Radiance Cascades GI (работает без RT-ядер!)
.\RozzModeling.exe gi-cascade --scene examples\island.scene.json --grid 20 --levels 3 --rays 16

# Генератор и анализатор Radiance HDRI (.hdr RGBE -> PMREM мипы + сферические гармоники SH9)
.\RozzModeling.exe gen-hdri --preset golden_hour --width 256 --height 128 --out golden.hdr
.\RozzModeling.exe inspect-hdri --in golden.hdr

# Виртуальная геометрия RZVG (кластерный LOD-стриминг с кэшем и порогом ошибки)
.\RozzModeling.exe pack-virtual --mesh relief.ply --out relief.rzvg
.\RozzModeling.exe inspect-virtual --store relief.rzvg --cache-mib 16 --error-px 2
.\RozzModeling.exe render-detail --store relief.rzvg --width 700 --height 660 --distance 1.8 --error-px 1.5 --out relief.png

# Моделирование: Loop subdivision + Taubin fairing → compact JSON
.\RozzModeling.exe remesh --scene examples\r148-tree-walker.scene.json --object Tern --subdiv 1 --smooth 2 --out tern-smooth.json

# Khronos KTX 2.0 (RGBA8, без сжатия или с ZLIB scheme=3)
.\RozzModeling.exe export-ktx2 --in examples\stock-top-pattern-64.png --out tex.ktx2 --compress
.\RozzModeling.exe import-ktx2 --in tex.ktx2 --out tex-roundtrip.png

# Бесшовные процедурные PBR-текстуры (albedo sRGB + normal + ORM: R=AO, G=Roughness, B=Metallic)
.\RozzModeling.exe gen-pbr --preset brick --size 160 --seed 42 --out-dir pbr_out --ktx2

# Неизменяемые снимки версий с CRC32-манифестом (versions.json, до 32 версий)
.\RozzModeling.exe snapshot --scene examples\island.scene.json --dir snapshots --label v1

# Генератор непохожих людей (5 типов тела, 5 форм черепа/лица, 12 независимых пропорций)
.\RozzModeling.exe random-human --seed 101 --count 4 --out cast.scene.json

# Универсальный дополнительный сустав в любой локальной точке (x/y/z, автовыбор кости)
.\RozzModeling.exe add-joint --scene examples\human.scene.json --object adult_manikin --id forearm_twist --point 0.26,1.12,0.02 --parent auto --radius 0.032 --axis y --angle 12 --out human-joint.json

# Неразрушающий журнал правок чанков RZWORLD1 (merge + undo) и replay при стриминге
.\RozzModeling.exe chunk-edit --log edits.json --cx 5 --cz 5 --height 1.5 --material snow
.\RozzModeling.exe asset-project stream-world --store island.rzworld --at 0,0 --edits edits.json
```

Новые инструменты MCP (всего 18 инструментов):
- `scene_list_presets` — полный каталог именованных материалов (24), схем света (7), цветов глаз/волос/кожи и причёсок (6).
- `scene_apply_script` — атомарное применение RozzModeling Script к открытой сессии с `expected_revision`.
- `scene_preview_angles` — 2–4 орбитальных CPU-ракурса за один вызов с `geometry_health` и `frame_diagnostics` (`mean_luma`, `clipped_white_ratio`, `deep_shadow_ratio`, `warnings`).

Подробные схемы и примеры — в [AI_API.md](AI_API.md).

Пустой проект: `rozzmodeling window --preset empty` или `rozzmodeling demo --preset empty --out empty.json`. Без этого флага по-прежнему открывается остров. Первый объект размещается в точке, на которую направлена камера; отмена его добавления возвращает пустую сцену. Обычное удаление последнего объекта не разрешено. Пустую сцену можно сохранить в JSON и отрисовать, но экспорт сетки вернёт `empty_geometry`.

Пример бесшовного ландшафта: `.\RozzModeling.exe window --script .\examples\terrain.rozz`. Разрешение чанков подбирается при генерации по ракурсу и порогу ошибки.

Левая кнопка мыши (в области 3D) или стрелки вращают камеру, правая/средняя перемещает, колёсико приближает. **Ctrl+Z / Ctrl+Y** — отмена и повтор. **R** — вернуть камеру, **P** — PNG области 3D, **H** — подсказки. Сохранение защищает файл от перезаписи при обнаружении внешних изменений.

В **Studio (F2)** доступны локальная [JSON-консоль, материалы и библиотека примитивов](docs/editor-studio.md). Для раздельной загрузки больших проектов см. [хранилище страниц ассетов](docs/asset-project.md). Пример `examples/r147-living-highland.rozz` объединяет [вложенные записи персонажей, рельеф и авто-UV](docs/world-authoring.md).

Для уже сохранённого проекта можно отдельно включить [копию для восстановления](docs/project-recovery.md). Она не заменяет Save и никогда не загружается автоматически.

Поля **Red / Green / Blue**, **Roughness** и **Metallic** меняют коэффициенты материала выбранного объекта. Для [поддерживаемой статической сетки](docs/static-material-edit.md) редактор использует те же вершины и пересчитывает только кадр.

Если у выбранного персонажа уже есть сохранённый локальный сгиб, в инспекторе появится **Bend (deg)**. Введите угол и нажмите **Enter** или измените его кнопками **− / +**. **Esc** отменяет ввод, **Undo** отменяет применённую правку. Точка, ось и радиус остаются прежними; 0° убирает видимый эффект, но не удаляет контроллер. Нажмите **Save**, чтобы сохранить новый угол в JSON. Это не поворот кости и не создание нового сгиба.


Чтобы удалить именно сгиб, а не персонажа, выберите владельца и нажмите **Shift+F9**. Появится подтверждение с именами персонажа и сгиба. После появления окна нажмите **Clear bend** или **Enter**; **Esc** и **Keep bend** ничего не меняют. **Undo** возвращает прежний контроллер, **Save** сохраняет правку. Угол 0° и удаление сгиба по-прежнему разные действия.

Чтобы переставить точку уже существующего сгиба, выберите этого персонажа, поставьте анимацию на паузу и нажмите **Pick bend anchor**. Щёлкните по видимой поверхности персонажа: появится метка, но модель пока не изменится. **Enter** применяет только новую точку, **Esc** отменяет, **Undo** возвращает прежнюю. Точка сохраняется в локальных метрах персонажа до сгиба и анимации, поэтому поза и положение объекта не искажают её координаты. Ось, радиус и угол не меняются. Инструмент требует стабильного окна без масштабирования, конечного ландшафта и сцены без материалов с прозрачной маской; скрытая поверхность не выбирается.

**Pick bend anchor** также переставляет точку уже записанного сгиба статической индексированной сетки после одного поворота или неравномерного масштабирования. Выберите эту сетку, щёлкните по её видимой поверхности и примените метку клавишей **Enter**. Точка сохраняется после поворота или масштаба, но до самого сгиба и переноса в мир; ось, радиус и угол прежние. Первый статический сгиб создаётся через CLI/MCP. **Shift+F9** в окне остаётся очисткой сгиба персонажа.

Чтобы убрать уже записанный сгиб сетки, выберите её и нажмите **Clear static bend...** в инспекторе. Проверьте имя сетки и сгиба в подтверждении. **Clear bend** или **Enter** удаляет только последний сгиб, не исходную сетку и не предыдущий поворот или масштаб; **Esc** и **Keep bend** оставляют всё как было. **Undo** возвращает точный прежний контроллер, **Save** отдельно сохраняет правку.

Для статической сетки без назначенных текстур **Yaw (deg)** поворачивает её вокруг вертикальной оси, проходящей через начало объекта. Введите угол и нажмите **Enter**, либо используйте **− / +**. Исходные вершины, нормали, UV и авторский цвет вершин сохраняются, угол можно отменить и сохранить в JSON. Поддерживаются и допущенные статические двусторонние материалы; это один поворот вокруг Y, не деформация. Поле не появляется у персонажей и сеток со сложной цепочкой модификаторов.

Познакомиться с другими примерами в PowerShell из распакованной папки:

```powershell
.\RozzModeling.exe window --preset studio
.\RozzModeling.exe window --script .\examples\modeling.rozz
.\RozzModeling.exe trace --preset studio --width 1280 --height 800 --samples 96 --denoise --out studio.png
```

## Анимация и живой ландшафт

В окне **Character** нажмите **T** или **Play**. Кнопка с названием клипа и клавиши **[** / **]** переключают Idle, Walk, Run и Wave. Ползунок ставит воспроизведение на паузу и перематывает клип. Это процедурные циклы для 163 суставов, с четырьмя весами на вершину; ходьба и бег на месте. Экспорт сохраняет настоящие кости и анимационные каналы, а не серию слепков сетки. Для коротких циклов экспорт сохраняет не меньше пяти ключей, даже при низком выбранном FPS.

```powershell
.\RozzModeling.exe export-animation --preset human --clip walk --out walk.glb
.\RozzModeling.exe render --preset human --clip wave --time 1.2 --out wave.png
```

Поддерживаемый внешний GLB можно [проиграть напрямую в APNG из CLI Linux или Windows x64 (локальный NTFS; на Windows только кросс-сборка)](docs/external-rig-project.md), не импортируя его в редактируемую сцену. В R124 этот режим проверен на исходных клипах Walk и Run персонажа Бо из отдельного архива.
[Проект одного персонажа](docs/external-actor-project.md) сохраняет исходный GLB с Walk/Run и одно редактируемое смещение всего персонажа.

**F4** показывает монитор редактора: текущая резидентная память процесса (RSS), `CPU%`, загрузка кадрового бюджета `Frame: %`, активный бэкенд (`wgpu`/`CPU`) и частота передачи новых кадров сцены окну. Повторный F4 или Esc закрывает монитор; открытие карточки предложения материала скрывает его. [Историческая справка R143](docs/reports/R143-REPORT.md).

В сцене с несколькими персонажами щёлкните по нужному человеку в списке: его имя появится в плашке **Actor**, а текущий клип и время не изменятся. Анимация движет только одного персонажа за раз; прежний возвращается к сохранённой исходной сетке. Выбор объекта окружения не переключает активного персонажа. Этот выбор не сохраняется в JSON и не попадает в историю. Плашка **Waiting** означает, что пока виден предыдущий кадр, а выбранный персонаж появится, когда будут готовы новые тайлы ландшафта.

В окне **Live Terrain** нажмите **L** или кнопку режима ландшафта. **W/A/S/D** перемещают камеру, **Shift** ускоряет. Чанки генерируются в фоне и заменяются целым готовым набором; при ожидании остаётся предыдущая сетка. Стыки рассчитаны и при разных уровнях детализации. Загрузка ограничена окном и памятью. Кнопка возвращает исходный конечный ландшафт.

## Сцены, файлы и рендер

Для CPU-кадра конечного ландшафта в Linux x86_64 и Windows x64 можно задать явный локальный атлас высот: rozzmodeling render --scene examples/terrain.scene.json --height-atlas map.rzhf --out view.png. Читается только нужное окно. На Windows нужны прямые пути локального NTFS и новое имя PNG. Это не дисковый режим Live Terrain. [Формат и проверка](docs/height-atlas-rzhf1.md).

```powershell
.\RozzModeling.exe demo --out island.json
.\RozzModeling.exe apply --scene island.json --commands .\examples\raise-island.commands.json --out island-raised.json
.\RozzModeling.exe export --scene island-raised.json --out island-raised.glb
.\RozzModeling.exe import --asset island-raised.glb --out imported.json
.\RozzModeling.exe render --scene imported.json --out preview.png
.\RozzModeling.exe render --scene imported.json --out preview.jpg
.\RozzModeling.exe render --backend gpu --scene imported.json --out preview-gpu.png
```

- **Основное окно**: в сборке с `gpu` команда `window` автоматически пробует `wgpu::Surface`. При неподдерживаемой сцене, адаптере или сбое остаётся CPU-предпросмотр в том же редакторе. Сборка без `gpu` всегда использует CPU. `render` остаётся отдельной командой записи кадра.
- **`bench --phase-timings`** — добавляет в отчёт объект `phase_timings` с `version: 1` и `scene_input_ms`. Это время ограниченного чтения и разбора JSON с проверками (или создания пресета) вместе с применением запрошенных правок из `--commands` / `--script`. Время генерации геометрии (`generation_ms`), прогрева и измеренных кадров остаётся отдельным. Без флага форма прежнего отчёта не меняется. Этот замер не показывает время запуска процесса или FPS окна. `renderer_bytes` — учтённые буферы движка, а `rss_bytes` — снимок резидентной памяти процесса (рабочий набор на Windows), не пик временных выделений; складывать их не нужно.
- **JPEG** — экспорт кадра CPU-командой `render` по расширению `.jpg` или `.jpeg` (любого регистра), качество 92, цвет 4:4:4. JPEG сжимает с потерями; для точного сохранения выбирайте PNG. `trace`, GPU-рендер и снимок из окна сохраняют прежние форматы.
- **Единая CPU-трассировка**: [`trace` и `trace-progressive`](docs/unified-cpu-trace.md) используют общие материалы, свет и видимость. Карты цвета, металличности/шероховатости и нормалей сочетаются с двоичным MASK. Для `trace` доступны PNG, Radiance HDR и OpenEXR; для `trace-progressive` предусмотрены PNG-контрольные кадры. Обе команды поддерживают существующий `--denoise` в фиксированном профиле.
- **Туман и подповерхностное рассеяние** задаются в сцене через необязательный `trace_media`, без отдельного режима рендера. Это ограниченное однократное рассеяние, не общий решатель объёмов.
- **Индексированные статические участки** — [`render-indexed`](docs/indexed-tile-cpu.md) читает выбранные участки RZIMT1 и сохраняет последний CPU-кадр. В Windows x64 доступна только синхронная команда для локального NTFS и нового PNG. Фоновое чтение `--prefetch` осталось в Linux x86-64. Это не формат RZTMH1 и не перенос окна или GPU.
  Команда `pack-indexed` [готовит новый такой архив](docs/indexed-tile-cpu.md#упаковать-собственный-проект) из ограниченного набора нативных сеток и конечного рельефа; `extract-indexed` извлекает одну посещённую точку. Windows x64 поддерживает их на локальном NTFS с записью в новые файлы.
- **Живой редактор**: [локальные MCP, REST и WebSocket](docs/editor-live-bridge.md) меняют поддерживаемый материал в уже открытом окне и обрабатывают устаревшие правки явно. Внешняя модель не запускается автоматически.
- **Оптика воды (эксперимент)** — `trace --water-optics ocean` для конечной поверхности выбранного объекта. Надводная точечная камера, CPU. [Ограничения и проверка](docs/finite-water-optics.md).
- **Статическая береговая пена (визуальный эффект)** — добавьте `--shore-foam island` к оптике воды. [Проверка и границы режима](docs/static-shoreline-foam.md).
- **GPU**: поддерживаемый растровый предпросмотр wgpu и отдельный `window-gpu` доступны наряду с основным окном. [Границы возможностей Surface](docs/native-gpu-surface.md). Показ на программном Vulkan под Linux не подтверждает работу или FPS на физическом GPU.
- **Статические материалы с вырезами**: поддерживаемые двоичный MASK и карта нормалей сочетаются в растровом предпросмотре и CPU-трассировке. [Форматы и границы обмена](docs/authored-normal-map.md) отличаются от допустимых сочетаний в трассировке.
- **JSON/GLB/OBJ** — JSON хранит историю генерации как параметры и модификаторы. GLB экспортирует результат с сеткой, нормалями и поддерживаемыми PBR-данными, включая [карту металличности и шероховатости](docs/static-metallic-roughness.md); импорт GLB/OBJ превращает статическую геометрию в редактируемые объекты.
- **USDA** — команда `rozzmodeling export --scene project.json --out model.usda` сохраняет статические треугольные сетки и нормали в текстовом OpenUSD: ось Y вверх, единицы — метры. При наличии первого набора UV экспортируется `primvars:st` на вершинах. Редактор и GLB отсчитывают V сверху, USD снизу: `st = (u, 1 − v)` с точностью float32, без ограничения диапазоном 0…1. Команда `rozzmodeling import --asset model.usda --out copied.json` читает обратно этот геометрический профиль, включая авторские нормали на углах и индексированные или неиндексированные угловые UV (`faceVarying`); жёсткие рёбра и UV-швы сохраняются. Узкий импорт `UsdPreviewSurface` переносит непрозрачные RGB, шероховатость и металличность. Чтобы вывести их с прямыми статическими сетками в новый USDA, добавьте `--preserve-usda-materials`; без флага экспорт остаётся геометрическим. Импорт `displayColor` сохраняет точные линейные цвета на вершинах сетки без UV или привязки материала; для экспорта цвета используйте GLB. Изображения, кости и анимация не переносятся; произвольные USD-сцены и контейнеры `.usd`, `.usdc`, `.usdz` не поддерживаются. [Границы обмена](docs/usda-roundtrip.md). Экспорт без расширения по-прежнему создаёт GLB.

- **PLY** — `rozzmodeling export --scene project.json --out model.ply` записывает статические треугольники в бинарном PLY 1.0 (little-endian); `rozzmodeling import --asset model.ply --out mesh.json` читает треугольный PLY 1.0 в ASCII и в обоих порядках байтов (`binary_little_endian` и `binary_big_endian`). Мировые XYZ и порядок индексов сохраняются; единицы и оси не записываются. При наличии авторских нормалей и первого набора UV сохраняются нормали и вершинные `s/t` в соглашении Blender: `(u, 1 − v)` относительно GLB. Дополнительные данные, которые нельзя без потерь прочитать, дают явную ошибку. Большие сетки могут сохраняться в JSON с компактными индексами без изменения лимита 2 МиБ; предыдущие JSON-проекты по-прежнему читаются. При привязанной PNG-карте экспорт PLY вернёт ошибку до записи. Для сохранения карты используйте GLB. Для статических сеток с разными наборами UV и нормалей используйте отдельный [архив частей PLY](docs/ply-pieces.md).


- **Текстовый glTF** — `export --scene model.json --out model.gltf` создаёт один JSON-файл со встроенным бинарным буфером, а `import --asset model.gltf --out editable.json` открывает его как статическую сетку. Нормали, UV0 и поддерживаемые PNG-каналы PBR переносятся как в GLB. Не загружаются внешние ресурсы, отдельные URI изображений, риги или анимации. Текстовый файл ограничен 16 МиБ; для больших сцен используйте GLB. Без расширения по-прежнему сохраняется GLB.

- **Статический экспорт OBJ** — `export --scene model.json --out model.obj` пишет мировые координаты, порядок обхода, нормали вершин и первый UV-набор. Для OBJ меняется начало отсчёта V без ограничения диапазона UV. MTL, материалы, карты, риги и клипы не переносятся; сцена с назначенной картой или активным локальным сгибом отклоняется. Для устранения последнего нужно отключить сгиб или явно выпечь его в GLB. Импорт `import --asset model.obj --out editable.json` сохраняет заданные UV0 и нормали по углам граней. Если нормалей нет, используется такое же сглаживание по группам, в том числе по обе стороны UV-шва. MTL не открывается.

Кнопка **Quality** и клавиша **Q** открывают отчёт о сетке. Балл показывает долю треугольников, прошедших все проверки; это техническая метрика, а не оценка красоты. Тот же отчёт доступен в CLI и MCP. Сравнение двух PNG отдельной командой показывает измеряемое различие, а не художественный рейтинг.

```powershell
.\RozzModeling.exe quality --scene imported.json
.\RozzModeling.exe quality --reference reference.png --candidate preview.png
.\RozzModeling.exe trace --preset studio --samples 64 --adaptive-error 0.06 --sun-angle 5 --lens-radius 0.04 --focus-distance 5.6 --hdr --out studio.hdr
```

## Управление ИИ без облачного сервиса

Запуск MCP-сервера по stdin/stdout:

```powershell
.\RozzModeling.exe mcp --scene island.json
```

В MCP-клиенте укажите полный путь до exe как `command`, а `["mcp"]` или `["mcp","--scene","абсолютный-путь-к-сцене.json"]` как `args`. Сервер работает с процессными копиями сцен, не принимает пути или системные команды от модели и не отправляет запросы наружу. Для полной справки запустите `RozzModeling.exe --help` или откройте [AI_API.md](AI_API.md).

## Совместимость и границы

Переносимый пакет 1.1.0 проверен на реальной машине Windows 11 Pro x64 (`Intel Core i5-12450H`, `Intel(R) UHD Graphics`, Vulkan, драйвер `32.0.101.5972`, 15.7 ГБ ОЗУ): нативное окно `window-gpu` показывает **59.89–60.30 FIFO FPS** на всех 7 сценах без пропусков кадров. См. [BENCHMARKS.md](BENCHMARKS.md) и [проверку пакета](docs/windows-release-receipt.md).

Возможности и ограничения импорта, локального ИИ-интерфейса и моделирования перечислены в [KNOWN_ISSUES.md](KNOWN_ISSUES.md). Манекен поддерживает скелетную анимацию на лицензированной сетке, но не заменяет систему захвата движений, физику одежды и симуляцию волос. Эквивалентность Unreal Engine и фотореализм на любом компьютере не заявляются.

Из исходников: Rust stable, `cargo build --locked --release --all-features`. Для сборки окна под Linux нужен X11/XWayland; для чисто headless CPU-сборки используйте `--no-default-features`.

This software is based in part on the work of the Independent JPEG Group. Уведомления о лицензиях JPEG: `docs/licenses/jpeg-encoder-0.7.1/` в исходниках и `licenses/crates/jpeg-encoder-0.7.1/` в Windows-архиве.

### Извлечение изображения из KTX2

`rozzmodeling texture-convert --asset example.ktx2 --out level.png --mip 0`
сохраняет один **авторский** mip-уровень из несжатой двумерной текстуры
`VK_FORMAT_R8G8B8A8_SRGB`. Без `--mip` выбирается самый крупный уровень.
PNG сохраняет исходные байты RGB и прозрачности, в том числе цвет полностью
прозрачных пикселей. JSON-отчёт перечисляет размеры всех доступных уровней.
Другие уровни и служебные данные KTX в один PNG не упаковываются. BasisU,
сжатые GPU-форматы и импорт таких материалов из GLB здесь не поддерживаются.
[Профиль формата, ограничения и пример проверки](docs/ktx2-embedded-profile.md).

- **STL** — прежний двоичный экспорт статической геометрии: `export --scene model.json --out model.stl`; импорт: `import --asset model.stl --out editable.json`. Расширение регистронезависимое; без расширения экспорт по-прежнему пишет GLB. Координаты идут без смены масштаба и осей: движок считает их метрами и использует правую систему Y вверх. Сам STL не хранит единицы и оси. Импорт оставляет три отдельных вершины на грань, без сшивания. Импорт читает бинарный STL и [ограниченный ASCII STL](docs/stl-roundtrip.md). UV, материалы, текстуры и скелет не переносятся.

Обратная команда `rozzmodeling texture-convert --asset image.png --out image.ktx2`
записывает один несжатый уровень KTX2 без пересчёта цвета или генерации mip-уровней.
Она принимает статический 8-битный RGB/RGBA PNG с явной меткой sRGB без чересстрочной
развёртки и обрабатывает все хранимые байты цвета и прозрачности без потерь.
Профили ICC/cICP, прозрачность `tRNS`, палитра, градации серого и 16-битные PNG
отклоняются, а не преобразуются молча.

Эталонная авторская модель: [«Янтарный шестилап»](docs/reference-amberback.md). Открывается как обычная нативная сцена `examples/amberback.scene.json`.

Эталон дневного интерьера: [«Переплётная с боковым окном»](docs/reference-daylight-bindery.md). Открывайте `examples/daylight-bindery.scene.json`; точные команды двухракурсной проверки приведены рядом со сценой.

Открытая вода: [«Рассвет в открытом море»](docs/reference-open-sea-dawn.md), нативная сцена без острова. В двух надводных ракурсах настоящие волновые грани отражают солнце при `--water-optics open-sea`.

Прогрессивный CPU-кадр: `trace-progressive --scene examples/trace-composed-media.scene.json --denoise --out composed.png --preview-dir composed-preview`. Промежуточные кадры используют 4, 8 и 16 выборок, итоговый — 32. Используются те же материалы и свет, что в `trace`.
