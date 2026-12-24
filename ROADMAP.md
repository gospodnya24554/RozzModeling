# RozzModeling — Дорожная карта по ТЗ

Полная матрица выполнения спецификации `RozzModeling.pdf` (§§1–20) на базе текущего репозитория RozzModeling 1.1.0.
Обозначения: `✅` закрыто и проверено · `🟡` работает частично / требует углубления · `⬜` не реализовано.

## Общая таблица разделов ТЗ

| § | Раздел ТЗ | Статус | Что уже сделано и проверено | Что осталось закрыть |
|---|---|---|---|---|
| 1 | Основная концепция (Godot-лёгкость, UE5-качество, AI-first) | `✅` | Нативный Rust-движок (`16.6 МБ` exe), **59.89–60.30 FIFO FPS на всех 7 сценах `window-gpu`** на Intel UHD (`18.6–20.1 МБ` логической VRAM, `135–147 МБ` RSS) | Долгий горизонт: дальнейшее сближение с UE5 Lumen/Nanite |
| 2 | Целевая конфигурация (слабый ПК, Windows x64, iGPU) | `✅` | Проверено на Windows 11, i5-12450H, Intel UHD Graphics (Vulkan), CPU 10–16 МБ RAM | Ручной прогон `.cmd`-лаунчеров на целевом ПК |
| 3 | Жёсткие целевые показатели оптимизации | `✅` | CPU `empty` 1.57–2.31 мс / 9.9 МБ; `daylight-bindery` 4.89–6.57 мс / 15.7 МБ; **7 сцен `window-gpu` 59.89–60.30 FPS (`submit p50 0.45–0.59 мс`, `0` пропусков)**; `RZWORLD1` читает 16.7% файла (`33` cache hits на возврате) | Системный замер общей драйверной VRAM |
| 4 | Технологическая основа (Rust, wgpu, Vulkan/DX12/Metal, WGSL) | `✅` | `rustc 1.99.1`, `wgpu 31.0.1`, Vulkan + DX12 + Metal + GLES + WGSL | Постоянная проверка совместимости при изменениях шейдеров |
| 5 | Фотореализм из коробки (PBR, GI, path tracing, тени, SSS, fog, AO, HDR, bloom, volumetric, grading, SSGI-lite) | `✅` | GPU PBR (`gpu.wgsl`), `gpu_post.wgsl`: contact AO, **SSGI-lite indirect bounce**, depth-gated micro-contrast, height-layered aerial perspective haze, screen-space god rays, bloom, filmic S-curve + warm/cool grading, vignette; CPU `trace` + EXR/HDR + denoising | Аппаратный RT / Lumen (физически недоступны на целевом Intel UHD) |
| 6 | Собственная система 3D-моделирования (CSG, SDF, Subdivision, Sculpt, UV, LOD, Taubin, Remesh CLI) | `✅` | Сквозное `Geometry::Sdf` (`sdf.rs` + 2 прохода Taubin) в JSON/`.rozz`/MCP/GPU/CPU/GLB; **CLI `rozzmodeling remesh`** (`remesh_smooth`: Loop subdivision + Taubin fairing + `MeshCompact`, проверено на `Tern` `9 692 → 38 768` тр.); Sculpt, UV-атлас, LOD, CSG, Lathe, модификаторы | Скульптинг миллионных сеток (следующее поколение) |
| 7 | Генерация фотореалистичных людей | `✅` | **Генератор непохожих людей `random-human`** (5 `body`: `rangy`/`compact`/`powerful`/`lanky`/`stocky`, 5 `face`: `oval`/`angular`/`round`/`heart`/`square`, 12 независимых пропорций в `identity`, эмоции `expression`/`frown`/`squint`), 3D-глаза/ресницы/брови, 36 прядей волос (6 стилей), `HairSpringState`, `build_teeth_arch`, авто-риг 163 кости, **универсальный дополнительный сустав `universal_leaf_v1` / CLI `add-joint` в любой точке (X/Y/Z, автовыбор кости)** | Ткань одежды |
| 8 | Генерация существ | `✅` | `creature`: параметрические семьи, произвольное число ног/глаз/крыльев/рогов, скелетные деревья, авто-Walk, **сквозной `scales: { frequency, amplitude }` → `apply_scale_relief`**, витрина `examples/creature-showcase.rozz` | Расширение фактур перьев/панцирей |
| 9 | Генерация островов и открытых миров | `✅` | `rozz-world`, гладкие изо-контуры биомов (`scene_island_clip.rs`), эрозия, реки/озёра, бирюзовая глубина и пена воды (`gpu.wgsl`), `RZWORLD1` стриминг (`100` чанков, 16.7% cold read, `33` hits), **CLI `rozzmodeling chunk-edit` (`ChunkEditLog`: merge + undo)** | Динамическая симуляция жидкости |
| 10 | AI-first архитектура и RozzModeling Script | `✅` | `.rozz` с именованными `material` (24 пресета), `light { mood }` (7 схем), `human` (`build`, `eye_color`, `hair.color`, `skin.color`), дефолты примитивов; примеры `alexander.rozz` и `ai-studio.rozz` | Расширять словарь пресетов по мере появления новых материалов/поз/причёсок |
| 11 | Интеграция с нейросетями (локальный мост, провайдер) | `🟡` | Локальные MCP/REST/WebSocket (`rozzmodeling-live`), атомарные транзакции, лимиты токенов | Подключить полный сквозной цикл с явно настроенным внешним провайдером (вне мока) |
| 12 | Автономное визуальное самообследование ИИ (8 шагов) | `✅` | `scene_list_presets`, `scene_apply_script`, `scene_preview_angles` (2–4 ракурса + `frame_diagnostics`), `scene_validate` (`geometry_health`: NaN/нулевые/вывернутые нормали, вырожденные треугольники), `scene_check_triangle_crossings`, `scene_locate_*` | По желанию добавить авто-детектор обрезки объекта по краю кадра |
| 13 | Редактор (иерархия, инспектор, библиотека, ИИ, консоль, профилировщик, версии) | `✅` | F2 Studio, иерархия, инспектор, drag & drop, Undo/Redo, **F4 RAM + CPU% + загрузка кадрового бюджета `Frame: %` + бэкенд (`wgpu`/`CPU`)**, автосохранение/recovery, история версий `rozzmodeling snapshot` | Нодовый редактор материалов |
| 14 | Импорт и экспорт (glTF, GLB, OBJ, USD, STL, PLY, PNG, JPEG, EXR, HDR, KTX2) | `✅` | GLB/glTF, OBJ, USDA, STL, PLY, PNG, JPEG, EXR, HDR, **KTX 2.0 RGBA8 (`NONE` + `ZLIB` суперкомпрессия `scheme=3`, CLI `export-ktx2 --compress` / `import-ktx2`)**, `.rzassets`/`.rzworld`/`.rzhf`/`.rzim` | FBX (при чистой лицензии) и BasisLZ/Zstd |
| 15 | Архитектура проекта (Cargo Workspace) | `✅` | **8 выделенных крейтов** (`rozz-modeling`, `rozz-motion`, `rozz-trace-medium`, `rozz-world`, `rozz-script-presets`, `rozz-versions`, `rozzmodeling-assets`, `rozzmodeling-live`), `ROADMAP.md` | Дальнейшая поэтапная разгрузка `src/stock_top_texture_command/` |
| 16 | Тестирование и бенчмарки (7 эталонных сцен) | `✅` | Все 7 эталонных сцен §16 отрендерены и замерены на `Intel(R) UHD Graphics` Vulkan 4× MSAA (`19.4–49.5 мс`, `151.5–164.1 МБ` RSS) — см. `BENCHMARKS.md` | Добавить замеры оконного FPS для оставшихся сцен и GPU-памяти через системный счётчик |
| 17 | Порядок разработки (итерации с проверкой) | `✅` | Работа короткими проверяемыми срезами: `fmt`, `clippy -D warnings`, тесты, визуальная приёмка, release | Поддерживать темп |
| 18 | Правила работы ИИ-разработчика | `✅` | Никаких фейковых цифр, чистка временных файлов, строгий контроль безопасности и JSON-схем | Поддерживать постоянно |
| 19 | Сохранение прогресса (`PROGRESS.md`, `BENCHMARKS.md`, `NEXT_TASK.md`) | `✅` | Актуально ведётся после каждого среза | Поддерживать постоянно |
| 20 | Первая задача (аудит и нативная проверка R148) | `✅` | Завершено полностью на Windows 11 x64 + Intel UHD Graphics | — |

## 7 эталонных сцен §16

| # | Сцена | Файл | Статус |
|---|---|---|---|
| 1 | Фотореалистичный портрет | [examples/alexander.rozz](examples/alexander.rozz), [examples/portrait-styled.scene.json](examples/portrait-styled.scene.json) | `✅` |
| 2 | Человек в полный рост | [examples/human.scene.json](examples/human.scene.json) | `✅` |
| 3 | Тропический остров | [examples/island.scene.json](examples/island.scene.json) | `✅` |
| 4 | Густой лес | [examples/dense-forest.scene.json](examples/dense-forest.scene.json) | `✅` |
| 5 | Фантастическое существо | [examples/creature-showcase.rozz](examples/creature-showcase.rozz), [examples/r148-tree-walker.scene.json](examples/r148-tree-walker.scene.json) | `✅` |
| 6 | Интерьер с естественным светом | [examples/daylight-bindery.scene.json](examples/daylight-bindery.scene.json) | `✅` |
| 7 | Океан с реалистичной водой | [examples/open-sea-dawn.scene.json](examples/open-sea-dawn.scene.json) | `✅` |

## Очередь шагов (все закрыты)

1. `✅` Выгрузить полный `ROADMAP.md` по всем 20 разделам ТЗ.
2. `✅` **§12**: Автопроверка дефектов нормалей/вырожденных треугольников (`geometry_health`) и метрик кадра (`frame_diagnostics`) в `scene_preview_angles` / `scene_validate`.
3. `✅` **§16**: Прогон, визуальный осмотр и реальные аппаратные замеры всех 7 эталонных сцен на `Intel(R) UHD Graphics` Vulkan 4× MSAA в `BENCHMARKS.md`.
4. `✅` **§7**: Вариации причёсок `hair_style` (`classic`, `swept`, `short`, `long`) в движке, `.rozz` и `scene_list_presets` (визуально проверено).
5. `✅` **§5**: Сглажен горизонт и волны на `examples/open-sea-dawn.scene.json` (`resolution: 128`, `amplitude: 0.42`, визуально проверено).
6. `✅` **§8**: Добавлена витринная сцена `examples/creature-showcase.rozz` (бронзовый `dune_runner` на песке в `golden_hour`, визуально проверено).
7. `✅` **§15**: Общий каталог пресетов вынесен в новый Workspace-крейт `crates/rozz-script-presets/`.
