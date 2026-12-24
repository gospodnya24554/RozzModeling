# Next validation

## После нативной проверки R148 на Windows 11 x64

Нативная проверка CLI, `window-gpu` (Intel UHD Graphics, Vulkan, 59.97 FIFO FPS), внеэкранного GPU `render`, парного замера `capture_weak_pc_pair.py`, `RZWORLD1` и полного прогона тестов MSVC (`fmt` / `clippy` / `cargo test --locked --all-features --workspace`) выполнена. Результаты записаны в [BENCHMARKS.md](BENCHMARKS.md) и [PROGRESS.md](PROGRESS.md).

Следующие приоритеты:
1. Ручной интерактивный прогон `.cmd`-лаунчеров из корня пакета, drag & drop, F2/F4 и живого редактора с `wgpu::Surface` (теперь с `gpu_post`, depth-based contact AO и выровненной 3D-причёской).
2. Опциональный GPU-путь для MCP preview/multi-view (сейчас `scene_list_presets`, `scene_apply_script` и `scene_preview_angles` работают быстро и без окна на CPU).
3. Лёгкая структурная декомпозиция корневого крейта (`src/`, особенно `src/stock_top_texture_command/`) по крейтам Workspace и сведение матриц совместимости CPU/GPU/экспорта.
4. Вариации/физика причёсок и мягкий тон губ (§7), а также сближение неба/IBL между `src/gpu.wgsl` и CPU `trace.rs`.

## После R148

На целевом Windows x64 открыть окно, повторить drag & drop, проверку native Surface и резервный CPU-путь. Проверить стриминг по одному и тому же маршруту при указанном диске, отдельно измерить рабочую память и темп показа. Сравнить конкретные сцены §16 на одинаковом оборудовании. Использовать явно настроенного провайдера только в пределах разрешённой проверки; локальный макет подтверждает формат запроса, событий и лимит, а не внешний сервис.

В развитии остаются произвольный скульптинг больших сеток, офлайн/рантайм-анимация более сложной одежды, расширение автоматически построенных ригов, физически точная трассировка среды и настоящие GPU/FPS/RSS измерения на целевом ПК.

## После R147

На нативной Windows x64 запустить кандидата, открыть обычное окно с автоматическим Surface/CPU, проверить Studio, локальный мост и чтение нескольких страниц `.rzassets`. Повторить согласованные образцы §16 на целевом ПК и записать FPS, RSS, память GPU и время полного рендера как отдельные измерения.

Следующий крупный цикл определять по оставшимся пунктам ТЗ. Среди них: совместное редактирование видимых чанков большого мира, полноценный цикл с явно настроенным провайдером и новые модели людей без общего шаблона. Не считать текущие параметрические вариации и ограниченные страницы реализацией этих пунктов.

## После R146

На реальной Windows x64 отдельно проверить сборку, обычное окно с автоматическим переключением Surface/CPU, пять переносимых CLI-команд и безопасность локального управления. Затем выполнить §16 на согласованном железе: отдельные FPS окна, память CPU/GPU и время финального рендера. Не выводить эти результаты из Linux Xvfb, программного Vulkan или кросс-линковки.

Дальше расширять существующие общие подсистемы вместо новых независимых профилей. Для локального моста сначала проверить больше разрешённых документных транзакций и полный цикл §12 с явно настроенным провайдером; текущий ограниченный мост его не заменяет.

## После R145

На Windows x64 проверить `render-indexed` на локальном NTFS: два непохожих тайла, порядок кадров, отчёт о выбранных диапазонах, отказ на существующем PNG. Только после этого измерять время и память на слабом ПК. Окно RZIMT1, фоновое чтение и подключение ИИ к редактору остаются отдельными задачами.

## После R144

На нативной Windows x64 повторить вывод PNG/HDR/EXR для примера карты нормалей и отказы файлового профиля на локальном NTFS. Сочетания карт, анимацию и прогрессивный режим не включать без отдельных контрольных сцен.

## После R143

Запустить F4 на целевом Windows ПК и сверить рабочий набор процесса и переходы простой → движение → простой. Отдельно измерить частоту фактически отображённых кадров и общую память GPU на целевой конфигурации; счётчик выдачи кадров CPU-редактором этого не заменяет.

## После R142

На реальном Windows x64 с локальным NTFS проверить прямой APNG для Bo Walk/Run и второго рига, отличающиеся декодированные кадры, отказ на существующем файле и отсутствие недописанного результата. Отдельно проверять живое окно, перенос RZIMT1, слабый ПК и UE5: эти результаты не следуют из кросс-сборки APNG.

## После R129

Следующий ограниченный шаг для §9: от одного проверяемого поворота предплечья к явному сохранению нескольких поз без изменения исходных клипов. Для §7 сначала сравнить стоимость соседних окон при движении камеры, прежде чем расширять чтение. Не включать LINEAR в неподдерживаемые GPU или trace режимы без отдельных точных контролей. Проверки нативного Windows, реального GPU, слабого ПК и UE5 остаются отдельными.

## После R128

Продолжить §9 от одного переносимого актёра к редактируемому сохранению поз: сначала определить точные границы повторного открытия и экспорта. Для §7 сохранить атомарность конечного просмотра рельефа при следующем шаге к подгрузке. Не включать LINEAR в неподдерживаемые GPU/trace-пути без отдельной проверки качества. Сравнение UE5, Windows, живое окно и физический слабый ПК остаются отдельными проверками, которые Linux не заменяет.

## Внутренняя работа после R114

Следующая цель по §9 ТЗ: проверить, можно ли сохранить один внешний GLB
со скелетом, весами и одним проигрываемым клипом в автономном проекте,
затем открыть его без исходного файла и экспортировать без потери
поддерживаемых данных. Первый критерий: несколько авторских ключей и хотя
бы одно промежуточное положение совпадают с независимым расчётом, а
неподдерживаемые данные не отбрасываются молча. Команда статического
снимка, её лимиты и совместимость прежних проектов не меняются.
Решение о нативном хранении принимать после проверки формата сцены,
бюджета памяти и размера и существующего конвейера анимации.

Ниже перечислены отдельные проверки для последующей приёмки, а не
поручения пользователю. Сначала довести внутреннюю сборку; Windows,
физический GPU и сравнение с UE5 проверять только на доступной
авторизованной конфигурации, не по кросс-сборке или Mesa.


On physical Windows, open an exported geometry-only OBJ in a separate editor and compare world points, authored normals and UV0. No MTL or sidecar is expected. Also repeat OBJ → native scene → OBJ using the asymmetric fixture from tools/verify_obj_read.py and compare per-corner UV and normals. Check explicit refusal when one face mixes reference modes.

On physical Windows, copy only the exported `.gltf` into an empty directory and import it with a separate viewer. Check triangle count, first UV set and the embedded PNG map. No sidecars are expected for the supported static subset.

On physical Windows, also open a native `trace --exr --out studio.exr` export in a linear-aware EXR viewer. The headless Linux float32 checks do not establish Windows application compatibility or hardware performance.

Run the packaged executable on real Windows 10/11 x64. Open all four launchers from a directory whose path contains spaces. Verify save and screenshot, character playback and clip switching, a GLB import into a third-party viewer, terrain travel through several chunk boundaries, and the Quality panel. Run the optical trace and an offscreen GPU render, recording adapter identity, RSS and frame times separately from CLI render times. Do not infer hardware performance from Linux Mesa or Xvfb results.

On physical Windows, also open a binary STL exported from an offset asymmetric model in a separate viewer. Set the viewer's units/axes explicitly and compare world bounds and face count; STL encodes no unit or axis metadata. Verify that a malformed file cannot replace an existing JSON project.

For the embedded PNG milestone, re-run tools/verify_embedded_png.py with --ffmpeg after integrating. On Windows, open the textured native project in the CPU editor and compare the four painted regions to the reference PNG. Native GPU OPAQUE and binary MASK have separate software-GL witnesses. Geometry-only export still rejects attached textures. Offline CPU trace accepts scoped OPAQUE base-color and metallic-roughness PNG; Scoped [static binary MASK](docs/trace-binary-mask.md) has a separate fixed-SPP pinhole path. It is not supported with normal/data maps, denoising, animation, water optics or progressive rendering. Normal maps and mapped water optics remain outside the final tracer. Verify the separate fixed-SPP pinhole mapped-denoise profile with tools/verify_trace_mapped_denoise.py; it is not general textured denoising.

Use `tools/verify_masked_png.py` with a fixture from `tools/verify_embedded_png.py --proof-dir` to compare camera cut-outs and real receiver shadows to explicit holes. Repeat in the Windows CPU editor on the target computer; this is a CPU witness only, not weak-device timing or alpha support in the tracer.

On a physical GPU and Windows, reproduce the geometry-oracle pixel controls of `tools/verify_gpu_opaque_png.py` and `tools/verify_gpu_mask.py` with an equivalent adapter gate. Check both fixed depth and soft RGBA blocker holes with the native MASK tests documented in BENCHMARKS; report the tested adapter and case separately. The existing forced software-GL proof is not hardware timing.

On physical Windows, repeat the opt-in finite-water EXR witness with a pinned camera above the sheet. Record only actual visual/compatibility results. Do not count this as interactive water, fluid simulation, caustic validation or a weak-device throughput result.

On the physical Windows target, only after setup, re-run the two-view shore verification documented in docs/static-shoreline-foam.md with NumPy and a separate FFmpeg decoder, or inspect its retained EXRs. Keep the finite proxy separate from a dynamic water or weak-device performance result.

On a physical GPU or Windows, repeat the static OPAQUE authored-normal geometry controls in `tools/verify_gpu_normal.py` with the target adapter gate adapted. Compare the clipped reflected chart, same-PNG color/normal alias and fixed/soft shadows before profiling. The current GPU witness is software Linux OpenGL only; do not infer hardware speed.

On the physical Windows target, open the static Amberback scene in the editor and independently reread its GLB. The reference does not test animation, a creature generator or a performance target.

For metallic-roughness compatibility, repeat the independently tessellated 3×2/2×3 CPU texture controls with `tools/verify_metallic_roughness.py` and inspect the preserved raw G/B map in a separate glTF program on physical Windows. Repeat the scalar linear EXR and zero-alpha visibility controls with `tools/verify_trace_metallic_roughness.py`. These CPU checks do not establish GPU performance or broader glTF/PBR coverage.

On a physical Windows target, open the Daylight Bindery native room and run the documented CPU daylight and real-shutter controls when local FFmpeg and Blender are available. This is not a hardware performance target or a calibrated sunlight test.

For GPU metallic-roughness, repeat the faint highlight, reflected clip and triple-aliased base/normal/data chart on the physical target with its own adapter gate. Verify both real shadow filters before reporting speed. The current witness covers Linux software Mesa OpenGL only.

On the physical Windows target, reproduce the Open Sea Dawn CPU preview and the two static-wave solar controls in docs/reference-open-sea-dawn.md with an independent FFmpeg build. Keep the finite surface and visual correctness separate from fluid simulation, frame rate or device-performance claims.

For same-material binary MASK and authored normals, re-run
`python3 tools/verify_mask_normal.py BIN --proof-dir mask-normal` and the Blender
readback listed in [the authored normal profile](docs/authored-normal-map.md).
The CPU camera, offscreen GPU, native project and static GLB/glTF roundtrips
admit the combination. For offscreen tests use the GPU witness in the same
profile. Trace and the opaque-only bend-anchor picker remain gated.

On the physical target, reproduce the fixed progressive Studio PNG checkpoints and verify cancellation before the atomic rename in an explicitly chosen output directory. Compare actual CPU compatibility and report separate measured timing only after native tests; the current path count is not application speed or an editor/GPU result.

On native Windows, compare aligned and padded GPU PNG captures using the target adapter and exact stored scenes before checking physical memory or latency separately. Software OpenGL parity and removed host staging bytes do not establish either result. See [GPU PNG readback](docs/gpu-png-readback.md).

For the explicit custom-joint MCP preview, verify the signed close-up and
the neutral bind control using tools/verify_mcp_custom_pose.py on Linux
with an actual preceding CLI and FFmpeg. Keep that check separate from
a physical Windows run, shader quality, and performance measurements.

При приёмке скорости в окне повторить ходьбу и бег в сцене с тем же
рисунком на майке. Фиксированный офскрин-замер не измеряет реальные
пропущенные обновления монитора или задержку нажатия «Пауза».

For the Linux X11 stock-shirt reload, repeat the F8 recipe in
[the reload guide](docs/stock-top-live-reload.md) with an actual native
window and both Walk/Run clips. Repeat after refocus and an invalid PNG.
Compare steady playback and request-to-display latency separately when
replaying the new bounded worker on a native desktop. Also measure the
bounded final validation on the UI thread; do not equate this local
one-garment route with asset streaming.

Exercise the opt-in [recovery copy](docs/project-recovery.md) on a live X11
display and physical Windows. Apply an edit, wait without interacting, then
repeat immediately before minimizing. Separately test Save before the deadline
and hard stop after a known completed checkpoint; reopen a separate manually
copied file. Measure UI response on the target disk before making a latency
claim; a timed controller test and a staged-write error are not a live GUI
or process/power-loss witness.
