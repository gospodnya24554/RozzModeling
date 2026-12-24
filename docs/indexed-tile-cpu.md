# Конечный CPU-маршрут: индексированные тайлы RZIMT1

`render-indexed --atlas FILE.rzim --route ROUTE.json --out FINAL.png` reads (synchronously by default) a finite route and renders its final 640×360 image with the existing CPU rasterizer. The input is explicit, local, regular, and finite. Linux x86-64 retains its existing behavior. Windows x64 has a synchronous, local fixed NTFS, new-output-only profile. The new format is **RZIMT1**, not the historical RZTMH1, not RZHF1, not an import/export plug-in or the desktop Live Terrain worker. The default remains synchronous. Neither mode has background rendering, texture, UV, animated mesh, tracing or GPU.

The independent fixture/reference script authors actual closed indexed primitives, ordinary native scenes, and good and corrupted archive examples:

```sh
python3 -B tools/verify_indexed_tiles.py ENGINE --baseline PINNED_PREVIOUS_ENGINE --out NEW_DIRECTORY
# Optional independent syscall receipt on Linux:
python3 -B tools/verify_indexed_tiles.py ENGINE --baseline PINNED_PREVIOUS_ENGINE --out NEW_DIRECTORY --strace strace
```

Each route visit renders the ordered selected meshes together; JSON contains its actual RGBA CRC and mesh counts. Only the last visit commits a file. On Linux, the optional `--cancel-file PATH` is a separate explicit path: creating that regular file cancels at the next checkpoint before final commit, with no signal handler installed. Cancellation or any accepted error after the last image is encoded but before publication leaves an existing final unchanged and does not create an absent one. A final that changes during rendering is refused at the last identity check. For a new destination, atomic no-clobber publication also refuses a competing last-moment creation; there is no inter-process lock for replacement. Output cannot alias the archive or route. A checked explicit regular descriptor, identity checks, exact positioned reads and checksums are used; there is no mmap or compression.

## Синхронный запуск на Windows x64

```powershell
.\RozzModeling.exe render-indexed --atlas level.rzim --route route.json --out final-new.png
```

Команда открывает существующие обычные файлы атласа и маршрута на фиксированном локальном томе NTFS; отдельный выходной PNG должен быть новым, а его каталог уже существовать. Сетевые пути, специальные пути, переходы по точкам повторной обработки Windows и подмена открытых файлов не поддерживаются. При конфликте готовый чужой файл не заменяется. Читаются каталог и тайлы, указанные в маршруте; содержимое всех тайлов заранее не загружается и не проверяется. Публикуется кадр последней точки маршрута.

Для готового примера из папки `examples` передайте `--atlas examples/indexed-quickcheck.rzim --route examples/indexed-quickcheck-route.json`. Точки маршрута выбирают тайлы 0, 63 и снова 0; ожидаются два чтения полезной нагрузки и одно попадание в кэш.

На Windows параметры `--prefetch`, `--context` и `--cancel-file` для этой команды недоступны. Паковка и извлечение доступны также на локальном NTFS Windows x64. Отдельный X11-просмотрщик остался в Linux. Кросс-сборка EXE проверяет совместимость сборки, не запуск на Windows.

## Byte layout (little endian)

Header is 64 bytes: magic `RZIMT1\0\0` at byte 0, u32 size 64 at 8, reserved zero at 12, u32 tile count (1..1024) at 16, u32 directory stride 64 at 20, u64 directory offset 64 at 24, u64 exact file size at 32, u32 IEEE directory CRC at 40, zero bytes 44–59, u32 header CRC over bytes 0–59 at 60. The file may not exceed 64 MiB.

Each 64-byte directory entry is a u32 ordinal (0-based), u32 vertex count (3..1024), u32 triangle count (1..2048), u32 payload CRC, u64 payload offset, u32 payload bytes, u32 reserved zero, RGB/roughness/metallic as five f32 in 0..=1, and 12 zero bytes. The first offset is 64 + 64 × number of entries; payloads are contiguous in ordinal order and the last ends at the exact EOF. Each payload is XYZ plus unit normal XYZ (six float32 values per vertex), then three u32 indices per triangle, preserving winding. Positions are finite world metres, Y up, in −8192..8192. Total bytes per entry must equal `24 × vertices + 12 × triangles`, at most 49,152. No flags, gaps, dynamic metadata or trailing bytes are accepted.

Route JSON is at most 16 KiB: version 1, native `light` and 1..8 `visits`, each with a native `camera` and 1..2 unique increasing `tiles` IDs. Footer text, unknown fields, malformed bounds, indices, CRCs, source identity or routes are rejected. Only demanded payloads are read and checked; it is not a scrub of the entire file.

JSON distinguishes the logical ranges, calls to positioned reads and transferred bytes. It reports the maximum payload retained in the two-entry LRU (at most 98,304 bytes) and its one staging buffer (at most 49,152 bytes), separately from catalog storage. Those fields exclude renderer geometry/frame and caches, kernel cache and process memory. The synchronous receipt is not about wall time, hardware RAM, native Windows, or speed.


## Optional one-tile read-ahead (Linux x86-64 only)

`render-indexed --atlas FILE.rzim --route ROUTE.json --out FINAL.png --prefetch`
uses the same file, CPU renderer, tile order, and guarded publication. A single
scoped I/O worker reads and validates **only the first real cache miss of the
next visit** while the current frame renders. The worker takes ownership of
the existing single raw staging buffer, not a second copy. Only the matching
next demand puts it into the main-thread LRU or reports its validation error.
The worker is joined before final publication or before a failed command
returns. Single-visit routes do not spawn it. There is never a partially
published frame or a wider queue.

The opt-in JSON adds `prefetch` receipts: measured monotonic intervals for
that real positioned read plus validation and for the actual CPU render.
`overlap_ns` is the intersection of those intervals in that particular run;
it may be zero, and is not a benchmark or a promise of a speedup. The normal
`atlas` fields still count only the original ordered requests. The raw-cache
figures do not include the worker stack, renderer, or process memory.

The existing explicit `--cancel-file PATH` still returns typed cancellation
at checkpoints. A pending bounded regular-file read can finish before the
thread joins. The mode does not install a signal handler; historical SIGINT
cleanup and historical RZTMH1 wire compatibility are not implemented here.

```sh
python3 -B tools/verify_indexed_prefetch.py NEW_ENGINE \
  --baseline ISSUED_R63_ENGINE --pre-indexed ISSUED_R57_ENGINE --out NEW_DIRECTORY
```

The test runs real matching CPU geometry and checks exact PNG bytes and
independently decoded RGBA. It requires observed positive overlap on both
eligible transitions in the same successful routed run, not merely a
spawned thread or a queued job.

## Упаковать собственный проект

На Linux x86-64 и Windows x64 (локальный NTFS) команда сохраняет новый архив RZIMT1 из явно указанного
нативного проекта:

```sh
rozzmodeling pack-indexed --scene level.scene.json --out level.rzim
rozzmodeling render-indexed --atlas level.rzim --route route.json --out final.png
```

Для конечного окна заранее заданных высот есть явный флаг
`--height-atlas FILE.rzhf`. Он поддерживает ровно один прямой, нетекстурированный
Terrain полного разрешения (8 или 16 ячеек на тайл) и сохраняет обычный RZIMT1
без ссылки на исходник. См. [формат и условия RZHF1](height-atlas-rzhf1.md#bake-a-finite-authored-window-for-indexed-routes).


Берутся сгенерированные сетки в их обычном порядке: одна готовая сетка на
тайл, без разбиения или объединения. Поддерживаются непосредственно
сохранённые статические сетки (в том числе их компактное представление)
и конечный процедурный рельеф. В архив входят мировые позиции, нормали,
индексы и скалярные материалы. Параметры процедурного рельефа остаются
в исходном проекте: его детализация запекается с исходной камерой.
Камера, свет и список видимых тайлов по-прежнему задаются в маршруте
отдельно. Номера тайлов начинаются с нуля и не совпадают обязательно
с номерами объектов.

Исходный JSON не меняется. Файл назначения должен отсутствовать; каталог
должен находиться на локальной файловой системе, поддерживающей жёсткие
ссылки. Публикуется только готовый файл. Исключительный сбой очистки
временного файла после публикации может оставить полную копию на диске
даже при сообщении об ошибке; незавершённый архив не публикуется.
Тайл, который выходит за лимит
или который старый рендерер не сможет восстановить без изменения
поддерживаемых данных, отклоняется. Например, рельеф 32×32 без упрощения
даёт 1 089 вершин на чанк и не проходит лимит 1 024. UV, текстуры,
риг, анимация и неподдерживаемые объекты не отбрасываются молча.

`directory_staging_bytes` и `payload_staging_bytes` показывают отдельно
буфер таблицы и один буфер записи тайла. Это не вся оперативная память:
нативный проект и уже сгенерированная геометрия хранятся отдельно.
Это подготовка данных для ограниченного CPU-маршрута, не загрузка текстур,
не потоковая подгрузка в окне редактора. Нативный запуск Windows для кросс-собранного кандидата не проверен.

Проверка записанных байтов, кадров и отказов с реальным прежним читателем
(для независимой расшифровки PNG нужен локальный FFmpeg):

```sh
python3 -B tools/verify_indexed_producer.py ENGINE --baseline PREVIOUS_ENGINE --out NEW_DIRECTORY
```

## Просмотр точек маршрута в отдельном окне

Для настольной сборки Linux x86_64 с X11:

```sh
rozzmodeling window --indexed-atlas level.rzim --indexed-route route.json
```

Просмотрщик показывает первую точку маршрута, когда она готова. Для перехода
используйте кнопки **Previous / Next** или стрелки влево и вправо, для выхода
**Esc**. Камера, освещение и один или два тайла на точку берутся из явно
заданного маршрута. Свободной камеры, произвольного выбора видимых тайлов,
редактирования и сохранения проекта в этом окне нет. Оба файла только
читаются. Сам просмотр ничего не записывает: команда не сохраняет PNG
и не меняет формат архива.

Таблица архива читается один раз, а данные геометрии берутся только для
запрошенной точки. У фонового рабочего потока одно задание; быстрые переходы
оставляют один последний ожидающий запрос. Уже начатый запрос может
завершиться, но устаревший результат не заменит кадр. Пока новая точка
готовится или если её тайл не читается, остаётся последний полный кадр.
Обнаруженная подмена или изменение открытого файла по разрешённому пути
останавливает сеанс, не подменяя изображение. Перенаправление символической
ссылки на родительскую папку не переключает уже открытый сеанс на новый
файл. Чтобы читать изменённые данные, откройте просмотрщик заново.

Если новая точка выбирает тот же упорядоченный набор тайлов, что и
уже показанный кадр, рабочий поток может использовать готовые сетки после
повторной проверки обоих файлов. Камера всё равно берётся из новой точки,
кадр пересчитывается полностью. Устаревший или не показанный результат
не даёт права на переиспользование, а отличный набор тайлов не держит
старые сетки параллельно с новыми. Для маршрутов без повторяющихся
наборов дополнительных сеток в простое нет.

Внеэкранная проверка 15 показов точек маршрута по архиву из 1 024 тайлов:
при повторяющихся наборах общий объём выделений под массивы позиций,
нормалей и индексов уменьшился с 1 177 200 до 549 360 байт, а чтения
данных тайлов — с 21 до 12. При маршруте без совпадений эти числа
не меняются (1 177 200 байт и 23 чтения). В обоих случаях RGB и все
значения глубины `f32` совпали. В простое повторяющийся набор может
оставить один набор сеток: 26 448 байт в этом тесте, до 98 592 байт
на отдельно проверенной паре тайлов максимального размера. Это не
полная память процесса и не результат замера скорости. Буферы кадра,
рендерера и исходных тайлов учитываются отдельно.

Самостоятельную внеэкранную проверку без внешних файлов запускает
`cargo test new_camera_on_identical_presented_tiles_keeps_exact_color_depth_and_does_not_rebuild`.

### Память RGB-кадра

Рабочий поток теперь передаёт готовый RGB-буфер 640×360 без копии целого
кадра. Одновременно нужны не более двух таких буферов: показанный кадр и
один буфер для следующего. Старый кадр остаётся доступен, пока система
не примет новый; устаревшие пиксели можно освободить или использовать
как память для следующего расчёта, но нельзя показать вместо выбранной
точки. Однопоточный рендер по-прежнему переиспользует подтверждённые
пиксели неба при тех же лучах. На маршруте с фиксированной камерой
эта оптимизация сработала в 14 кадрах из 15, как и до изменения.

Внеэкранные переходы, поворот и проигрывание по архиву из 1 024 тайлов
дали 64 кадра с совпадающими RGB и всеми значениями глубины `f32`.
Пиковая суммарная ёмкость RGB-буферов перед показом снизилась с
2 764 800 до 1 843 200 байт. Передача убрала 58 982 400 байт полных копий
на этих 64 кадрах. Отдельно в тесте с фиксированной камерой рендерер
перенёс в новые буферы 9 477 272 байта подтверждённых пикселей неба.
Прежняя копия в холст с интерфейсом осталась (1 024 000 байт ёмкости
отдельно). Глубина `f32` занимает отдельно 921 600 байт;
сетки, прочие буферы рендера и системная память в эти числа не входят.
В простое третий RGB-буфер не удерживается. Это не общий RSS, не замер
FPS и не испытание живого окна X11.

### Повернуть камеру вокруг точки маршрута

```sh
rozzmodeling window --indexed-atlas level.rzim --indexed-route route.json --indexed-orbit
```

**A / D** поворачивают камеру влево и вправо на 15° вокруг цели текущей
точки, до 60° от исходного ракурса в каждую сторону. **R** точно возвращает
исходную камеру. Высота, цель, поле зрения и свет не меняются. Стрелки и
**Previous / Next** по-прежнему переходят между заданными точками и
начинают с их авторской камеры.

Поворот использует только один уже показанный набор из одного или двух
тайлов: соседние тайлы не подгружаются, даже если на новом ракурсе виден
край геометрии. Если другая точка ещё загружается или её тайл не прочитался,
поворот недоступен до показа готовой точки. Пока рассчитывается ракурс
или если он выходит за границы допустимой камеры, остаётся последний
полный кадр. Подмена открытого файла останавливает сеанс и не заменяет
кадр. Сам поворот ничего не записывает.

Только с этим флагом просмотрщик удерживает готовые сетки и для точки,
набор тайлов которой больше нигде не повторяется. Второго набора в памяти
нет. Поворот и сброс не читают данные тайлов заново и не строят сетки,
но каждый раз рассчитывают новый CPU-кадр. Проверка
`cargo test --features desktop 'desktop::indexed_view::orbit_tests'`
сравнивает все RGB и значения глубины `f32` с отдельными нативными
кадрами. Это внеэкранная проверка, не замер скорости или проверка окна X11.

Размер CPU-кадра 640×360. Как и у конечной команды, это ограниченная
геометрия без UV, текстур и анимации, а не потоковая загрузка произвольного
мира. Внеэкранные проверки охватывают реальный рабочий поток, чтение
с диска и совпадение кадров; они не устанавливают скорость, работу в
живом окне X11 или наличие поддержки Windows и GPU.

### Проиграть точки заданного маршрута

```sh
rozzmodeling window --indexed-atlas level.rzim --indexed-route route.json --indexed-playback
```

Просмотрщик остаётся на паузе, пока вы не нажмёте **Пробел** в активном
окне после появления первого полного кадра. Следующий запрос отправляется
через секунду после показа предыдущего кадра. Если чтение или расчёт
занимает больше времени, остаётся последний полный кадр. Пропущенные
секунды не приводят к пропуску точек или ускоренному переходу.

**Пробел** останавливает автоматические переходы; уже запрошенная точка
может показаться ещё один раз. Переход вручную, поворот камеры, захват
маршрута и потеря фокуса тоже ставят просмотр на паузу. В конце списка
проигрывание останавливается без повтора. Камеры не интерполируются,
тайлы вне заданных точек не читаются, новых файлов не создаётся.

На архиве из 1 024 тайлов все восемь проверенных кадров совпали с
отдельными нативными кадрами по RGB и глубине `f32`; при проходе были
прочитаны только шесть нужных диапазонов тайлов. Это внеэкранная проверка
выбора и показа кадров, не замер скорости и не испытание живого окна X11.

### Сохранить показанный ракурс для дальнейшего редактирования

```sh
rozzmodeling window --indexed-atlas level.rzim --indexed-route route.json \
  --indexed-orbit --indexed-capture-route framing.route.json
```

Поверните камеру и нажмите **Capture route**, когда новый кадр уже показан.
Кнопка сохраняет одну точку обычного маршрута: точный ракурс, исходный свет
и тот же порядок одного или двух тайлов. Ни архив, ни исходный маршрут
не меняются. Запуск и закрытие окна сами по себе ничего не сохраняют.

Нужно новое имя `.route.json` в существующей папке без символических
ссылок или переходов `..` в пути. Попытка одна на запуск; чужой файл
не будет заменён. Пока готовится другой кадр, кнопку использовать нельзя.
Смена любого входного файла или папки назначения до публикации отменяет
захват. Запись короткого JSON проверяется и публикуется целиком; скорость
локальной файловой системы не гарантируется. Повторно читать данные
тайлов для самого захвата не нужно.

Сохранённый маршрут не содержит геометрию: для его просмотра нужен исходный
атлас. Чтобы получить обычный переносимый проект, извлеките точку **0**:

```sh
rozzmodeling extract-indexed --atlas level.rzim --route framing.route.json \
  --visit 0 --out selected.scene.json
rozzmodeling window --scene selected.scene.json
```

Внеэкранная проверка с реальным захватом и извлечением сравнивает
все RGB, глубину `f32`, сетки и материалы до и после переносимого
открытия. Живое окно X11 и Windows в этой проверке не использовались.

## Сохранить одну точку маршрута как редактируемую сцену

```sh
rozzmodeling extract-indexed --atlas level.rzim --route route.json --visit 3 --out selected.scene.json
rozzmodeling window --scene selected.scene.json
```

`--visit` — номер записи с нуля, а не номер тайла. Команда берёт одну
точку из явно указанного маршрута и читает только её один или два тайла
в порядке маршрута. Таблица архива и сам маршрут проверяются полностью;
CRC и геометрия тайлов проверяются только у выбранных данных. Это не
проверка содержимого всего архива и не автоматический выбор видимых тайлов.

В исходном масштабе сохраняются вершины, авторские нормали, треугольники,
скалярные материалы, камера и свет. Имена объектов `t0000`, `t0831` и т. п.
содержат номера тайлов. Это обычные статические сетки: их можно открывать
и редактировать без архива и файла маршрута. Параметры процедурного
рельефа, UV, текстуры, риг и анимация из RZIMT1 не восстанавливаются.
Если выбранные данные не подходят нативной статической сетке, команда
откажет, а не подменит их приближением.

Архив и маршрут только читаются. Нужен отсутствующий файл назначения
`.scene.json` в существующей папке. Изменение проверяемого входа или
появление файла назначения до публикации не заменяет чужие данные.
`atlas` и `route` в отчёте содержат точные диапазоны, вызовы позиционного
чтения и переданные байты. Буфер тайла переиспользуется (до 49 152 байт);
таблица архива и буфер записи учитываются отдельно. Эти поля не измеряют
полную RAM, скорость, работу Windows или GPU.

## Показать статические постройки вместе с тайлами

Добавьте обычный нативный файл с постройками к уже заданному маршруту:

```sh
rozzmodeling render-indexed --atlas level.rzim --route route.json \
  --context structures.scene.json --out with-structures.png

rozzmodeling window --indexed-atlas level.rzim --indexed-route route.json \
  --indexed-context structures.scene.json --indexed-orbit
```

Это один общий CPU-кадр: сначала идут тайлы в порядке маршрута,
затем постройки в порядке файла. Используются обычная глубина и тени,
а не наложение двух картинок. Камеру и свет задаёт только маршрут.
Камера и свет файла построек проходят нативную проверку, но не
подменяют ракурс и освещение маршрута. Размер кадра 640×360; PNG, как
и раньше, содержит последний кадр, а отчёт описывает все точки.

Поддерживаются 1–16 объектов в нативном JSON до 256 КиБ: прямые **Box**
или сетки `mesh`, `mesh_packed`, `mesh_compact` со скалярным непрозрачным
материалом. Без UV, изображений, карт материала, вершинного цвета,
двустороннего режима, модификаторов, своего ландшафта или персонажей.
Имена вида `t0000` зарезервированы за тайлами. В постройках не больше
8 192 вершин и 16 384 треугольников, с одним или двумя тайлами в кадре
не больше 10 240 и 20 480 соответственно.

Файл построек должен быть отдельным локальным обычным файлом, не
символической ссылкой или псевдонимом архива/маршрута. Он читается и
строится один раз на сеанс. Сетки построек используются повторно;
соседние и ещё не запрошенные тайлы не подгружаются. При подмене файла
построек, архива или маршрута просмотр сохраняет последний полный
кадр, а конечная команда не публикует новый PNG. Эти проверки не
блокируют сами файлы от изменения другой программой.

Клавиши перехода, поворота и воспроизведения маршрута работают как
прежде. С постройками нельзя включить `--prefetch` в конечной команде
или `--indexed-capture-route` в окне: формат маршрута не содержит
постройки. Файлы проекта и атласа не переписываются. Команда
`extract-indexed` остаётся извлечением только тайлов; это не слияние
редактируемых проектов. Без новых флагов отчёт и поведение не меняются.
В конечном выводе поле `context` отдельно показывает размеры, чтение
файла построек и его геометрию; `frames` содержит геометрию общего кадра.

Проверка `cargo test --features desktop indexed_context` использует
реальный рабочий поток и CPU-рендер без живого окна. Отдельно
проверены восемь кадров маршрута на архиве из 1 024 тайлов: скалярные
материалы, порядок геометрии, RGB и сырая глубина `f32` сверены с
отдельными нативными кадрами. Это не проверка Windows, GPU или FPS.
