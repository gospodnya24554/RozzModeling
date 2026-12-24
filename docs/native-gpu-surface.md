# Native GPU viewport and present measurements

## Основной редактор

В сборке с `desktop` и `gpu` обычная команда `window` автоматически пытается открыть Surface для допустимого предпросмотра в том же редактируемом окне, без отдельной команды или выбора качества. При недоступном адаптере, неподдерживаемой сцене или невосстановимом сбое редактор использует CPU-кадр. Если отсутствует сам оконный дисплей, буквально показать окно нельзя: для CPU-файла остаются `render` и `trace` без дисплея. Авторитетные операция выбора/глубины и снимок CPU не превращаются в GPU readback.

Для быстрой проверки предпросмотра откройте rozzmodeling window --preset studio в сборке с gpu. Остров с водой по умолчанию остаётся на CPU в этом ограниченном профиле.

Нативные проверки Linux выполнялись под Xvfb с программным Vulkan. Это не физический GPU, не счётчик фактически показанных кадров и не проверка Windows.

## Отдельное read-only окно и измерения

With the `desktop` and `gpu` features, open a saved scene in the read-only native
GPU viewport on Windows or Linux X11/XWayland:

```sh
rozzmodeling window-gpu --scene room.json --width 1280 --height 720
rozzmodeling window-gpu --scene room.json --width 1280 --height 720 --warmup 60 --frames 300
```

The left and right keys orbit the saved camera, Home restores it, and Escape
closes the window. The bounded measurement fixes the camera and window size.
This is not the editable CPU window or an animation/terrain streaming path.
The existing GPU scene validation still applies; no material is silently
simplified. The accepted viewport has at most 2,073,600 pixels. An unavailable
display or incompatible surface returns an error, not an offscreen report.
There is no headless fallback in this command.

The same GPU forward pass and fixed PCF shadow used in the ordinary GPU
preview produce an sRGB texture. A GPU-only pass reads matching texels and
writes an acquired sRGB RGBA8/BGRA8 FIFO swapchain image in the **same command
buffer**. Native presentation queues that image; minifb only pumps events.
There is no CPU readback or CPU frame buffer for the GPU presentation.

`present_queue_fps` counts intervals between successful calls returning from
queueing native presents, after warmup. `frame_gap_ms` gives the median, p95,
p99 and worst interval. Acquisition and submit/present call times are reported
separately. An interrupted or resized measurement fails rather than mixing
unlike samples. This is native queue timing, **not an independent count of
displayed/scanout frames or input latency**. Report the OS, adapter/window
backend, driver, resolution, monitor refresh, display/compositor conditions
and whether the adapter is software. The command cannot read a portable
monitor counter; `monitor_refresh_hz` is null until measured separately.
A matched hardware comparison needs the same fixtures, resolution, camera and
display conditions plus OS/compositor presentation telemetry.

Process RSS reports samples at startup, after upload, after warmup and at the
end where the OS counter is available. The retained GPU buffers/textures are
reported separately as logical renderer bytes. Swapchain/compositor storage,
driver allocation and dedicated/shared VRAM residency are **not** included.
Empty-scene and representative-scene measurements should stay separate.

`tools/verify_native_gpu_surface.py ... --no-display` checks the real typed
unavailable path on headless Linux. With a suitable already available display,
run it with `--display` to exercise two real FIFOs. A virtual display with a
software adapter can establish native surface wiring only. The optional
GPU-only pixel test uses offscreen readback strictly as an independent test and
does not measure native presentation, monitor FPS, weak hardware or Windows.
