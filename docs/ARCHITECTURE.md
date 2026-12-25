# Radeon VSR — Архитектура и Техническая Спецификация (v2, после инженерного аудита)

> **Назначение:** профессиональный нативный аналог **NVIDIA RTX Video (VSR + Video HDR)** для видеокарт **AMD Radeon RX 9070 / RDNA 4 (`gfx1201`, 16 ГБ VRAM, 64 МБ L3 Infinity Cache, FP16 WMMA)** под **Windows 11 + OLED-монитор**, спроектированный как встроенная функция драйвера по принципу **«поставил один раз и забыл»**.

---

## 1. Как работает оригинальный NVIDIA RTX VSR (и реальные ограничения сторонней утилиты под AMD)

1. **Точка входа в браузерах (Chrome / Edge / Brave):**
   Chromium декодирует видео через `D3D11VideoDecoder` и передаёт NV12/P010-текстуру в `SwapChainPresenter` (`ui/gl/swap_chain_presenter.cc`) → `D3D11VideoProcessorProxy::VideoProcessorBlt()`. Подписанный WHQL-драйвер NVIDIA (`UMD`) перехватывает этот вызов внутри GPU-процесса, прогоняет кадр через **одну универсальную мультидоменную CNN-сеть** (кино + аниме + 3D + стримы, без ручных режимов) и при включённом RTX Video HDR переводит SDR в HDR10.
2. **Почему на сторонней утилите для AMD нельзя «просто хукнуть драйвер»:**
   * **Code Integrity Guard (CIG) в Chromium:** ядро Windows блокирует загрузку неподписанных DLL в GPU-процесс Chrome/Edge/Brave.
   * **Telegram Desktop:** написан на Qt + FFmpeg + OpenGL/ANGLE и **не использует** `ID3D11VideoContext::VideoProcessorBlt` (поэтому даже оригинальный RTX VSR на NVIDIA в Telegram Desktop обычно не работает).
   * **DRM (Widevine L1 / PlayReady / HDCP — Netflix и др.):** аппаратный путь PMP запрещает сторонний доступ к кадру. Для YouTube, Twitch, обычных веб-плееров, Telegram и локальных файлов ограничений нет.

---

## 2. Принципы дизайна «как встроенная фича AMD» (Anti-Bloat)

1. **Один нативный бинарник — `radeon-vsr.exe`:** 2 Rust-крейта (`core` + `app`), **~15–20 МБ RAM** и **0% GPU** в простое (`onnxruntime.dll` и `DirectML.dll` загружаются строго лениво через `libloading` только при активном видео в Layer B и выгружаются при простое/игре).
2. **Никакого собственного видеоплеера:** утилита работает прямо в твоих Chrome/Edge/Brave, `mpv`/`MPC-HC`/`VLC`/`PotPlayer` и Telegram Desktop.
3. **Zero-Config интеграция:** никаких WebSocket-портов и копирования токенов. Связь с браузером идёт через **Chrome Native Messaging** (авто-регистрация в `HKCU` для Chrome, Edge и Brave). **0 открытых TCP/UDP портов.**
4. **Zero-Touch автопилот без ручных режимов:** универсальные мультидоменные модели (фильмы + 2D-аниме + 3D-анимация — без переключателя Live/Anime!), автодетект активного видео, авто-бюджет 13.5 мс, автопауза в играх и авто-байпас нативного HDR/DRM.
5. **Никаких DLL-инъекций:** 100% безопасно для CIG, античитов (Vanguard, EAC, BattlEye, FACEIT) и обновлений приложений.
6. **Минимум UI — 4 контрола:** Master Toggle (`On/Off`), Quality (`Auto / 1 / 2 / 3 / 4`), Video HDR (`On/Off`), Watermark (`Auto Toast / Subtle / Off`).

---

## 3. Общая архитектура системы

```mermaid
flowchart TB
    subgraph APP["radeon-vsr.exe (Единый нативный процесс, ~15 МБ RAM в простое)"]
        WD["Auto Video Watchdog<br/>PDH English VideoDecode + 3D/Compute Game Yield<br/>+ QUNS + WinEventHook (OUTOFCONTEXT) + DXGI HDR & SDR White"]
        CTRL["State Controller & Config<br/>Auto Policy / Hysteresis / Tray + Direct2D Acrylic Flyout"]
        NMH["Native Messaging Bridge & Multi-Client Named Pipe<br/>(PIPE_REJECT_REMOTE_CLIENTS + User SID SDDL)"]
        ENG["RDNA 4 GPU Engine (core)<br/>D3D11->D3D12 Shared NT Handle -> 512x512 Tiled DirectML FP16<br/>-> OLED ITM HDR (0.0 black floor, subtitle-safe)"]
        OVL["Smart-WGC (R16G16B16A16F) + DirectComposition HDR Overlay<br/>(GW_HWNDPREV Z-order, Asymmetric Auto-Crop, OSD Watermark)"]
    end

    subgraph BROWSER["Браузер (Chrome / Edge / Brave)"]
        EXT["Zero-Config MV3 Extension (esbuild)<br/>1 shared GPUDevice, max 1 active video >= 360px<br/>requestVideoFrameCallback -> importExternalTexture<br/>-> YCbCr ArtCNN f16 (storage buffers) + Display-P3 Extended HDR<br/>-> Shadow DOM OLED Watermark"]
    end

    subgraph LOCAL["Локальные плееры и Telegram"]
        MPV["Локальные файлы (Приоритет качества)<br/>mpv gpu-next + ArtCNN GLSL + libplacebo OLED ITM<br/>(и MPC-HC через штатный MPCVR) -> wgc_excluded_processes"]
        TG["Telegram Desktop / VLC / нехукаемые плееры<br/>(Авто-подхват VCN VideoDecode + Telegram MediaViewer -> Smart-WGC)"]
    end

    WD --> CTRL
    CTRL <--> NMH
    NMH <--> EXT
    CTRL --> OVL
    OVL <--> ENG
    TG --> OVL
    MPV -. "Исключён из WGC (сырой YUV)" .-> CTRL
```

---

## 4. Два бесшовных транспортных слоя + Нативные хуки локальных плееров

### Слой A: Браузер (Chrome / Edge / Brave) — сырой кадр в окне и фуллскрине
* **Жёсткие правила отбора `<video>` (защита от OOM на лентах X/Reddit/превью):**
  * **Один общий `GPUDevice`** на документ.
  * Максимум **1 активное видео на вкладку** — крупнейший видимый играющий `<video>` (`IntersectionObserver`, размер `>= 360×360`, `!document.hidden`, не в режиме `document.pictureInPictureElement`, и не `document.fullscreenElement === video`, где top-layer скрывает sibling-канвас).
  * `"all_frames": true` в `manifest.json` для плееров внутри `<iframe>`.
* **Детект нативного HDR и DRM (ОБЯЗАТЕЛЬНО):**
  * На `loadeddata` / смене размера (ABR) выполняется однократная проба:
    ```ts
    const vf = new VideoFrame(video);
    const t = vf.colorSpace?.transfer;
    vf.close();
    const isNativeHdr = (t === "pq" || t === "smpte2084" || t === "hlg" || t === "arib-std-b67");
    ```
  * **Критический инвариант Chromium/WebGPU:** `importExternalTexture` работает только в SDR (`srgb`/`display-p3`) и обрезает нативный HDR в SDR! Поэтому при `isNativeHdr === true` расширение **полностью байпасит WebGPU-канвас**, отдавая Chrome чистый нативный 10-bit P010 HDR10 MPO без потерь.
  * Слушатель события `encrypted` + `video.mediaKeys` + `try/catch` на каждом `importExternalTexture` (cross-origin/DRM) мгновенно снимают `<canvas>` без чёрного экрана.
* **Пайплайн обработки (Zero-Copy на RX 9070 через Dawn/D3D12):**
  1. `video.requestVideoFrameCallback()` — строго по FPS видео (24/30/60fps, не тратит GPU на 144/240Hz).
  2. `importExternalTexture` → `pre_deband_oled.wgsl` (RGB → BT.709 `YCbCr`, мягкий OLED-дебандинг и 8×8 деблокинг).
  3. `artcnn_luma_f16.wgsl` (`enable f16;`, реальные MIT-веса `ArtCNN_C4F16_DN` / `ArtCNN_C4F32_DN` из `extension/assets/*.bin` в **storage buffers**, 16×16 `var<workgroup>` тайлинг — обходит лимит `maxStorageTexturesPerShaderStage`, обрабатывает только канал яркости `Y`, `CbCr` апскейлится Catmull-Rom без сдвига цветов!).
  4. `oled_itm_hdr.wgsl`: получает реальные `max_luminance_nits` и `sdr_white_nits` монитора через Native Messaging, выполняет Gamma 2.2 → `0.0` black floor → перцептивное расширение хайлайтов в **Display-P3**, нормирует на `sdr_white_nits` и применяет **extended Display-P3 OETF** (`sign(x) * srgb_oetf(abs(x))`) в канвас `format: "rgba16float", colorSpace: "display-p3", toneMapping: { mode: "extended" }`.
  5. Канвас с `pointer-events: none` в stacking context видео → субтитры и UI YouTube/Twitch идеально чёткие; OLED-safe Shadow DOM вотермарка **`RADEON VSR`**.

### Слой B: Локальные плееры и Telegram Desktop
Чтобы не было иллюзий о качестве на 4K OLED, локальные источники чётко разделены на **два уровня**:

1. **Приоритетный путь для локальных файлов (сырой YUV-кадр до ресайза, эталонный HDR10):**
   * **`mpv` (`vo=gpu-next` / `libplacebo`):** 1-клик авто-установщик прописывает официальные `ArtCNN` / универсальные GLSL-шейдеры + OLED ITM и добавляет `mpv.exe` в `wgc_excluded_processes` в `config.toml`, чтобы оверлей не дублировал работу.
   * **`MPC-HC` / `MPC-BE`:** штатный **MPC Video Renderer (MPCVR)** с нативным HDR10 passthrough и встроенным Super Resolution — также в `wgc_excluded_processes` при включённой опции.
2. **Автоматический Smart-WGC + DirectComposition HDR Overlay (для Telegram Desktop, VLC и любых нехукаемых плееров):**
   * **Детект запуска:** `PdhAddEnglishCounterW` (работает на русской Windows 11!) на `\GPU Engine(*engtype_VideoDecode*)\Utilization Percentage` + детектор второго безрамочного окна медиапросмотрщика `Telegram.exe` (на случай CPU-декодирования FFmpeg). Гистерезис удержания (sticky attach): не отключается во время пауз VCN-бёрстов, пока окно видимо и кадры меняются; дедупликация одинаковых WGC-кадров (чтобы 144/240Hz UI-перерисовки не грузили DirectML).
   * **Zero-Copy D3D11 → D3D12 мост:** WGC (`CreateForWindow`) захватывает на `ID3D11Device` → GPU-копия в `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` текстуру → открытие на `ID3D12Device` через `OpenSharedHandle`, синхронизация через shared `ID3D11Fence`/`ID3D12Fence`.
   * **Цвет и автодетект нативного HDR в WGC:** на HDR-мониторе пул WGC **всегда** создаётся в `DXGI_FORMAT_R16G16B16A16_FLOAT` (линейный scRGB). Значения делятся на `sdr_white_nits / 80.0` (из `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`) для получения нормализованного линейного SDR `[0..1]`. Если `> 1%` пикселей стабильно выше `1.10` → видео уже в нативном HDR, блок ITM автоматически уходит в **Bypass**!
   * **Решение проблемы пост-масштабированного 4K-кадра из WGC:**
     * Никогда не подавать `3840×2160` в `2x`-модель (иначе будет 8K и 10 FPS)!
     * В `pre_deband_oled.hlsl` оценивается высокочастотная энергия выше Найквиста 1080p: если 4K-окно мягкое (растянутые 480p–1080p из Telegram/VLC) → чистый даунскейл в `1080p` → `2x` DirectML (`512×512` тайлы) → `4K`; если реальная резкость 4K → чистый `1x` HLSL (deband + deblock + CAS, `< 1.5 мс`) + OLED ITM HDR без потери деталей 4K.
   * **Защита субтитров и UI плеера:** в `oled_itm_hdr.hlsl` хайлайт-буст плавно ограничивается на высококонтрастных чисто-белых/монохромных глифах (субтитры не выжигают глаза на 1000 нит), а при движении курсора над целевым окном оверлей на 1.5 сек переходит в чистый passthrough, чтобы элементы управления оставались чёткими.
   * **Асимметричный `auto_crop_detect.hlsl`:** расширяет область кадра мгновенно (0 мс на тёмных сценах OLED!), сужает только после 5 секунд стабильных однотонных полос стандартного соотношения сторон (`16:9 / 21:9 / 4:3`).
   * **Правильный Win32 Z-Order (БЕЗ `HWND_TOPMOST`):** вычисляется `prev = GetWindow(target_hwnd, GW_HWNDPREV)`; если `prev == NULL` (или `prev` имеет `WS_EX_TOPMOST`, а target нет) → `HWND_TOP`, иначе `SetWindowPos(overlay, prev, ..., SWP_NOACTIVATE | SWP_NOOWNERZORDER)` — ставит оверлей **строго НАД** окном-целью! Синхронизируется через `WINEVENT_OUTOFCONTEXT` (`EVENT_SYSTEM_FOREGROUND`, `EVENT_OBJECT_LOCATIONCHANGE`, `EVENT_OBJECT_REORDER`, `EVENT_SYSTEM_MINIMIZESTART/END`).

---

## 5. OLED-Safe SDR → HDR10 / scRGB (Inverse Tone Mapping)

1. **Per-Monitor HDR и реальная яркость SDR:**
   * При старте и по `WM_DISPLAYCHANGE` проверяется `IDXGIFactory6::IsCurrent()` (пересоздаётся после `Win+Alt+B`!), для `HMONITOR` окна читается `IDXGIOutput6::GetDesc1` (`ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`, `MaxLuminance`) + `DisplayConfigGetDeviceInfo(DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL)` (`sdr_white_nits = raw * 80.0 / 1000.0`).
   * На SDR-мониторе работает только VSR; ITM отключён.
2. **Математика OLED ITM:**
   * Вход SDR декодируется чистой степенной кривой **Gamma 2.2** (в WGC `R16G16B16A16_FLOAT` — уже линейный, просто делится на `sdr_white_nits / 80.0`, **без** повторного возведения в степень 2.2!).
   * **Жёсткий чёрный пол `0.0`:** шум сжатия ниже порога мягко прижимается к `0.0 nits` — пиксели OLED полностью гасятся.
   * **Перцептивное расширение хайлайтов (BT.2446 Method C / Knee Shoulder):** опорный белый привязан к `sdr_white_nits` пользователя (нет скачка яркости при включении VSR или в Split-Screen!), защита тонов кожи в OKLab/ICtCp, защита белых субтитров, плавное раскрытие бликов до `MaxLuminance`.
   * **Цветовое пространство вывода:** в DirectComposition Layer B — `BT.2020 + PQ` (`R10G10B10A2_UNORM` / `R16G16B16A16_FLOAT` scRGB) + **Blue-Noise Dithering**; в браузере Layer A — **extended Display-P3 OETF** в `rgba16float`.

---

## 6. Защитные механизмы (Guardrails)

| Механизм | Реализация | Поведение |
| :--- | :--- | :--- |
| **Game Yield (без Self-DoS!)** | `PdhAddEnglishCounterW` на `engtype_3D` И `engtype_Compute` (`> 25%` непрерывно `> 1.5с`) **ИЛИ** `SHQueryUserNotificationState == QUNS_RUNNING_D3D_FULL_SCREEN`. Из подсчёта **исключены** `dwm.exe`, `radeon-vsr.exe`, медиаплееры (`mpv`, `vlc`, `mpc-hc64`, `mpc-be64`, `PotPlayerMini64`, `Telegram`) и браузеры (`chrome`, `msedge`, `brave`) *при активной WebGPU-сессии* (через кэш `CreateToolhelp32Snapshot`, 0 `OpenProcess` на играх!). | Мгновенно шлёт `Suspend(GameActive)` (0% GPU), дропает ORT-сессию, вызывает `ID3D12Device::Evict()` на D3D12-хипах + `IDXGIDevice3::Trim()` на **D3D11 WGC-девайсе** (отдаёт игре все 16 ГБ VRAM). Выход после **4.5 сек** непрерывного простоя. |
| **OLED-Safe Вотермарка** | Shadow DOM (браузер) / DirectComposition слой (оверлей). Загорается **только** при реальной обработке кадров! | `Auto Toast` (дефолт — 3.5 сек при старте/смене режима: `RADEON VSR` / `RADEON VSR • HDR`), `Subtle` (25% alpha, кап ≤ 80–100 нит, pixel-shift 2px/3мин), `Off`. Хоткей `Alt+Shift+V` (настраиваемый в `config.toml` с graceful fallback при конфликте) — Split-Screen «До/После» + телеметрия. |
| **3-цветный трей + UI** | `Shell_NotifyIconW` (процедурные RGBA-иконки: **Красный** `#ED1C24`, **Янтарный** `#F59E0B`, **Серый** `#6B7280`). Фаза 1: тёмное Win32-меню (`TrackPopupMenuEx`). Фаза 3: `WS_POPUP` + **Direct2D/DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic**, ресурсы освобождаются при закрытии флайаута. | < 15–20 МБ RAM и 0% GPU в простое. |
| **Авто-бюджет 13.5 мс** | Непрерывный EMA-замер GPU frametime | 3 окна подряд `> 13.5 мс` → шаг вниз (`Q4 → Q3 → Q2 → Q1`) с фиксацией потолка до смены разрешения потока (нет осцилляции). |
| **DPI & Надёжность** | `PerMonitorV2`, Single-Instance mutex, атомарный `config.toml` с `.corrupt.bak`, восстановление после `DXGI_ERROR_DEVICE_REMOVED` (TDR) | При любом сбое — мгновенный чистый возврат исходного видео. |
