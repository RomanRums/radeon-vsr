# Radeon VSR — Карта Проекта и Дорожная Карта (v2, оптимизированная)

> **Принцип структуры:** 2 Rust-крейта (`core` + `app`), **1 нативный бинарник `radeon-vsr.exe`** (+ лениво подгружаемые `onnxruntime.dll`/`DirectML.dll`), **3 чёткие фазы без преждевременного R&D-раздувания**.

---

## 1. Дерево проекта

```text
radeon-vsr/
├── Cargo.toml                           # Workspace root (Rust 2024, rust-version = "1.85", resolver = "3", 2 крейта: core + app)
├── .cargo/config.toml                   # Оптимизации x86_64-pc-windows-msvc + строгие lints
├── docs/
│   ├── ARCHITECTURE.md                  # Архитектура v2, Zero-Touch, OLED ITM, WGC 4K & HDR решения, Guardrails
│   ├── MODELS_AND_AUTO_CLASSIFIER.md    # Универсальные модели (кино/аниме/3D), 512x512 L3-тайлинг, ArtCNN Luma WebGPU
│   ├── WINDOWS_SECURITY_AND_SIGNING.md  # Аудит Win11: подпись (Root+TrustedPublisher+TrustedPeople), Sparse MSIX, античиты, SDDL
│   ├── PROJECT_MAP.md                   # Этот файл: карта проекта и 3 фазы реализации
│   └── MASTER_PROMPT.md                 # Самодостаточный промпт для старта сборки после сброса лимитов
│
├── core/                                # Библиотечный крейт `radeon-vsr-core` (GPU-движок + чистая логика)
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── config.rs                    # Минималистичный config.toml (4 настройки + wgc_excluded_processes + hotkey + атомарное сохранение + .corrupt.bak)
│       ├── policy.rs                    # Auto-логика (>=1800p->1x, >13.5ms шаг вниз без осцилляции, GameYield 1.5s/4.5s + allowlist от Self-DoS)
│       ├── protocol.rs                  # Единые JSON-сообщения Native Messaging <-> браузер (вкл. max_luminance_nits и sdr_white_nits!)
│       ├── pdh_parser.rs                # Кроссплатформенный парсер PDH GPU Engine (VideoDecode + 3D/Compute с фильтрацией по процессам)
│       └── gpu/
│           ├── mod.rs                   # D3D11(WGC)->D3D12 Shared NT Handle interop, suspend_and_trim_vram() (Evict + D3D11 Trim), TDR recovery
│           ├── dml_backend.rs           # #[cfg(windows)] Ленивая загрузка ort/DirectML (libloading), DML1 shared ID3D12Device+Queue, 512x512 NCHW FP16 тайлинг, SHA-256 чек
│           └── hdr_itm.rs               # #[cfg(windows)] HLSL пайплайн: pre_deband_oled + HF-оценка 4K + OLED ITM (0.0 black floor, защита субтитров, scRGB HDR auto-bypass) + Blue-Noise Dither
│
├── app/                                 # Единый бинарник `radeon-vsr.exe` (~15–20 МБ RAM в простое)
│   ├── Cargo.toml
│   ├── app.manifest                     # asInvoker (Medium IL) + PerMonitorV2 DPI + Win10/11 OS GUID + UTF-8 + <msix> тег
│   ├── build.rs                         # Встраивание app.manifest, PE VersionInfo (winresource) + офлайн-компиляция HLSL SM 6.x через dxc.exe в .dxil
│   └── src/
│       ├── main.rs                      # Линия 1: argv-диспетчер (Native Messaging Bridge vs Main Daemon), файл-логирование (0 байт в stdout!), Single-instance mutex
│       ├── watchdog.rs                  # #[cfg(windows)] PdhAddEnglishCounterW (VideoDecode + 3D/Compute), CreateToolhelp32Snapshot (0 OpenProcess на играх!), QUNS, WM_DISPLAYCHANGE + factory.IsCurrent() + IDXGIOutput6 + DISPLAYCONFIG_SDR_WHITE_LEVEL, WINEVENT_OUTOFCONTEXT
│       ├── native_host.rs               # Chrome/Edge/Brave Native Messaging Bridge (stdio <-> Named Pipe с PIPE_UNLIMITED_INSTANCES + PIPE_REJECT_REMOTE_CLIENTS + User SID SDDL)
│       ├── overlay.rs                   # #[cfg(windows)] Smart-WGC (R16G16B16A16F на HDR) + асимметричный Auto-Crop + DirectComposition HDR10/scRGB + GW_HWNDPREV Z-order + 1.5s mouse passthrough + OSD Watermark
│       ├── tray_flyout.rs               # #[cfg(windows)] 3-цветный Win32 трей (Red/Amber/Gray), тёмное меню (Фаза 1) -> Direct2D/DirectWrite + DWMSBT_TRANSIENTWINDOW Acrylic флайаут (Фаза 3), настраиваемый хоткей Alt+Shift+V
│       └── orchestrator.rs              # Главный async-цикл состояния (связывает Watchdog, NativeHost, Overlay и Tray; покрыт интеграционными тестами с моками)
│
├── shaders/
│   ├── hlsl/                            # Шейдеры SM 6.x для DX12 / DirectComposition (компилируются dxc.exe в build.rs)
│   │   ├── pre_deband_oled.hlsl         # OLED-дебандинг + 8x8 деблокинг + HF-оценка оптического разрешения + упаковка NCHW FP16 тайлов 512x512
│   │   ├── restore_1x_cas.hlsl          # Сверхбыстрый 1x HLSL-тракт (<1.5 мс) для нативного 4K
│   │   ├── auto_crop_detect.hlsl        # Асимметричный детектор чёрных полос (мгновенное расширение, 5с задержка сужения)
│   │   ├── oled_itm_hdr.hlsl            # scRGB normalize / Gamma 2.2 -> 0.0 black floor -> авто-bypass нативного HDR -> BT.2446 Knee (с защитой субтитров) -> BT.2020 + Blue-Noise Dither
│   │   └── osd_watermark.hlsl           # OLED-safe бейдж RADEON VSR (+ pixel-shift 2px/3мин и Split-Screen Alt+Shift+V)
│   └── wgsl/                            # Шейдеры для WebGPU-расширения браузера (бандлятся через esbuild)
│       ├── pre_deband_ycbcr.wgsl        # RGB->BT.709 YCbCr + OLED-дебандинг + 8x8 деблокинг
│       ├── artcnn_luma_f16.wgsl         # Реальный ArtCNN_C4F16/C4F32_DN по Y-каналу (storage buffers + 16x16 var<workgroup> + Catmull-Rom CbCr)
│       └── oled_itm_p3_hdr.wgsl         # OLED ITM -> extended Display-P3 OETF в rgba16float (нормированный по sdr_white_nits!)
│
├── extension/                           # Микро-расширение Chrome/Edge/Brave (MV3, TypeScript, esbuild, Zero-Config)
│   ├── package.json                     # esbuild (--bundle --loader:.wgsl=text), скрипты build:dev (с "key") и build:cws (без "key")
│   ├── tsconfig.json
│   ├── manifest.json                    # nativeMessaging + storage + all_frames:true + web_accessible_resources (assets/*.bin)
│   ├── assets/                          # Бинарные FP16 веса ArtCNN (~24–96 КБ, генерируются export_webgpu_artcnn.py)
│   └── src/
│       ├── background.ts                # Ленивый connectNative() + реконнект с backoff + рассылка состояния + monitor HDR/sdr_white_nits
│       ├── content.ts                   # Отбор 1 видео >=360px/вкладка, VideoFrame(video).colorSpace HDR-детект (полный bypass на PQ/HLG!), DRM (encrypted/mediaKeys), PiP/fullscreen-video bypass, Shadow DOM Watermark
│       └── webgpu_pipeline.ts           # 1 общий GPUDevice, requestVideoFrameCallback + importExternalTexture + YCbCr ArtCNN + Display-P3 extended HDR canvas + ABR/resize
│
├── player-hooks/                        # Нативный сырой YUV-тракт для локальных плееров (максимальное качество!)
│   ├── mpv/                             # 1-клик установка ArtCNN GLSL + libplacebo OLED ITM в mpv.conf (и добавление mpv.exe в wgc_excluded_processes)
│   └── mpc/                             # Гайд/пресет включения штатного MPC Video Renderer HDR10/SR + исключение из WGC
│
├── models/
│   ├── export_webgpu_artcnn.py          # Фаза 1: извлечение официальных MIT-весов Artoriuz/ArtCNN -> extension/assets/*.bin + SHA-256
│   ├── pack_models.py                   # Фаза 2: OpenModelDB (spandrel eval() + onnxsim) -> статический [1, C, 512, 512] ONNX Opset 17 NCHW FP16 + SHA-256
│   └── manifest.json                    # Проверенный реестр моделей + SHA-256
│
├── scripts/
│   ├── setup-local-signing.ps1          # Разовое создание 4096-bit сертификата + импорт в Root, TrustedPublisher И TrustedPeople
│   └── sign.ps1                         # Автоподпись signtool.exe (SHA-256 + RFC 3161 timestamp)
│
└── installer/
    ├── sparse-msix/
    │   └── AppxManifest.xml             # Фаза 3: runFullTrust + mediumIL + graphicsCaptureWithoutBorder + graphicsCaptureProgrammatic + StartupTask
    └── radeon-vsr.iss                   # Единый подписанный установщик: exe + ORT/DML DLLs + Sparse MSIX (runasoriginaluser) + 3 ключа HKCU Native Messaging + модели
```

---

## 2. Поэтапная дорожная карта (3 чёткие фазы с гейтами приёмки на RX 9070)

### Фаза 1: Ядро, Watchdog, Native Messaging и Браузерный WebGPU MVP (с реальными весами ArtCNN!)
* **Что собирается:**
  1. `core` (`config`, `policy`, `protocol`, `pdh_parser` — 100% unit-тесты, включая анти-Self-DoS для Game Yield и парсинг английских PDH-имён).
  2. `app` (`radeon-vsr.exe`: `app.manifest` `asInvoker` + `PerMonitorV2`, `build.rs` с `winresource`, `argv`-диспетчер Native Messaging Bridge, `watchdog.rs` на `PdhAddEnglishCounterW` + `CreateToolhelp32Snapshot` + `WM_DISPLAYCHANGE`/`IDXGIOutput6`/`SDR_WHITE_LEVEL`, `native_host.rs` с User-SID SDDL и `PIPE_UNLIMITED_INSTANCES`, 3-цветный трей с тёмным Win32-меню и настраиваемым `Alt+Shift+V`).
  3. `models/export_webgpu_artcnn.py` + `shaders/wgsl/` + `extension/` (сборка через `esbuild`, реальный YCbCr `ArtCNN_C4F16/32_DN`, Display-P3 Extended HDR, полный bypass на нативном YouTube HDR через `VideoFrame.colorSpace.transfer`, OLED-safe Shadow DOM вотермарка).
* **Критерий приёмки на ПК:**
  * `radeon-vsr.exe` в простое: серая иконка, `< 20 МБ RAM`, `0% GPU`, **0 открытых TCP/UDP портов**.
  * YouTube 720p/1080p (фильм, 2D-аниме, 3D-анимация) в Chrome/Edge → без кликов включается реальный ArtCNN + OLED HDR, трей **красный**, бейдж `RADEON VSR • HDR` выезжает на 3.5 сек, `Alt+Shift+V` показывает Split-Screen.
  * Нативный HDR на YouTube → полный чистый bypass без обрезки яркости; X/Reddit лента → 0 утечек VRAM; 3D-игра → **янтарный** трей за ≤2с без Self-DoS циклов, возврат через 4.5с.

### Фаза 2: Нативный AI-движок (Тайловый DirectML FP16) + Smart-WGC (Telegram / VLC) + `mpv` хук
* **Что собирается:**
  1. `models/pack_models.py` + микро-бенчмарк реального frametime на RX 9070 для `2x-NomosUni_span_multijpg` и `2x-OpenProteus_Compact` в статическом тайлинге `[1, 3, 512, 512]` NCHW FP16.
  2. `core/src/gpu/` (`dml_backend.rs` через ленивый `libloading` + `DML1` shared `ID3D12Device` + `OrtDmlApi` zero-copy, `hdr_itm.rs`, D3D11↔D3D12 shared NT-handle interop, `Evict()` + D3D11 `Trim()`) + `shaders/hlsl/` (офлайн-компиляция `dxc.exe` в `build.rs`).
  3. `app/src/overlay.rs` — Smart-WGC (`R16G16B16A16_FLOAT` на HDR), HF-оценка 4K (1x vs downscale→2x), асимметричный Auto-Crop, защита белых субтитров, 1.5с passthrough при движении мыши, правильный `GW_HWNDPREV` Z-order, OSD-вотермарка.
  4. `player-hooks/mpv/` (1-клик авто-установка нативного YUV-тракта для `mpv` + запись в `wgc_excluded_processes`) и `player-hooks/mpc/` (гайд по MPCVR).
* **Критерий приёмки на ПК:**
  * **Telegram Desktop** (медиапросмотрщик) и **VLC**: авто-подхват без ручных хоткеев, `< 13.5 мс` в 4K 60fps, нативное 4K не замыливается, нативный HDR автоматически байпасит ITM, белые субтитры не слепят, Alt+Tab работает естественно.
  * `mpv` проигрывает локальный файл через нативный YUV-тракт без наложения WGC.
  * При запуске игры `suspend_and_trim_vram()` мгновенно освобождает VRAM (проверяется в Task Manager / Adrenalin).

### Фаза 3: Adrenalin Direct2D Флайаут, Локальная Подпись, Sparse MSIX и Единый Установщик
* **Что собирается:**
  1. Апгрейд `tray_flyout.rs` до компактного Adrenalin-флайаута (4 контрола + живой статус) на **Direct2D + DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic** (ресурсы создаются только пока открыт, 0% GPU в простое).
  2. `scripts/setup-local-signing.ps1` (Root + TrustedPublisher + **TrustedPeople**) и `scripts/sign.ps1` (SHA-256 + RFC 3161).
  3. `installer/sparse-msix/AppxManifest.xml` + `<msix>` в `app/app.manifest` (`graphicsCaptureWithoutBorder` + `runFullTrust` + `StartupTask`) + `installer/radeon-vsr.iss` (`runasoriginaluser`, 3 ключа Native Messaging).
  4. Полный прогон чеклиста безопасности из `docs/WINDOWS_SECURITY_AND_SIGNING.md` (валидная подпись, 0 портов, 0 игровых хэндлов, без жёлтой рамки на Win11 24H2+, `Win+Alt+B` HDR↔SDR, DRM, TDR recovery).
