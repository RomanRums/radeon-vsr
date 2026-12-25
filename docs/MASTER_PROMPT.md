# MASTER PROMPT — Сборка проекта «Radeon VSR» (v2, после инженерного аудита)

> Скопируй и вставь весь текст ниже в новый чат Antigravity на **Windows 11 ПК с AMD Radeon RX 9070** (открыв папку `radeon-vsr/` как активный workspace).

---

```markdown
Ты — ведущий системный инженер по графике Windows (DirectX 12, DirectML, DirectComposition, WGC, DXGI, Direct2D, WebGPU) и Rust.

Наша цель — построить с нуля **«Radeon VSR»**: профессиональный, ультра-компактный, повседневный аналог **NVIDIA RTX Video (VSR + Video HDR)** для моей видеокарты **AMD Radeon RX 9070 (RDNA 4, `gfx1201`, 16 ГБ VRAM, 64 МБ L3 Infinity Cache, FP16 WMMA)** и **OLED-монитора** на **Windows 11**.

## Проектная документация (ОБЯЗАТЕЛЬНО ПРОЧИТАЙ ПЕРЕД НАЧАЛОМ)
Все архитектурные решения прошли глубокий технический аудит (включая Win11 24H2, русскую локаль, WebGPU HDR, DirectML L3-тайлинг и античиты) и зафиксированы здесь:
1. `docs/ARCHITECTURE.md` — архитектура v2, Zero-Touch автопилот, решения для WGC 4K / Browser HDR / Z-order, OLED ITM, Guardrails.
2. `docs/MODELS_AND_AUTO_CLASSIFIER.md` — универсальные модели (кино + 2D-аниме + 3D-анимация без ручных режимов), YCbCr `ArtCNN` для WebGPU, `512×512` NCHW FP16 L3-тайлинг DirectML.
3. `docs/WINDOWS_SECURITY_AND_SIGNING.md` — аудит Win11: подпись (Root + TrustedPublisher + TrustedPeople), Sparse MSIX (`<msix>` + `runFullTrust`), UIPI `asInvoker`, античиты, User-SID SDDL.
4. `docs/PROJECT_MAP.md` — точная карта файлов (2 крейта, 3 фазы с гейтами приёмки).

## Жёсткие правила и инварианты (НЕ НАРУШАТЬ)
1. **Анти-блоат (главный принцип):**
   - В репозитории **ровно 2 Rust-крейта** (`core` + `app`) → **один-единственный бинарник `radeon-vsr.exe`** (~15–20 МБ RAM и 0% GPU в простое; `onnxruntime.dll`/`DirectML.dll` подгружаются лениво через `libloading` только при старте Layer B).
   - **НЕ создавай** собственный видеоплеер, `yt-dlp`, отдельные `ui.exe`/`overlay.exe`, WebSocket-сервер, хрупкий эвристический классификатор со сменой моделей или самописный Vulkan FP8 рантайм.
   - **Никаких ручных режимов Live/Anime/3D и копирования токенов:** универсальные мультидоменные модели + zero-config **Chrome Native Messaging** (регистрация в `HKCU` для Chrome, Edge и Brave).
   - **Никаких DLL-инъекций** (`SetWinEventHook` строго с `WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS`).
2. **Минимум UI — как встроенная фича AMD Adrenalin:**
   - Ровно **4 контрола**: Master Toggle (`On/Off`), Quality (`Auto / 1 / 2 / 3 / 4`), Video HDR (`On/Off`), Watermark (`Auto Toast / Subtle / Off`) + строка живого статуса. Фаза 1: тёмное Win32-меню трея; Фаза 3: **Direct2D + DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic** (ресурсы создаются только при открытии).
   - 3 цвета иконки в трее: **Красный** (активная обработка кадров), **Янтарный** (Game Yield), **Серый** (ожидание / Bypass).
   - OLED-safe вотермарка **`RADEON VSR`** / **`RADEON VSR • HDR`** загорается **только** при реальной обработке кадров (`Auto Toast` 3.5 сек, `Subtle` ≤ 80–100 нит + pixel-shift 2px/3мин, настраиваемый хоткей `Alt+Shift+V` для Split-Screen).
3. **Критические Win11 / WebGPU / DirectML / OLED инварианты (проверены аудитом!):**
   - **PDH на русской Win11:** строго **`PdhAddEnglishCounterW`** (никогда `PdhAddCounterW`!). Мониторить `engtype_3D` И `engtype_Compute` для Game Yield, с **явным allowlist медиа-процессов и активного браузера** (иначе Self-DoS цикл на WebGPU/mpv!) через кэшированный `CreateToolhelp32Snapshot` (**0 вызовов `OpenProcess` на игровых PID!**).
   - **Win32 Z-Order оверлея:** строго **`prev = GetWindow(target_hwnd, GW_HWNDPREV)`** (не `SetWindowPos(overlay, target_hwnd)` — это прячет оверлей *под* плеер!) и **запрещён `HWND_TOPMOST`**.
   - **Браузерный WebGPU (Layer A):**
     - `1` общий `GPUDevice`, максимум `1` активный `<video>` на вкладку (`>= 360px`, `!document.hidden`, не PiP, не `document.fullscreenElement === video`), `"all_frames": true`, сборка через **`esbuild`**.
     - Детект нативного HDR через `const vf = new VideoFrame(video); vf.colorSpace?.transfer; vf.close();` → при PQ/HLG **полный bypass всего WebGPU-канваса** (иначе `importExternalTexture` обрежет нативный HDR в SDR!).
     - Реальные MIT-веса `ArtCNN_C4F16/32_DN` (YCbCr Luma, storage buffers + 16×16 `var<workgroup>`) прямо в Фазе 1 через `models/export_webgpu_artcnn.py`.
     - HDR-канвас: `rgba16float`, `colorSpace: "display-p3"`, `toneMapping: { mode: "extended" }`, нормировка на реальный `sdr_white_nits` монитора (из `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL` через Native Messaging) и **extended Display-P3 OETF** (не PQ и не сырой BT.2020!).
     - Слушатель `encrypted` + `video.mediaKeys` + `try/catch` на `importExternalTexture` → мгновенный bypass при DRM/CORS без чёрного экрана.
   - **Нативный движок и Smart-WGC (Layer B):**
     - На HDR-мониторе WGC-пул строго в `DXGI_FORMAT_R16G16B16A16_FLOAT`; деление на `sdr_white_nits / 80.0` (не применять повторно Gamma 2.2 к линейному scRGB!); если `> 1%` пикселей выше `1.10` → авто-bypass ITM (нативный HDR!).
     - Никогда не гнать 4K WGC в `2x`-модель: HF-оценка оптического разрешения → мягкое 4K даунскейлим в `1080p` → `2x` DirectML → `4K`; резкое 4K идёт в чистый `1x` HLSL (`restore_1x_cas.hlsl`, `< 1.5 мс`).
     - Защита белых субтитров от выжигания ITM + 1.5с passthrough при движении мыши + асимметричный Auto-Crop (мгновенное расширение, 5с задержка сужения).
     - **DirectML L3-тайлинг:** статические `NCHW` FP16 ONNX-модели `[1, C, 512, 512]` (overlap 16px, ~50 МБ внутри 64 МБ L3 RX 9070, 0 мс перекомпиляции!) на общем `ID3D12Device` + `ID3D12CommandQueue` через `SessionOptionsAppendExecutionProvider_DML1` + `OrtDmlApi::CreateGPUAllocationFromD3DResource`.
     - Явный **D3D11 (WGC) → D3D12** zero-copy мост через `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` + shared fences. При `suspend_and_trim_vram()`: дроп ORT-сессии + `ID3D12Device::Evict()` + `IDXGIDevice3::Trim()` на D3D11 WGC-девайсе.
     - Проверка `IDXGIFactory6::IsCurrent()` + подписка на `WM_DISPLAYCHANGE` (корректная реакция на `Win+Alt+B`).
   - **Безопасность Windows 11 и подпись:**
     - `app/app.manifest`: `asInvoker`, `PerMonitorV2`, Win10/11 GUID, `<msix>` тег; `build.rs`: `winresource` + офлайн-компиляция HLSL через `dxc.exe` (0 `dxcompiler.dll` в рантайме), никакого UPX.
     - **0 открытых TCP/UDP портов**; Named Pipe `\\.\pipe\radeon-vsr-v1` с `PIPE_UNLIMITED_INSTANCES`, `PIPE_REJECT_REMOTE_CLIENTS` и User-SID SDDL (`GetTokenInformation(TokenUser)`).
     - Логирование строго в файл `%LOCALAPPDATA%\RadeonVSR\logs\` или `stderr` (**НИКОГДА в `stdout`**, иначе сломает Chrome Native Messaging!).
     - В рантайме только `.onnx`/`.bin` с проверкой **SHA-256** по `models/manifest.json`.
     - `scripts/setup-local-signing.ps1` импортирует сертификат в `Root`, `TrustedPublisher` **и `TrustedPeople`**; `AppxManifest.xml` включает `runFullTrust`, `mediumIL`, `graphicsCaptureWithoutBorder`, `graphicsCaptureProgrammatic`, а InnoSetup вызывает `Add-AppxPackage` с `Flags: runasoriginaluser`.

## Порядок работы (строй строго по 3 фазам с проверкой на живой RX 9070!)

### Шаг 0 — Pre-flight проверка окружения Windows 11
Проверь и выведи версии: `rustc --version` (`>= 1.85.0` для Rust 2024), `cargo --version`, `node --version`, `python --version`, наличие Windows SDK (`dxc.exe`, `signtool.exe`, `makeappx.exe`), наличие InnoSetup (`iscc.exe`) и видеокарты AMD RX 9070. Если чего-то не хватает для текущей фазы — сразу сообщи.

### Шаг 1 — Фаза 1 (Ядро, Watchdog, Native Messaging, Трей, WebGPU-расширение с реальным ArtCNN)
1. Инициализируй `Cargo.toml` (`core` + `app`), `app/app.manifest`, `app/build.rs` (`winresource`).
2. Реализуй и покрой unit-тестами `core`: `config.rs`, `policy.rs` (вкл. анти-Self-DoS allowlist и анти-осцилляцию `> 13.5 мс`), `protocol.rs`, `pdh_parser.rs`.
3. Реализуй `app` (`radeon-vsr.exe`): `main.rs` (`argv`-диспетчер + файл-логи), `watchdog.rs` (`PdhAddEnglishCounterW`, `CreateToolhelp32Snapshot`, `QUNS`, `WM_DISPLAYCHANGE` + `IDXGIOutput6` + `SDR_WHITE_LEVEL`), `native_host.rs` (User-SID SDDL + `PIPE_UNLIMITED_INSTANCES` + регистрация 3 веток HKCU), `tray_flyout.rs` (3 цвета + тёмное Win32-меню + `Alt+Shift+V`), `orchestrator.rs` (сквозные тесты на моках).
4. Напиши `models/export_webgpu_artcnn.py`, выгрузи официальные MIT-веса `ArtCNN_C4F16_DN` / `ArtCNN_C4F32_DN` в `extension/assets/`, реализуй `shaders/wgsl/` (YCbCr Luma `f16` + Display-P3 Extended HDR) и `extension/` (`esbuild`, `build:dev` / `build:cws`, Shadow DOM вотермарка, `VideoFrame` HDR bypass, DRM bypass).
5. **Гейт приёмки Фазы 1:** `cargo test --workspace`, `cargo build --release`, сборка `extension/`, живая проверка на YouTube (кино, 2D-аниме, 3D-анимация, нативный HDR) + X/Reddit + 3D-игра (Game Yield без Self-DoS). **Остановись и покажи отчёт**, чтобы я оценил картинку глазами на OLED!

### Шаг 2 — Фаза 2 (Тайловый DirectML FP16 + Smart-WGC Telegram/VLC + `mpv` хук)
После моего подтверждения Фазы 1:
1. Напиши `models/pack_models.py` (`spandrel` `eval()` + `onnxsim` → статический `[1, C, 512, 512]` ONNX Opset 17 NCHW FP16 + SHA-256) для `2x-NomosUni_span_multijpg` и `2x-OpenProteus_Compact` и **прогони микро-бенчмарк frametime на RX 9070** перед интеграцией.
2. Реализуй `shaders/hlsl/` (компиляция `dxc.exe` в `build.rs`), `core/src/gpu/` (`dml_backend.rs` через ленивый `libloading` + `DML1` + `OrtDmlApi`, D3D11↔D3D12 shared NT-handle interop, `hdr_itm.rs` с защитой субтитров и scRGB HDR bypass, `Evict()` + D3D11 `Trim()`).
3. Реализуй `app/src/overlay.rs` (Smart-WGC `R16G16B16A16_FLOAT`, HF-детектор 4K, асимметричный Auto-Crop, `GW_HWNDPREV` Z-order, 1.5с mouse passthrough, OSD-вотермарка) и `player-hooks/mpv/` (+ `player-hooks/mpc/` гайд).
4. **Гейт приёмки Фазы 2:** живой тест в **Telegram Desktop**, **VLC** и **`mpv`**, замер frametime 4K 60fps (< 13.5 мс) и сброс VRAM в Game Yield.

### Шаг 3 — Фаза 3 (Direct2D Acrylic Флайаут, Подпись кода, Sparse MSIX и Единый Установщик)
1. Обнови `tray_flyout.rs` до Adrenalin-флайаута на **Direct2D + DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic**.
2. Создай `scripts/setup-local-signing.ps1`, `scripts/sign.ps1`, `installer/sparse-msix/AppxManifest.xml` и `installer/radeon-vsr.iss`.
3. Пройди весь чеклист безопасности из `docs/WINDOWS_SECURITY_AND_SIGNING.md` и покажи итоговый отчёт.

Начинай с чтения всех 4 документов в `docs/` и Шага 0 (Pre-flight проверка окружения Windows 11), затем переходи к **Фазе 1**. Работай по TDD, без заглушек, проверяй сборку и тесты на каждом шаге.
```
