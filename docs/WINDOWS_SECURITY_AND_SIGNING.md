# Radeon VSR — Безопасность Windows 11, Подпись кода, Античиты и Защита от конфликтов (v2)

> **Цель документа:** гарантировать, что `radeon-vsr.exe` ведёт себя в Windows 11 (23H2 / 24H2 / 25H2+) как нативный, безопасный и доверенный системный компонент — без предупреждений SmartScreen/Defender, без окон UAC и Брандмауэра Windows, без жёлтой рамки захвата и с нулевым риском для античитов (Vanguard, EAC, BattlEye, FACEIT AC).

---

## 1. Аудит потенциальных конфликтов с Windows 11 и их решения

| Зона риска Windows 11 | Что может сломаться без защиты | Обязательное инженерное решение в Radeon VSR |
| :--- | :--- | :--- |
| **UAC и UIPI (Integrity Levels)** | Запуск демона от Администратора (`requireAdministrator`) создаёт окно UAC и ломает подключение Medium-Integrity Chrome Native Messaging к Named Pipe. | Строго **`requestedExecutionLevel level="asInvoker"`** (Medium Integrity) в `app/app.manifest`. Конфиг, логи и кэш пишутся строго в `%LOCALAPPDATA%\RadeonVSR\` (никогда в `Program Files`). |
| **Античиты (Vanguard, EAC, BattlEye, FACEIT)** | Вызов `OpenProcess` на игровых PID или `SetWinEventHook` с `WINEVENT_INCONTEXT` детектируется как вмешательство в процесс игры. | 1. **0 DLL-инъекций.**<br>2. `SetWinEventHook` **строго** с `WINEVENT_OUTOFCONTEXT \| WINEVENT_SKIPOWNPROCESS`.<br>3. **Никогда не вызывать `OpenProcess`** на игровых PID.<br>4. Сопоставление PID → имя `.exe` (для исключений Game Yield и детекта `Telegram`/`vlc`) делается через кэшированный **`CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)`**. |
| **Локаль Windows 11 (Русская Win11!)** | `PdhAddCounterW` с английскими строками (`\GPU Engine(*)...`) падает с `PDH_CSTATUS_NO_OBJECT` на неанглийской Windows! | Строго **`PdhAddEnglishCounterW`** во всех PDH-запросах. |
| **Windows Defender & SmartScreen** | Неподписанный `.exe` без PE VersionInfo, сжатый UPX или лежащий в `%TEMP%`, триггерит ложные срабатывания Defender/SmartScreen. | 1. **Никакого UPX** и обфускаторов.<br>2. Полные PE `VersionInfo`-ресурсы через `winresource` в `app/build.rs`.<br>3. Authenticode SHA-256 подпись + RFC 3161 timestamp.<br>4. Установка в `C:\Program Files\RadeonVSR\` (рядом с `onnxruntime.dll` и `DirectML.dll`). |
| **Брандмауэр Windows и атаки сайтов** | Открытый локальный WebSocket триггерит Firewall или атакуется JS со сторонних сайтов. | **0 открытых TCP/UDP портов!** Связь идёт через **Chrome Native Messaging** (`stdin`/`stdout`) + локальный **Named Pipe** `\\.\pipe\radeon-vsr-v1` с **`PIPE_REJECT_REMOTE_CLIENTS`** и **`PIPE_UNLIMITED_INSTANCES`** (для одновременной работы Chrome + Edge + Brave). |
| **Локальный перехват Named Pipe** | Дефолтный ACL или хрупкий `OW` (`Owner Rights`) может открывать пайп лишним процессам или ломаться при смене владельца. | При старте резолвить точный SID текущего пользователя через `GetTokenInformation(TokenUser)` → `ConvertSidToStringSidW` и строить SDDL **`D:(A;;GA;;;<USER_SID>)(A;;GA;;;SY)`** + `PIPE_REJECT_REMOTE_CLIENTS`. |
| **Один бинарник + Native Messaging (`stdout`!)** | Любой `println!` или вывод логгера в `stdout` разрушит 4-байтный бинарный префикс Chrome Native Messaging; статическая линковка `onnxruntime.dll` раздует каждый мост до 80 МБ. | 1. Логирование инициализируется **строго в файл** `%LOCALAPPDATA%\RadeonVSR\logs\` или `stderr` (**НИКОГДА в `stdout`**!).<br>2. Проверка `argv` на `chrome-extension://` / `--parent-window=` — самая первая строчка `main()` (до UI/GPU).<br>3. `onnxruntime.dll`/`DirectML.dll` грузятся лениво через `libloading` только в основном процессе при активации Layer B.<br>4. Регистрация Native Messaging выполняется во всех 3 ветках `HKCU`: `Google\Chrome`, `Microsoft\Edge`, `BraveSoftware\Brave-Browser` (а Brave также читает ветку Chrome). |
| **Жёлтая рамка WGC в Win11 24H2+** | В Win11 24H2 вызов `IsBorderRequired = false` без Package Identity или системного разрешения может игнорироваться. | **Фаза 2:** `IsBorderRequired = false` + подсказка про настройку Win11 *Конфиденциальность → Границы снимков экрана → Разрешить классическим приложениям*.<br>**Фаза 3 (полный автомат):** **Sparse MSIX** с `<msix .../>` в `app/app.manifest`, `<rescap:Capability Name="runFullTrust" />`, `graphicsCaptureWithoutBorder` + `graphicsCaptureProgrammatic`, вызов `GraphicsCaptureAccess::RequestAccessAsync(Borderless)` *до* `SetIsBorderRequired(false)` и регистрация `Add-AppxPackage` с флагом InnoSetup `runasoriginaluser`. |
| **Расширение Chrome: стабильный ID и CWS** | У распакованного расширения меняется ID; при первой загрузке в Chrome Web Store наличие поля `"key"` в `manifest.json` отклоняется валидатором CWS. | Скрипт сборки расширения поддерживает 2 режима: `build:dev` (с фиксированным `"key"` для стабильного локального Extension ID) и `build:cws` (без `"key"` для первичной загрузки в Chrome Web Store как **Unlisted / По ссылке** за $5; после публикации выданный CWS ключ переносится в dev и `allowed_origins` допускает оба ID). |
| **Безопасность ИИ-моделей** | Загрузка `.pth` (Python `pickle`) небезопасна. | В рантайме только `.onnx` (DirectML) и `.bin` (FP16 веса WebGPU) с обязательной проверкой **SHA-256** по `models/manifest.json`. |

---

## 2. Как подписать приложение (3 практических уровня)

### Уровень 1 — Личное использование на своём Windows 11 ПК (0 ₽, работает на 100%)
Даёт полноценную доверенную подпись Authenticode и **разрешает установку Sparse MSIX** (обязательно добавление сертификата во ВСЕ три хранилища, включая **`TrustedPeople`**, иначе `Add-AppxPackage` падает с ошибкой `0x800B0100`!):

1. **Разовая настройка сертификата (`scripts/setup-local-signing.ps1`, запуск от Администратора):**
   ```powershell
   $cert = New-SelfSignedCertificate `
     -Type CodeSigningCert `
     -Subject "CN=RadeonVSR Local Publisher" `
     -KeyAlgorithm RSA `
     -KeyLength 4096 `
     -HashAlgorithm SHA256 `
     -CertStoreLocation "Cert:\CurrentUser\My" `
     -NotAfter (Get-Date).AddYears(5)

   $cerPath = "$PSScriptRoot\..\installer\RadeonVSR_Local.cer"
   Export-Certificate -Cert $cert -FilePath $cerPath | Out-Null
   Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\LocalMachine\Root" | Out-Null
   Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\LocalMachine\TrustedPublisher" | Out-Null
   Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\LocalMachine\TrustedPeople" | Out-Null
   ```
   *(Приватный ключ остаётся в `CurrentUser\My`, `.pfx` никогда не коммитится в Git.)*

2. **Автоподпись релизной сборки (`scripts/sign.ps1`):**
   ```powershell
   signtool.exe sign `
     /n "RadeonVSR Local Publisher" `
     /fd SHA256 `
     /tr http://timestamp.digicert.com `
     /td SHA256 `
     $args
   ```
   *(Подписывает `target\release\radeon-vsr.exe`, `RadeonVSR_Sparse.msix` и `RadeonVSR-Setup.exe`.)*

3. **Проверка:** `Get-AuthenticodeSignature target\release\radeon-vsr.exe` → `Status: Valid`.

### Уровень 2 — Open-Source (0 ₽)
* **SignPath.io Foundation** — бесплатная коммерческая подпись для открытых проектов через воспроизводимые сборки GitHub Actions.

### Уровень 3 — Публичный релиз для всех пользователей
* **Microsoft Artifact Signing** (бывш. Azure Trusted Signing — юрлица в ЕС/США/Канаде/UK и инди в США/Канаде) или облачный OV-сертификат **Certum / Sectigo** + отправка каждого релиза в **Microsoft Security Intelligence (`microsoft.com/wdsi/filesubmission`)** для ускоренного снятия SmartScreen.

---

## 3. Обязательные манифесты Windows 11

### A. Win32 Application Manifest (`app/app.manifest`, встраивается через `app/build.rs`)
* `<requestedExecutionLevel level="asInvoker" uiAccess="false" />` — Medium Integrity, без UAC.
* `<dpiAware>true/pm</dpiAware>` + `<dpiAwareness>PerMonitorV2</dpiAwareness>`.
* `<supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>` — Windows 10/11.
* `<longPathAware>true</longPathAware>` и `<activeCodePage>UTF-8</activeCodePage>`.
* **Обязательно для Sparse MSIX (Фаза 3):**
  ```xml
  <msix xmlns="urn:schemas-microsoft-com:msix.v1"
        publisher="CN=RadeonVSR Local Publisher"
        packageName="RadeonVSR"
        applicationId="RadeonVSRApp" />
  ```
  *(Без этого тега прямой запуск `radeon-vsr.exe` не получает Package Identity и `RequestAccessAsync(Borderless)` возвращает `APPMODEL_ERROR_NO_PACKAGE`!)*

### B. Sparse MSIX Package Manifest (`installer/sparse-msix/AppxManifest.xml`)
* `Identity Publisher="CN=RadeonVSR Local Publisher"` (символ в символ с сертификатом и `app.manifest`).
* `<Application Id="RadeonVSRApp" Executable="radeon-vsr.exe" uap10:TrustLevel="mediumIL" uap10:RuntimeBehavior="win32App">`
* Capabilities:
  * `<rescap:Capability Name="runFullTrust" />` (обязательно, иначе AppContainer сломает PDH, Named Pipe и Z-order!)
  * `<uap11:Capability Name="graphicsCaptureWithoutBorder" />`
  * `<uap11:Capability Name="graphicsCaptureProgrammatic" />`
* `<desktop:Extension Category="windows.startupTask">` — нативный автозапуск в Параметрах Windows 11.
* Регистрация из установщика строго от текущего пользователя (`Flags: runasoriginaluser` в InnoSetup):
  `Add-AppxPackage -Path RadeonVSR_Sparse.msix -ExternalLocation "C:\Program Files\RadeonVSR"`.

---

## 4. Чеклист верификации безопасности
- [ ] `Get-AuthenticodeSignature radeon-vsr.exe` → `Status: Valid`, `SHA256` + RFC 3161 Timestamp.
- [ ] `netstat -ano | findstr <PID>` → **0 открытых TCP/UDP портов**.
- [ ] Process Explorer: Integrity = `Medium`, в хэндлах `radeon-vsr.exe` **0 хэндлов игровых процессов**.
- [ ] Named Pipe `\\.\pipe\radeon-vsr-v1`: `PIPE_REJECT_REMOTE_CLIENTS`, `PIPE_UNLIMITED_INSTANCES`, SDDL с явным SID пользователя.
- [ ] Тест на русской локали Windows 11: `PdhAddEnglishCounterW` работает без `PDH_CSTATUS_NO_OBJECT`.
- [ ] Windows Defender (Full Scan + запуск) → 0 угроз, 0 алертов SmartScreen.
- [ ] WGC захват Telegram Desktop / VLC на Win11 24H2+ → **нет жёлтой рамки**, Z-order строго над окном-целью (`GW_HWNDPREV`).
- [ ] Запуск 3D-игры с античитом → переход в `GameYield` (янтарный трей), 0% GPU, `ID3D12Device::Evict()` + `IDXGIDevice3::Trim()`, 0 конфликтов с античитом.
