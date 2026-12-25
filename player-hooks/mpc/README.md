# Radeon VSR — Native YUV Setup for MPC-HC / MPC-BE (MPC Video Renderer)

Для максимального качества локальных файлов на 4K OLED в **MPC-HC** и **MPC-BE** рекомендуется использовать штатный **MPC Video Renderer (MPCVR)**, который работает напрямую с сырым YUV/P010-кадром до ресайза и поддерживает аппаратный HDR10 passthrough + Super Resolution.

`mpc-hc64.exe` и `mpc-be64.exe` по умолчанию добавлены в `wgc_excluded_processes` в `%LOCALAPPDATA%\RadeonVSR\config.toml`, поэтому Layer B Smart-WGC оверлей не дублирует обработку.

## Настройка за 3 шага
1. Открой **MPC-HC / MPC-BE** → `Вид` → `Настройки` (`O`) → `Воспроизведение` → `Вывод`.
2. Выбери **DirectShow видео: MPC Video Renderer** (если не установлен — скачай официальный `MPC Video Renderer` с GitHub `Aleksoid1978/VideoRenderer`).
3. Открой настройки **MPC Video Renderer**:
   - **Direct3D 11**: включить (для нативного 10-bit P010 / HDR10 swapchain).
   - **Passthrough to display**: включить (для нативного HDR10 без конверсии).
   - **Video Processor**: включить **Super Resolution** (или использовать `mpv` с [install-mpv-hook.ps1](../mpv/install-mpv-hook.ps1) для универсального ArtCNN + libplacebo OLED ITM).

> Если вы всё-таки хотите использовать Layer B Smart-WGC DirectML (`2x-NomosUni` / `2x-OpenProteus`) поверх MPC-HC, просто удалите `"mpc-hc64.exe"` из `wgc_excluded_processes` в `%LOCALAPPDATA%\RadeonVSR\config.toml`.
