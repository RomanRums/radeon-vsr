# Radeon VSR

**Native Video Super Resolution & OLED-Safe Video HDR Companion for AMD Radeon RX 6000, RX 7000, and RX 9000 Series on Windows 11.**

[![Platform](https://img.shields.io/badge/Windows-11%20x64-0078D6?logo=windows)](https://www.microsoft.com/windows)
[![GPU Support](https://img.shields.io/badge/AMD%20Radeon-RX%206000%20%7C%207000%20%7C%209000-ED1C24?logo=amd)](https://www.amd.com)
[![Rust](https://img.shields.io/badge/Rust-2024%20(2%20crates)-DEA584?logo=rust)](https://www.rust-lang.org)
[![WebGPU](https://img.shields.io/badge/Layer%20A-WebGPU%20FP16%20ArtCNN-5C2D91)](https://www.w3.org/TR/webgpu/)
[![DirectML](https://img.shields.io/badge/Layer%20B-D3D12%20%2B%20DirectML%20Zero--Copy-107C10)](https://github.com/microsoft/DirectML)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Download Ready-to-Run Release (No Build Required)

[![Download Radeon VSR v0.2.0](https://img.shields.io/badge/Download%20Ready--to--Run%20.exe-Radeon%20VSR%20v0.2.0%20(18.3%20MB)-ED1C24?style=for-the-badge&logo=github)](https://github.com/RomanRums/radeon-vsr/releases/latest)

**Quick Start (30 seconds):**
1. Download **`RadeonVSR-v0.2.0-win64.zip`** from [**Releases → Latest (`v0.2.0`)**](https://github.com/RomanRums/radeon-vsr/releases/tag/v0.2.0) and unzip it anywhere (e.g. `C:\Tools\RadeonVSR`) — already includes `radeon-vsr.exe`, `onnxruntime.dll`, `DirectML.dll`, verified FP16 models, and the compiled browser extension.
2. Double-click **`radeon-vsr.exe`** — it auto-registers Chrome / Edge / Brave Native Messaging and sits in your system tray (`< 20 MB` RAM, `0%` GPU in idle).
3. In Chrome / Edge / Brave open `chrome://extensions` → enable **Developer mode** → **Load unpacked** → select `RadeonVSR\extension` → refresh any video tab. Press **`Alt + Shift + V`** for live **Split-Screen** comparison!

---

## Overview

**Radeon VSR** brings zero-config, real-time neural video super resolution (`2x`) and OLED-safe Inverse Tone Mapping (SDR → HDR) to **AMD Radeon RX 6000 (RDNA 2), RX 7000 (RDNA 3), and RX 9000 (RDNA 4)** graphics cards — engineered in pure Rust, WGSL, and offline-compiled HLSL SM 6.2 with strict anti-bloat, anti-cheat safety, and OLED burn-in protection.

### Key Highlights

- **Full AMD Radeon RX 6000 / RX 7000 / RX 9000 Support:** Automatic DXGI PCI-ID + SKU detection with architecture-aware quality scaling, discrete-GPU priority over Ryzen integrated graphics, DirectML feature-level negotiation (`5.0 → 4.0 → 3.0`), and low-VRAM protection for 4–6 GB cards (RX 6400 / RX 6500 XT).
- **Two-Layer Hybrid Engine:**
  - **Layer A (Chrome / Edge / Brave MV3 Extension):** Real-time WebGPU FP16 `ArtCNN_C4F16_DN` & `ArtCNN_C4F32_DN` luma super-resolution + Catmull-Rom chroma + Display-P3 Extended OLED HDR directly on `<video>` elements with live Split-Screen (`Alt+Shift+V`).
  - **Layer B (Desktop Apps — Telegram Desktop, VLC, Discord, Kodi, etc.):** Borderless Windows Graphics Capture (WGC via Sparse MSIX) → D3D11↔D3D12 Shared NT Handle zero-copy interop → offline-compiled HLSL SM 6.2 DXIL compute shaders + lazy-loaded DirectML `DML1` (`ArtCNN_C4F32_DN`, `2x-NomosUni_span_multijpg`, `2x-OpenProteus_Compact`) → DirectComposition HDR overlay.
  - **Native Player Hooks:** Raw YUV zero-overhead hooks for **mpv** (`player-hooks/mpv/`) and **MPC-HC / MPC-BE + MPCVR** (`player-hooks/mpc/`).
- **Ultra-Lightweight Single Binary:** Strictly **2 Rust crates** (`core` + `app`) compiling into a single **~1.75 MB** `radeon-vsr.exe` binary. Idle footprint is **< 20 MB RAM** (`~5.5 MB` Private USS), **0% GPU**, and **0 open TCP/UDP ports**. `onnxruntime.dll` and `DirectML.dll` are loaded lazily via `libloading` only when Layer B activates.
- **Anti-Cheat Safe by Construction:** Zero DLL injections (`WINEVENT_OUTOFCONTEXT` only), zero `OpenProcess` calls on game PIDs, `Medium` Integrity Level (`asInvoker`), locale-independent `PdhAddEnglishCounterW` monitoring, and automatic **Game Yield** (`ID3D12Device::Evict()` + `IDXGIDevice3::Trim()`, 0% GPU) whenever a 3D game runs.
- **Adrenalin Acrylic Flyout (Strictly 4 Controls):** Native Windows 11 Direct2D + DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic popup displaying the detected GPU badge (`RX 9070 • RDNA 4`, `RX 7800 XT • RDNA 3`, `RX 6700 XT • RDNA 2`, etc.), live telemetry, and exactly 4 controls (`Super Resolution`, `Quality`, `Video HDR`, `Watermark`) plus Split-Screen & Exit.

---

## Supported GPUs — RX 6000 / RX 7000 / RX 9000 Series

Radeon VSR automatically classifies every desktop and mobile Radeon RX GPU via DXGI (`VendorId = 0x1002`, PCI Device ID + model name + dedicated VRAM) without initializing D3D12 in idle, and always prioritizes discrete RX cards over integrated Ryzen Graphics (610M/780M/890M).

| Series & Architecture | Covered Models (Desktop & Mobile) | Performance Tier | WMMA FP16 | Auto Quality (`≤720p30` / `720p60–1080p30` / `1080p60`) | Layer B DirectML Strategy |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **RX 9000 Series**<br>RDNA 4 (`Navi 48`) | RX 9070 XT, RX 9070, RX 9070 GRE | `Flagship` | 2nd-gen | `Q4` / `Q3` / `Q3` | Full `OpenProteus` (`≤540p`), `ArtCNN` (`Auto >540p`), `NomosUni`/`OpenProteus` (`Q2–Q4`) |
| **RX 9000 Series**<br>RDNA 4 (`Navi 44`) | RX 9060 XT (16 GB) | `Performance` | 2nd-gen | `Q4` / `Q3` / `Q3` | Full `OpenProteus` (`≤540p`), `ArtCNN` (`Auto >540p`), `NomosUni`/`OpenProteus` (`Q2–Q4`) |
| **RX 9000 Series**<br>RDNA 4 (`Navi 44`) | RX 9060 XT (8 GB), RX 9060 | `Mainstream` | 2nd-gen | `Q3` / `Q2` / `Q1` | Prefers ultra-fast `ArtCNN_C4F32_DN` at 60 fps (`NomosUni`/`OpenProteus` at 30 fps) |
| **RX 7000 Series**<br>RDNA 3 (`Navi 31`) | RX 7900 XTX, RX 7900 XT, RX 7900 GRE | `Flagship` | 1st-gen | `Q4` / `Q3` / `Q3` | Full `OpenProteus` (`≤540p`), `ArtCNN` (`Auto >540p`), `NomosUni`/`OpenProteus` (`Q2–Q4`) |
| **RX 7000 Series**<br>RDNA 3 (`Navi 32` / `31M`) | RX 7800 XT, RX 7700 XT, RX 7900M | `Performance` | 1st-gen | `Q4` / `Q3` / `Q3` | Full `OpenProteus` (`≤540p`), `ArtCNN` (`Auto >540p`), `NomosUni`/`OpenProteus` (`Q2–Q4`) |
| **RX 7000 Series**<br>RDNA 3 (`Navi 33`) | RX 7600 XT, RX 7600, RX 7700S, RX 7600M/S | `Mainstream` | 1st-gen | `Q3` / `Q2` / `Q1` | Prefers `ArtCNN_C4F32_DN` at 60 fps (`NomosUni`/`OpenProteus` at 30 fps) |
| **RX 6000 Series**<br>RDNA 2 (`Navi 21` / `22`) | RX 6950 XT, RX 6900 XT, RX 6800 XT, RX 6800, RX 6750 XT, RX 6750 GRE, RX 6700 XT, RX 6700, RX 6850M/6800M | `Performance` | Packed FP16 | `Q4` (≥12 GB) / `Q3` / `Q2` | DirectML FL `5.0→4.0→3.0`; smooth `Q2` at `1080p60` without WMMA |
| **RX 6000 Series**<br>RDNA 2 (`Navi 23`) | RX 6650 XT, RX 6600 XT, RX 6600, RX 6700S, RX 6600M | `Mainstream` | Packed FP16 | `Q3` / `Q2` / `Q1` | DirectML FL `5.0→4.0→3.0`; fast `ArtCNN` at 60 fps |
| **RX 6000 Series**<br>RDNA 2 (`Navi 24`) | RX 6500 XT, RX 6400, RX 6300, RX 6550M/6500M | `Entry` (`low_vram_mode`) | Packed FP16 | `Q2` / `Q1` / `Q1` | Proactive VRAM `Evict()`/`Trim()` on model switch; fast `ArtCNN` at 60 fps |

> **Universal Anti-Oscillation & 4K Guardrail:** Across all tiers, an EMA frame-time watchdog (`13.5 ms` budget over 3 consecutive windows) automatically steps down quality if needed and locks the ceiling until the stream resolution changes. Native sharp 4K (`≥ 1800p`) is **never** passed into a `2x` neural model (avoiding wasteful 8K compute) and is routed cleanly to `Enhance1x` (`< 1.5 ms`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Layer A — Chromium MV3 Extension (Chrome / Edge / Brave)"]
        V["&lt;video&gt; rVFC"] --> WG["WebGPU FP16 Pipeline<br/>pre_deband_ycbcr → ArtCNN C4F16/C4F32 → OLED ITM P3"]
        WG --> C["rgba16float Display-P3<br/>Extended Canvas + Shadow DOM OSD"]
        BG["background.ts (Lazy)"] <-->|Native Messaging stdio| BR
    end

    subgraph Daemon["radeon-vsr.exe (Single Rust Binary, Medium IL, 0 Open Ports)"]
        BR["Native Bridge Mode"] <-->|User-SID SDDL Named Pipe| ORCH["Orchestrator &<br/>GPU-Aware Policy"]
        WD["Watchdog<br/>PdhAddEnglishCounterW + Toolhelp32 + QUNS + DXGI"] --> ORCH
        TRAY["Adrenalin Acrylic Flyout<br/>Direct2D + DirectWrite (Lazy)"] <--> ORCH
        ORCH --> OV["Layer B Overlay Worker"]
    end

    subgraph Desktop["Layer B — Desktop Video Apps (Telegram, VLC, Discord, ...)"]
        WGC["Smart-WGC Borderless<br/>(Sparse MSIX)"] -->|Shared NT Handle| D12["D3D12 Compute (HLSL SM 6.2 DXIL)<br/>+ Lazy DirectML DML1 (512×512 Tiles)"]
        D12 --> DC["DirectComposition HDR SwapChain<br/>GW_HWNDPREV Z-Order + 1.5s Mouse Passthrough"]
    end

    OV --> WGC
```

### Core Engineering Invariants

1. **Zero Open Network Ports:** Browser ↔ Daemon IPC uses Chrome Native Messaging (`stdio` 4-byte LE length framing) bridged to a local Windows Named Pipe (`\\.\pipe\radeon-vsr-v1`) locked with strict `D:(A;;GA;;;<USER_SID>)(A;;GA;;;SY)` SDDL.
2. **Offline-Compiled DXIL Shaders:** All 5 HLSL Shader Model 6.2 shaders (`7` compute entry points) are compiled at build time via Windows SDK `dxc.exe -T cs_6_2 -enable-16bit-types -O3 -WX` and embedded into `radeon-vsr.exe` — zero runtime `dxcompiler.dll` dependency.
3. **SHA-256 Verified Weights:** Every `.bin` (WebGPU `RVS1`) and `.onnx` (DirectML static `[1, C, 512, 512]` NCHW FP16 Opset 17) model file is verified against [`models/manifest.json`](models/manifest.json) before loading onto the GPU.
4. **OLED Burn-In & Native HDR Safety:**
   - **Auto Toast** watermark fades out completely after 3.5 seconds; **Subtle** mode stays `≤ 100 nits` equivalent with a 2 px pixel-shift orbit every 3 minutes.
   - **Native HDR Auto-Bypass:** Frames exceeding `1.10` scRGB on `> 1%` of pixels (or HDR media queries in browsers) automatically bypass Inverse Tone Mapping so native HDR10/PQ/HLG content is never double-tonemapped.
   - **Asymmetric Auto-Crop:** Expands instantly (`0 ms`) when bright content/subtitles enter letterbox bars; shrinks only after `5.0 s` of continuous black bars.
   - **Windows SDR Content Brightness Sync:** Reads live `DISPLAYCONFIG_SDR_WHITE_LEVEL` and DXGI `MaxLuminance` to keep SDR white anchored to your Windows HDR slider.

---

## Verified Benchmarks (Live AMD Radeon RX 9070, Windows 11)

Measured directly on hardware via `extension/test/run_browser_tests.mjs`, `models/pack_models.py`, and live Rust `cargo test`:

### Layer A — Browser WebGPU FP16 (`ArtCNN` 2×1 Pixel-Pair Kernel)

| Model | Weights Size | FP16 Max Abs Error vs ONNX | `720p → 1440p` | `1080p → 4K` |
| :--- | ---: | ---: | ---: | ---: |
| `ArtCNN_C4F16_DN` (`Q1`) | 24.7 KB | `0.00283` | **2.58 – 5.33 ms** | **5.97 – 9.42 ms** |
| `ArtCNN_C4F32_DN` (`Q2–Q4`) | 95.5 KB | `0.00371` | **10.48 – 15.64 ms** | **23.49 – 30.25 ms** |

### Layer B — Native DirectML FP16 (`512×512` L3-Cached Zero-Copy Tiles)

| Model | ONNX Size | Single `512×512` Tile | `480p/540p` (2 tiles) | `720p → 1440p` (6 tiles) | `1080p → 4K` (12 tiles) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ArtCNN_C4F32_DN` (`Auto` / `Q1`) | 98 KB | **0.35 – 0.50 ms** | ~0.9 ms | **~2.1 – 3.0 ms** (`5.33 ms` full E2E w/ WGC + OLED ITM + OSD) | **~4.2 – 6.1 ms** |
| `2x-OpenProteus_Compact` (`≤540p` / `Q4`) | 1.22 MB | **4.14 – 4.82 ms** | **8.27 ms** | ~24.8 – 28.9 ms | ~49.6 – 57.8 ms |
| `2x-NomosUni_span_multijpg` (`Q2–Q3`) | 840 KB | **4.58 – 5.90 ms** | **9.17 ms** | ~27.5 – 35.4 ms | ~55.0 – 70.8 ms |

### Idle & Security Footprint

| Metric | Measured Result |
| :--- | :--- |
| Binary size (`radeon-vsr.exe`) | **1.75 MB** (2 crates, 0 UPX) |
| Idle RAM | **~19.4 MB RSS / 5.5 MB Private USS** |
| Open TCP / UDP sockets | **0** |
| Process Integrity Level | **Medium (`0x2000`)** |
| `onnxruntime.dll` / `DirectML.dll` / `dxcompiler.dll` in idle | **Not loaded (`False`)** |
| Native Messaging EOF exit latency | **~3.7 ms** |

---

## Controls & Usage

- **System Tray Icon:**
  - **Gray:** Idle / Disabled.
  - **AMD Red (`#ED1C24`):** Active upscaling (Layer A browser or Layer B desktop app).
  - **Amber (`#F59E0B`):** `Game Yield` active (3D game detected — 0% GPU, VRAM evicted & trimmed).
- **Left-Click Tray Icon:** Opens the **Adrenalin Acrylic Flyout** (4 controls: `Super Resolution`, `Quality: Auto / 1–4`, `Video HDR`, `Watermark: Auto Toast / Subtle / Off`, plus `Split-Screen`, `Win Startup: On/Off`, `Restart`, & `Exit`).
- **Right-Click Tray Icon:** Quick Win11 dark context menu with all controls, `Launch at Windows Startup`, `Restart Radeon VSR`, and `Exit`.
- **`Alt + Shift + V`:** Global Split-Screen comparison toggle (`ORIGINAL` vs `RADEON VSR` with live telemetry).
- **Configuration File:** `%LOCALAPPDATA%\RadeonVSR\config.toml` (auto-created with atomic writes; supports custom `wgc_exclusions` and `split_screen_hotkey`).
- **Logs:** `%LOCALAPPDATA%\RadeonVSR\logs\radeon-vsr.log` (strictly file-only; `stdout` is never touched so Native Messaging framing stays intact).

---

## Building & Installing from Source (Windows 11)

### Prerequisites

- **Windows 11 x64** (22H2 / 24H2+) with an **AMD Radeon RX 6000, RX 7000, or RX 9000** GPU and AMD Software: Adrenalin Edition
- **Rust** (`1.85+`, MSVC toolchain) + **Visual Studio 2022 Build Tools** (C++ workload) + **Windows 11 SDK** (`dxc.exe`, `makeappx.exe`, `signtool.exe`)
- **Node.js 20+** (to build the browser extension)
- *(Optional for Layer B DirectML)* `onnxruntime.dll` + `DirectML.dll` from [`onnxruntime-directml`](https://pypi.org/project/onnxruntime-directml/) placed next to `radeon-vsr.exe`
- *(Optional for Setup `.exe`)* **Inno Setup 6** (`iscc.exe`)

### 1. Build the Rust Native Binary & Embedded DXIL Shaders

```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release
```

### 2. Build the Browser Extension (Chrome / Edge / Brave)

```powershell
cd extension
npm install
npm run build:dev   # outputs extension/dist/ (with stable local Extension ID)
npm run build:cws   # outputs extension/dist-cws/ (clean Chrome Web Store build)
```

### 3. Pack Sparse MSIX & Sign Locally (Enables Win11 24H2+ Borderless WGC)

```powershell
# 1. Pack Sparse MSIX via Windows SDK makeappx.exe
.\scripts\build-sparse-msix.ps1

# 2. One-time (Run PowerShell as Administrator): create 4096-bit RSA local cert
#    and import public .cer into Root, TrustedPublisher, and TrustedPeople
.\scripts\setup-local-signing.ps1

# 3. Sign radeon-vsr.exe and RadeonVSR_Sparse.msix (SHA-256 + RFC 3161 timestamp)
.\scripts\sign.ps1

# 4. Register Sparse MSIX for your current user (non-elevated PowerShell)
Add-AppxPackage -Path "$PWD\installer\RadeonVSR_Sparse.msix" -ExternalLocation "$PWD\target\release"

# 5. Register Chrome / Edge / Brave Native Messaging Host (HKCU) & run
.\target\release\radeon-vsr.exe --register-native-host
Start-Process .\target\release\radeon-vsr.exe
```

### 4. Load the Browser Extension

1. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Enable **Developer mode** → click **Load unpacked** → select `extension\dist`.
3. Refresh any YouTube / Twitch video tab — the tray icon turns **AMD Red**, and `Alt+Shift+V` toggles live Split-Screen.

### 5. Optional Native Player Hooks

- **mpv (raw YUV ArtCNN + OLED HDR):** Run `.\player-hooks\mpv\install-mpv-hook.ps1` (see [`player-hooks/mpv/mpv-radeon-vsr.conf`](player-hooks/mpv/mpv-radeon-vsr.conf)).
- **MPC-HC / MPC-BE + MPCVR:** See [`player-hooks/mpc/README.md`](player-hooks/mpc/README.md).

---

## Project Structure

```text
radeon-vsr/
├── core/                         # Rust crate 1: zero-UI core logic & GPU compute engine
│   ├── build.rs                  # Offline HLSL SM 6.2 -> DXIL compiler via Windows SDK dxc.exe
│   └── src/
│       ├── config.rs             # Atomic TOML config + corrupt-file recovery
│       ├── gpu_profile.rs        # RX 6000 / 7000 / 9000 PCI-ID & SKU detector + adapter picker
│       ├── policy.rs             # GPU-aware Auto quality, 13.5 ms EMA anti-oscillation, Game Yield
│       ├── pdh_parser.rs         # Locale-independent PDH GPU Engine parser (anti-self-DoS)
│       ├── protocol.rs           # Native Messaging 4-byte framing + DisplayHdrInfo + SHA-256
│       └── gpu/
│           ├── mod.rs            # Shared D3D11<->D3D12 NT Handle interop, 512x512 tiling, Auto-Crop
│           ├── dml_backend.rs    # Lazy libloading DirectML DML1 (FL 5.0->4.0->3.0) + ORT v17 C API
│           └── hdr_itm.rs        # Full Layer B D3D12 compute + OLED ITM HDR + OSD pipeline
├── app/                          # Rust crate 2: single native Windows 11 binary (radeon-vsr.exe)
│   ├── app.manifest              # Medium IL asInvoker, PerMonitorV2 DPI, Sparse MSIX link
│   └── src/
│       ├── main.rs               # Line-1 Native Messaging dispatch, single-instance daemon
│       ├── native_host.rs        # User-SID SDDL Named Pipe server + HKCU Chrome/Edge/Brave setup
│       ├── orchestrator.rs       # Central state machine & live telemetry aggregator
│       ├── watchdog.rs           # PdhAddEnglishCounterW + Toolhelp32 + QUNS + DXGI/DisplayConfig
│       ├── overlay.rs            # Smart-WGC Borderless + DirectComposition HDR + GW_HWNDPREV
│       └── tray_flyout.rs        # Lazy Direct2D + DirectWrite + Win11 Acrylic 4-control flyout
├── shaders/
│   ├── wgsl/                     # Layer A WebGPU FP16 shaders (pre-deband, ArtCNN 2x1, OLED ITM)
│   └── hlsl/                     # Layer B HLSL SM 6.2 shaders (compiled offline to DXIL)
├── extension/                    # Chrome / Edge / Brave MV3 WebGPU extension (TypeScript + esbuild)
├── models/                       # Weight exporter, DirectML static-shape packer & SHA-256 manifest
├── player-hooks/                 # Native mpv and MPC-HC/MPC-BE + MPCVR integration guides/scripts
├── installer/                    # Sparse MSIX manifest + Inno Setup 6 unified installer script
├── scripts/                      # Local RSA-4096 signing, signtool, and makeappx scripts
└── docs/                         # Detailed architecture, model, and Windows security specifications
```

---

## Third-Party Models & Licenses

All pretrained neural weights included in this repository are verified by SHA-256 in [`models/manifest.json`](models/manifest.json) and attributed in [`extension/THIRD_PARTY_NOTICES.txt`](extension/THIRD_PARTY_NOTICES.txt):

- **ArtCNN (`ArtCNN_C4F16_DN`, `ArtCNN_C4F32_DN`):** [Artoriuz/ArtCNN](https://github.com/Artoriuz/ArtCNN) — **MIT License**
- **2x-NomosUni_span_multijpg:** [Phips/Helaman](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) — **CC-BY-4.0 License**
- **2x-OpenProteus_Compact:** [Sirosky/Upscale-Hub](https://github.com/Sirosky/Upscale-Hub) — **OpenProteus License**

## License

This project's source code is licensed under the **MIT License** — see [LICENSE](LICENSE).
